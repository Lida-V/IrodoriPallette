# -*- coding: utf-8 -*-
"""モーフエンジン: Irodori-TTSランタイム管理 + 素材キャッシュ + モーフ合成。

方式は experiments/exp01 で検証済みのものを採用:
  - blend/state_lerp : 話者エンコーダ出力トークン列の重み付き補間(滑らか・単調)
  - blend/concat     : 参照潜在のチャンク交互連結(同一話者クリップの束ね/参考用)
  - split            : ピッチシフト+平均統計移植(exp03/exp04で選定)
                       口調パレットの音声を声質パレットの音域へピッチシフトし
                       (抑揚カーブ・タイミングは完全保存)、codec潜在の
                       チャネル平均を声質側へ移植する。σ移植は口調を壊すため不使用
Irodori-TTS本体は無改造。ref_embed(.speaker.safetensors)と ref_latents(.pt)の
公開Iのみを使う。

対象は Irodori-TTS v5。声(参照素材のモーフ)と演技(style_caption・本文中のタグ)は
別々の条件としてモデルに渡る。演技を音声素材で指定する入力はv5には無いため、
素材の話し方を借りたい場合は split を使う。
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent


def _now() -> float:
    return time.time()


class EngineError(RuntimeError):
    pass


# v5の範囲タグ(開き・閉じの組で使う)
WRAP_TAGS = ("whisper", "soft", "slow", "fast", "forceful", "emphasis", "stress")


@dataclass
class Recipe:
    """UIから届くモーフレシピ。weightsは voice_id -> 重み(0..1相当、正規化はエンジン側)。"""

    mode: str = "blend"  # blend | split
    blend_method: str = "state_lerp"  # state_lerp | concat
    blend_weights: dict[str, float] = field(default_factory=dict)
    timbre_weights: dict[str, float] = field(default_factory=dict)  # split: 声質
    style_weights: dict[str, float] = field(default_factory=dict)  # split: 口調(キャリア)
    text: str = "こんにちは。今日はいい天気ですね。"
    style_caption: str = ""  # 演技の指示(話し方・感情)
    act_amount: float = 5.0  # 演技の量。0=演技なし(指示と全体タグを送らない)、1〜10=強調の強さ
    lead_tag: str = ""  # 本文の先頭に付ける演技タグ 例: [cheerful, animated]
    wrap_tag: str = ""  # 本文全体を囲むタグ名(WRAP_TAGSのいずれか)
    cfg_speaker: float = 5.0
    speaker_kv_scale: float | None = None
    duration_scale: float = 1.0
    num_steps: int = 40
    t_schedule: str = "linear"  # linear | sway
    seed: int | None = 12345
    split_strength: float = 0.9  # 声質移植の強さ(音域シフト×平均移植の適用率。exp05で0.9が最適)

    @classmethod
    def from_dict(cls, raw: dict) -> "Recipe":
        r = cls()
        for k in vars(r):
            if k in raw and raw[k] is not None:
                setattr(r, k, raw[k])
        # v4版で保存したレシピ(caption)の読み替え。効き具合の尺度はv5と異なるので引き継がない
        if "style_caption" not in raw and raw.get("caption"):
            r.style_caption = str(raw["caption"])
        # 型を強制
        r.blend_weights = {str(k): float(v) for k, v in dict(r.blend_weights).items() if float(v) > 0}
        r.timbre_weights = {str(k): float(v) for k, v in dict(r.timbre_weights).items() if float(v) > 0}
        r.style_weights = {str(k): float(v) for k, v in dict(r.style_weights).items() if float(v) > 0}
        r.num_steps = max(1, min(120, int(r.num_steps)))
        r.duration_scale = max(0.25, min(4.0, float(r.duration_scale)))
        # 指示とタグが別々の効き具合だった形式のレシピは、指示側の値を引き継ぐ
        if "act_amount" not in raw and raw.get("cfg_style") is not None:
            r.act_amount = raw["cfg_style"]
        r.act_amount = max(0.0, min(10.0, float(r.act_amount)))
        r.cfg_speaker = max(0.0, min(15.0, float(r.cfg_speaker)))
        if r.speaker_kv_scale is not None:
            v = float(r.speaker_kv_scale)
            r.speaker_kv_scale = None if v <= 0 or abs(v - 1.0) < 1e-6 else min(3.0, v)
        if raw.get("seed") is None:
            r.seed = None
        else:
            r.seed = int(raw.get("seed", 12345))
        r.split_strength = max(0.0, min(1.2, float(r.split_strength)))
        r.mode = r.mode if r.mode in ("blend", "split") else "blend"
        lead = str(r.lead_tag).strip().strip("[]").strip()
        r.lead_tag = f"[{lead}]" if lead else ""
        r.wrap_tag = r.wrap_tag if r.wrap_tag in WRAP_TAGS else ""
        r.blend_method = r.blend_method if r.blend_method in ("state_lerp", "concat") else "state_lerp"
        r.t_schedule = r.t_schedule if r.t_schedule in ("linear", "sway") else "linear"
        return r

    def style_text(self) -> str:
        """モデルに渡す演技の指示。演技の量が0なら渡さない。"""
        return self.style_caption.strip() if self.act_amount > 0 else ""

    def spoken_text(self) -> str:
        """モデルに渡す本文。演技の量が0なら全体タグは付けない(本文中に書いたタグは残る)。"""
        if self.act_amount <= 0:
            return self.text
        text = f"{self.lead_tag}{self.text}"
        return f"<{self.wrap_tag}>{text}</{self.wrap_tag}>" if self.wrap_tag else text

    def guidance_scales(self) -> dict:
        """演技の量を指示と全体タグの強さにする。本文中のタグだけのときは既定の5のまま。"""
        on = self.act_amount > 0
        return {
            "cfg_scale_style": self.act_amount if on else 5.0,
            "cfg_scale_tag": self.act_amount if on and (self.lead_tag or self.wrap_tag) else 5.0,
        }

    def canonical(self) -> dict:
        d = {k: getattr(self, k) for k in vars(self)}
        for wk in ("blend_weights", "timbre_weights", "style_weights"):
            d[wk] = dict(sorted(d[wk].items()))
        return d


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(v for v in weights.values() if v > 0)
    if total <= 0:
        raise EngineError("重みがすべて0です。少なくとも1つのボイスに重みを与えてください。")
    return {k: v / total for k, v in weights.items() if v > 0}


class MorphEngine:
    def __init__(self, config: dict):
        self.config = config
        self.repo_root = Path(config["irodoriRepo"])
        self.checkpoint_source = config.get("checkpoint", "Aratako/Irodori-TTS-v5-Small")
        self.cache_dir = APP_ROOT / "cache"
        self.audio_cache = self.cache_dir / "audio"
        self.morph_cache = self.cache_dir / "morphs"
        self.material_cache = self.cache_dir / "materials"
        for d in (self.audio_cache, self.morph_cache, self.material_cache):
            d.mkdir(parents=True, exist_ok=True)

        self.state = "idle"  # idle | loading | ready | error
        self.state_detail = ""
        self.runtime = None
        self.torch = None
        self._ckpt_tag = ""
        self._lock = threading.RLock()  # モデル/キャッシュ操作の直列化
        self._materials: dict[str, dict] = {}  # stat_key+ckpt -> {latent, tokens}
        self.latest_seq = 0

    # ------------------------------------------------------------------
    # 起動
    # ------------------------------------------------------------------
    def start_loading(self) -> None:
        if self.state in ("loading", "ready"):
            return
        self.state = "loading"
        self.state_detail = "モデルをロード中..."
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            import os
            import sys

            if not self.config.get("allowOnline", False):
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            sys.path.insert(0, str(self.repo_root))

            import torch

            from irodori_tts.inference_runtime import (
                InferenceRuntime,
                RuntimeKey,
                download_hf_checkpoint,
            )

            self.torch = torch
            t0 = time.perf_counter()
            ckpt = self.checkpoint_source
            if not Path(ckpt).is_file():
                ckpt = download_hf_checkpoint(ckpt)
            key = RuntimeKey(
                checkpoint=ckpt,
                model_device=self.config.get("modelDevice", "cuda"),
                model_precision=self.config.get("modelPrecision", "bf16"),
                codec_device=self.config.get("codecDevice", "cuda"),
                codec_precision=self.config.get("codecPrecision", "fp32"),
            )
            self.runtime = InferenceRuntime.from_key(key)
            self._ckpt_tag = hashlib.sha1(str(ckpt).encode("utf-8")).hexdigest()[:12]
            self.state_detail = "ウォームアップ中..."
            self._warmup()
            self.state = "ready"
            self.state_detail = f"ロード完了 ({time.perf_counter() - t0:.1f}s)"
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.state_detail = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    def _warmup(self) -> None:
        from irodori_tts.inference_runtime import SamplingRequest

        req = SamplingRequest(
            text="ウォームアップ。", num_steps=4, seed=0, t_schedule_mode="sway"
        )
        with self._lock:
            self.runtime.synthesize(req)

    def require_ready(self) -> None:
        if self.state != "ready":
            raise EngineError(f"エンジン未準備 ({self.state}): {self.state_detail}")

    def design(self, caption: str, text: str, seed: int, out_path: Path) -> None:
        """声の説明文から音声を生成して保存する(参照素材なし)。"""
        self.require_ready()
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        with self._lock:
            res = self.runtime.synthesize(
                SamplingRequest(text=text, voice_caption=caption, seed=seed)
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(out_path, res.audio, res.sample_rate)

    # ------------------------------------------------------------------
    # 素材(潜在+話者状態)キャッシュ
    # ------------------------------------------------------------------
    def get_material(self, voice) -> dict:
        """VoiceInfo -> {"latent": (T,32) fp32 cpu, "tokens": (S,768) fp32 cpu}"""
        self.require_ready()
        torch = self.torch
        key = f"{voice.stat_key}_{self._ckpt_tag}"
        with self._lock:
            hit = self._materials.get(key)
            if hit is not None:
                return hit
            disk = self.material_cache / f"{key}.pt"
            if disk.is_file():
                data = torch.load(disk, map_location="cpu", weights_only=True)
                self._materials[key] = data
                return data
            data = self._encode_material(voice)
            torch.save(data, disk)
            self._materials[key] = data
            return data

    def _encode_material(self, voice) -> dict:
        torch = self.torch
        rt = self.runtime
        from irodori_tts.audio_io import load_audio

        max_ref_frames = self._max_ref_frames()
        pieces = []
        total = 0
        for f in voice.files:
            wav, sr = load_audio(str(f))
            lat = rt.codec.encode_waveform(
                wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True
            )[0].float().cpu()
            pieces.append(lat)
            total += lat.shape[0]
            if total >= max_ref_frames:
                break
        latent = torch.cat(pieces, dim=0)[:max_ref_frames].contiguous()
        tokens = self._extract_tokens(latent)
        return {
            "latent": latent,
            "tokens": tokens,
            "f0_median": self._estimate_f0_median(voice),
        }

    @staticmethod
    def _estimate_f0_median(voice, max_seconds: float = 15.0) -> float:
        """素材の基本周波数中央値[Hz]。分離モードの音域シフト量の算出に使う。"""
        import librosa
        import numpy as np

        chunks = []
        remain = max_seconds
        for f in voice.files:
            if remain <= 0:
                break
            y, _ = librosa.load(str(f), sr=22050, mono=True, duration=remain)
            chunks.append(y)
            remain -= len(y) / 22050.0
        if not chunks:
            return 0.0
        y = np.concatenate(chunks)
        f0, _, _ = librosa.pyin(
            y, fmin=60, fmax=600, sr=22050, frame_length=1024, hop_length=256
        )
        v = f0[np.isfinite(f0)]
        return float(np.median(v)) if v.size else 0.0

    def _material_f0(self, voice) -> float:
        """f0_median を返す(旧形式キャッシュにはフィールドが無いので遅延追記)。"""
        torch = self.torch
        mat = self.get_material(voice)
        f0 = mat.get("f0_median")
        if f0 is None or f0 <= 0:
            f0 = self._estimate_f0_median(voice)
            mat["f0_median"] = f0
            with self._lock:
                key = f"{voice.stat_key}_{self._ckpt_tag}"
                torch.save(mat, self.material_cache / f"{key}.pt")
        return f0

    def _shifted_latent(self, voice, semitones: float):
        """素材音声を semitones だけピッチシフトして encode した潜在(0.5st単位でキャッシュ)。

        シフトは音域(と付随してフォルマント)だけを動かし、抑揚カーブと
        タイミングは完全に保存される — 分離モードの口調キャリアに使う。
        """
        torch = self.torch
        rt = self.runtime
        bucket = round(semitones * 2.0) / 2.0
        if abs(bucket) < 0.25:
            return self.get_material(voice)["latent"]
        key = f"{voice.stat_key}_{self._ckpt_tag}_ps{bucket:+.1f}"
        with self._lock:
            hit = self._materials.get(key)
            if hit is not None:
                return hit
            disk = self.material_cache / f"{key}.pt"
            if disk.is_file():
                lat = torch.load(disk, map_location="cpu", weights_only=True)
                self._materials[key] = lat
                return lat

            import librosa
            import numpy as np

            max_ref_frames = self._max_ref_frames()
            pieces = []
            total = 0
            for f in voice.files:
                y, sr = librosa.load(str(f), sr=None, mono=True)
                y = librosa.effects.pitch_shift(y=y.astype(np.float32), sr=sr, n_steps=bucket)
                wav = torch.from_numpy(y).unsqueeze(0)
                lat = rt.codec.encode_waveform(
                    wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True
                )[0].float().cpu()
                pieces.append(lat)
                total += lat.shape[0]
                if total >= max_ref_frames:
                    break
            lat = torch.cat(pieces, dim=0)[:max_ref_frames].contiguous()
            torch.save(lat, disk)
            self._materials[key] = lat
            return lat

    def _max_ref_frames(self) -> int:
        rt = self.runtime
        hop = int(rt.codec.model.hop_length)
        return max(1, math.ceil(rt.defaults.max_ref_seconds * rt.codec.sample_rate / hop))

    def _extract_tokens(self, latent) -> Any:
        """codec潜在 (T,32) → 話者トークン (S,768) fp32 cpu(平均トークン除く)。

        通常の参照経路と同じ「パッチ化→話者エンコーダ→正規化」(exp07で恒等性検証済み)。
        """
        torch = self.torch
        rt = self.runtime
        from irodori_tts.layers import patch_sequence_with_mask

        model = rt.model
        dtype = next(model.parameters()).dtype
        ref = latent.unsqueeze(0).to(rt.model_device, dtype)
        mask = torch.ones(ref.shape[:2], dtype=torch.bool, device=ref.device)
        with torch.inference_mode():
            patched, patch_mask = patch_sequence_with_mask(ref, mask, rt.model_cfg.speaker_patch_size)
            state = model.speaker_norm(model.speaker_encoder(patched, patch_mask))
        return state[0].float().cpu().contiguous()

    # ------------------------------------------------------------------
    # モーフ合成(検証済みアルゴリズム)
    # ------------------------------------------------------------------
    def _resample_tokens(self, tokens, target_len: int):
        torch = self.torch
        if tokens.shape[0] == target_len:
            return tokens
        x = tokens.transpose(0, 1).unsqueeze(0)
        y = torch.nn.functional.interpolate(x, size=target_len, mode="linear", align_corners=True)
        return y[0].transpose(0, 1).contiguous()

    def _blend_state_lerp(self, mats: list[tuple[dict, float]]):
        torch = self.torch
        target = max(4, int(round(sum(m["tokens"].shape[0] * w for m, w in mats))))
        mixed = None
        for m, w in mats:
            part = self._resample_tokens(m["tokens"], target) * w
            mixed = part if mixed is None else mixed + part
        mean = mixed.mean(dim=0, keepdim=True)
        return torch.cat([mean, mixed], dim=0).contiguous()

    def _concat_by_weights(self, mats: list[tuple[dict, float]], chunk_seconds: float = 2.5):
        torch = self.torch
        rt = self.runtime
        hop = int(rt.codec.model.hop_length)
        chunk = max(1, int(round(chunk_seconds * rt.codec.sample_rate / hop)))
        budget = min(sum(m["latent"].shape[0] for m, _ in mats), self._max_ref_frames())
        queues: list[list] = []
        for m, w in mats:
            n = int(round(budget * w))
            if n <= 0:
                continue
            lat = m["latent"]
            reps = math.ceil(n / lat.shape[0])
            lat_full = lat.repeat(reps, 1)[:n]
            queues.append(list(lat_full.split(chunk)))
        pieces = []
        i = 0
        while any(queues):
            q = queues[i % len(queues)]
            if q:
                pieces.append(q.pop(0))
            i += 1
            if i > 10000:
                break
        return torch.cat(pieces, dim=0)[: self._max_ref_frames()].contiguous()

    def _split_hybrid(self, style_entries, timbre_entries, strength: float):
        """分離モード(exp03/exp04選定方式): ピッチシフト + 平均統計移植。

        1. 口調パレットの各素材を、声質パレットの目標音域へピッチシフト
           (抑揚カーブ・話速・間は完全保存 → 口調が残る。±6st上限 = 音質確保)
        2. シフト済み潜在を口調重みで連結してキャリアに
        3. キャリアのチャネル平均を声質側の重み付き平均へ lerp 移植
           (σ移植は口調を壊すことが exp04 で判明したため行わない)

        strength: 音域シフト量と平均移植率の両方に掛かる(既定0.9 — exp05実測で
        出力音域が声質側と一致する値。1.0だと音域が追い越すオーバーシュートが出る)。
        """
        # 声質側の目標音域(log加重平均)
        log_sum = 0.0
        w_sum = 0.0
        for voice, _mat, w in timbre_entries:
            f0 = self._material_f0(voice)
            if f0 > 0:
                log_sum += math.log(f0) * w
                w_sum += w
        target_log_f0 = (log_sum / w_sum) if w_sum > 0 else None

        shifted = []
        for voice, mat, w in style_entries:
            semitones = 0.0
            if target_log_f0 is not None:
                f0_c = self._material_f0(voice)
                if f0_c > 0:
                    semitones = 12.0 * (target_log_f0 - math.log(f0_c)) / math.log(2.0)
                    semitones *= strength
                    # 位相ボコーダの品質限界(exp06): ±6stを超えるシフトは参照が
                    # 金属的に劣化し、モデルがそれを声質としてクローンしてしまう。
                    # ±6st制限の方が話者類似もむしろ高い(0.806→0.882)。
                    semitones = max(-6.0, min(6.0, semitones))
            shifted.append(({"latent": self._shifted_latent(voice, semitones)}, w))
        carrier = self._concat_by_weights(shifted)

        mu_t = None
        for _voice, mat, w in timbre_entries:
            mu_i = mat["latent"].mean(0)
            mu_t = mu_i * w if mu_t is None else mu_t + mu_i * w
        mu_c = carrier.mean(0)
        lerp = min(1.0, strength)
        return (carrier + lerp * (mu_t - mu_c)).contiguous()

    # ------------------------------------------------------------------
    # レシピ → 条件付けアーティファクト
    # ------------------------------------------------------------------
    def _resolve_entries(self, weights: dict[str, float], voices_by_id: dict) -> list[tuple]:
        """weights -> [(voice, material, 正規化重み)]"""
        normalized = _normalize_weights(weights)
        out = []
        for vid, w in normalized.items():
            voice = voices_by_id.get(vid)
            if voice is None:
                raise EngineError(f"ボイスが見つかりません: {vid}(フォルダを再スキャンしてください)")
            out.append((voice, self.get_material(voice), w))
        return out

    def _resolve_materials(self, weights: dict[str, float], voices_by_id: dict) -> list[tuple[dict, float]]:
        return [(mat, w) for _voice, mat, w in self._resolve_entries(weights, voices_by_id)]

    def _conditioning_for(self, recipe: Recipe, voices_by_id: dict, chash: str) -> dict:
        """レシピから ref_embed / ref_latents を構築(コンテンツアドレスでキャッシュ)。"""
        torch = self.torch
        from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors

        if recipe.mode == "blend":
            mats = self._resolve_materials(recipe.blend_weights, voices_by_id)
            if recipe.blend_method == "state_lerp":
                path = self.morph_cache / f"{chash}.speaker.safetensors"
                if not path.is_file():
                    emb = self._blend_state_lerp(mats)
                    save_speaker_inversion_safetensors(path, {"speaker_embedding": emb})
                return {"ref_embed": str(path)}
            path = self.morph_cache / f"{chash}.reflatent.pt"
            if not path.is_file():
                lat = self._concat_by_weights(mats)
                torch.save(lat, path)
            return {"ref_latents": [str(path)]}

        # split: 声質×口調
        style_w = recipe.style_weights or recipe.timbre_weights
        timbre_w = recipe.timbre_weights or recipe.style_weights
        style_entries = self._resolve_entries(style_w, voices_by_id)
        timbre_entries = self._resolve_entries(timbre_w, voices_by_id)
        path = self.morph_cache / f"{chash}.reflatent.pt"
        if not path.is_file():
            lat = self._split_hybrid(style_entries, timbre_entries, recipe.split_strength)
            torch.save(lat, path)
        return {"ref_latents": [str(path)]}

    # ------------------------------------------------------------------
    # 合成
    # ------------------------------------------------------------------
    def _cond_hash(self, recipe: Recipe) -> str:
        d = recipe.canonical()
        cond = {
            "algo": 4,  # モーフアルゴリズム版数(変更時にキャッシュを無効化する)
            "mode": d["mode"],
            "method": d["blend_method"],
            "bw": d["blend_weights"],
            "tw": d["timbre_weights"],
            "sw": d["style_weights"],
            "strength": d["split_strength"] if d["mode"] == "split" else None,
            "ckpt": self._ckpt_tag,
        }
        # 素材の実体(stat_key)もキーに含め、素材更新でモーフを再計算させる
        return hashlib.sha1(json.dumps(cond, sort_keys=True).encode("utf-8")).hexdigest()[:20]

    def _request_hash(self, recipe: Recipe, chash: str) -> str:
        d = recipe.canonical()
        d["_cond"] = chash
        return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]

    def synthesize(self, recipe: Recipe, voices_by_id: dict, *, seq: int = 0, final: bool = False) -> dict:
        self.require_ready()
        import secrets

        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        # 素材の実体(stat_key)をモーフキーに含め、素材ファイル更新時に再計算させる
        stat_salt = "|".join(
            sorted(
                voices_by_id[vid].stat_key
                for wk in ("blend_weights", "timbre_weights", "style_weights")
                for vid in getattr(recipe, wk)
                if vid in voices_by_id
            )
        )
        chash = hashlib.sha1((self._cond_hash(recipe) + stat_salt).encode("utf-8")).hexdigest()[:20]
        rhash = self._request_hash(recipe, chash)
        if recipe.seed is None:
            rhash = f"{rhash}-{secrets.token_hex(4)}"  # ランダムシード時は毎回生成
        out_path = self.audio_cache / f"{rhash}.wav"
        meta_path = self.audio_cache / f"{rhash}.json"

        if recipe.seed is not None and out_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update({"cached": True, "url": f"/cache/audio/{out_path.name}"})
            return meta

        with self._lock:
            if not final and seq and seq < self.latest_seq:
                return {"stale": True}
            cond = self._conditioning_for(recipe, voices_by_id, chash)
            req = SamplingRequest(
                text=recipe.spoken_text(),
                style_caption=recipe.style_text() or None,
                seed=recipe.seed,
                num_steps=recipe.num_steps,
                t_schedule_mode=recipe.t_schedule,
                **recipe.guidance_scales(),
                cfg_scale_speaker=recipe.cfg_speaker,
                speaker_kv_scale=recipe.speaker_kv_scale,
                duration_scale=recipe.duration_scale,
                **cond,
            )
            t0 = time.perf_counter()
            res = self.runtime.synthesize(req)
            wall = time.perf_counter() - t0
            save_wav(out_path, res.audio, res.sample_rate)

        meta = {
            "url": f"/cache/audio/{out_path.name}",
            "cached": False,
            "seed": res.used_seed,
            "wall_sec": round(wall, 3),
            "audio_sec": round(res.audio.shape[-1] / res.sample_rate, 3),
            "cond": cond,
            "rhash": rhash,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return meta

    # ------------------------------------------------------------------
    # プリセット書き出し
    # ------------------------------------------------------------------
    def _backup_other_model_preset(self, preset_dir: Path, safe: str) -> None:
        """別モデルで作った同名プリセットは、上書きする前に backup_* へ退避する。"""
        import shutil

        meta = preset_dir / f"{safe}.json"
        if not meta.is_file():
            return
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old.get("model") == self.checkpoint_source:
            return
        dest = preset_dir / f"backup_{time.strftime('%Y%m%d_%H%M%S')}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in (meta.name, old.get("artifact")):
            if name and (preset_dir / name).is_file():
                shutil.move(str(preset_dir / name), str(dest / name))

    def export_preset(self, name: str, recipe: Recipe, voices_by_id: dict) -> dict:
        """モーフ条件を presets/ に保存。標準CLIから --ref-embed / --ref-latent で再利用可。"""
        self.require_ready()
        import re
        import shutil

        safe = re.sub(r"[^\w\-ぁ-んァ-ヶ一-龠ー]", "_", name).strip("_") or "preset"
        preset_dir = APP_ROOT / "presets"
        preset_dir.mkdir(exist_ok=True)
        self._backup_other_model_preset(preset_dir, safe)

        chash_salt = "|".join(
            sorted(
                voices_by_id[vid].stat_key
                for wk in ("blend_weights", "timbre_weights", "style_weights")
                for vid in getattr(recipe, wk)
                if vid in voices_by_id
            )
        )
        chash = hashlib.sha1((self._cond_hash(recipe) + chash_salt).encode("utf-8")).hexdigest()[:20]
        with self._lock:
            cond = self._conditioning_for(recipe, voices_by_id, chash)

        artifact = None
        if "ref_embed" in cond:
            artifact = preset_dir / f"{safe}.speaker.safetensors"
            shutil.copyfile(cond["ref_embed"], artifact)
        else:
            artifact = preset_dir / f"{safe}.reflatent.pt"
            shutil.copyfile(cond["ref_latents"][0], artifact)

        voice_names = {
            vid: voices_by_id[vid].name
            for wk in ("blend_weights", "timbre_weights", "style_weights")
            for vid in getattr(recipe, wk)
            if vid in voices_by_id
        }
        payload = {
            "name": name,
            "savedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
            "recipe": recipe.canonical(),
            "voiceNames": voice_names,
            "artifact": artifact.name,
            "model": self.checkpoint_source,
            "usage": (
                f"infer.py --hf-checkpoint {self.checkpoint_source} "
                + ("--ref-embed" if artifact.suffix == ".safetensors" else "--ref-latent")
                + f" \"{artifact}\""
                + (f" --style-caption \"{recipe.style_text()}\"" if recipe.style_text() else "")
            ),
        }
        (preset_dir / f"{safe}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"name": safe, "artifact": artifact.name}
