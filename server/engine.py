# -*- coding: utf-8 -*-
"""モーフエンジン: Irodori-TTSランタイム管理 + 素材キャッシュ + モーフ合成。

方式は experiments/exp01 で検証済みのものを採用:
  - blend/state_lerp : 話者エンコーダ出力トークン列の重み付き補間(滑らか・単調)
  - blend/concat     : 参照潜在のチャンク交互連結(同一話者クリップの束ね/参考用)
Irodori-TTS本体は無改造。ref_embed(.speaker.safetensors)と ref_latents(.pt)の
公開Iのみを使う。

対象は Irodori-TTS v5。声(参照素材のモーフ)と演技(style_caption・本文中のタグ)は
別々の条件としてモデルに渡る。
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

    blend_method: str = "state_lerp"  # state_lerp | concat
    blend_weights: dict[str, float] = field(default_factory=dict)
    text: str = "こんにちは。今日はいい天気ですね。"
    style_caption: str = ""  # 演技の指示(話し方・感情)
    lead_tag: str = ""  # 本文の先頭に付ける演技タグ 例: [cheerful, animated]
    wrap_tag: str = ""  # 本文全体を囲むタグ名(WRAP_TAGSのいずれか)
    cfg_speaker: float = 5.0
    speaker_kv_scale: float | None = None
    duration_scale: float = 1.0
    num_steps: int = 40
    t_schedule: str = "linear"  # linear | sway
    seed: int | None = 12345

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
        r.num_steps = max(1, min(120, int(r.num_steps)))
        r.duration_scale = max(0.25, min(4.0, float(r.duration_scale)))
        r.cfg_speaker = max(0.0, min(15.0, float(r.cfg_speaker)))
        if r.speaker_kv_scale is not None:
            v = float(r.speaker_kv_scale)
            r.speaker_kv_scale = None if v <= 0 or abs(v - 1.0) < 1e-6 else min(3.0, v)
        if raw.get("seed") is None:
            r.seed = None
        else:
            r.seed = int(raw.get("seed", 12345))
        lead = str(r.lead_tag).strip().strip("[]").strip()
        r.lead_tag = f"[{lead}]" if lead else ""
        r.wrap_tag = r.wrap_tag if r.wrap_tag in WRAP_TAGS else ""
        r.blend_method = r.blend_method if r.blend_method in ("state_lerp", "concat") else "state_lerp"
        r.t_schedule = r.t_schedule if r.t_schedule in ("linear", "sway") else "linear"
        return r

    def spoken_text(self) -> str:
        """モデルに渡す本文(先頭の演技タグと全体の読み方を付けたもの)。"""
        text = f"{self.lead_tag}{self.text}"
        return f"<{self.wrap_tag}>{text}</{self.wrap_tag}>" if self.wrap_tag else text

    def canonical(self) -> dict:
        d = {k: getattr(self, k) for k in vars(self)}
        d["blend_weights"] = dict(sorted(d["blend_weights"].items()))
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
        return {"latent": latent, "tokens": tokens}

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

    # ------------------------------------------------------------------
    # レシピ → 条件付けアーティファクト
    # ------------------------------------------------------------------
    def _resolve_materials(self, weights: dict[str, float], voices_by_id: dict) -> list[tuple[dict, float]]:
        """weights -> [(material, 正規化重み)]"""
        out = []
        for vid, w in _normalize_weights(weights).items():
            voice = voices_by_id.get(vid)
            if voice is None:
                raise EngineError(f"ボイスが見つかりません: {vid}(フォルダを再スキャンしてください)")
            out.append((self.get_material(voice), w))
        return out

    def _conditioning_for(self, recipe: Recipe, voices_by_id: dict, chash: str) -> dict:
        """レシピから ref_embed / ref_latents を構築(コンテンツアドレスでキャッシュ)。"""
        torch = self.torch
        from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors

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

    # ------------------------------------------------------------------
    # 合成
    # ------------------------------------------------------------------
    def _cond_hash(self, recipe: Recipe) -> str:
        d = recipe.canonical()
        cond = {
            "algo": 4,  # モーフアルゴリズム版数(変更時にキャッシュを無効化する)
            "method": d["blend_method"],
            "bw": d["blend_weights"],
            "ckpt": self._ckpt_tag,
        }
        # 素材の実体(stat_key)もキーに含め、素材更新でモーフを再計算させる
        return hashlib.sha1(json.dumps(cond, sort_keys=True).encode("utf-8")).hexdigest()[:20]

    def _request_hash(self, recipe: Recipe, chash: str) -> str:
        d = recipe.canonical()
        d["_cond"] = chash
        return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]

    def synthesize(self, recipe: Recipe, voices_by_id: dict) -> dict:
        self.require_ready()
        import secrets

        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        # 素材の実体(stat_key)をモーフキーに含め、素材ファイル更新時に再計算させる
        stat_salt = "|".join(
            sorted(voices_by_id[vid].stat_key for vid in recipe.blend_weights if vid in voices_by_id)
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
            cond = self._conditioning_for(recipe, voices_by_id, chash)
            req = SamplingRequest(
                text=recipe.spoken_text(),
                style_caption=recipe.style_caption.strip() or None,
                seed=recipe.seed,
                num_steps=recipe.num_steps,
                t_schedule_mode=recipe.t_schedule,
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
            sorted(voices_by_id[vid].stat_key for vid in recipe.blend_weights if vid in voices_by_id)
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
            vid: voices_by_id[vid].name for vid in recipe.blend_weights if vid in voices_by_id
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
                + (f" --style-caption \"{recipe.style_caption}\"" if recipe.style_caption else "")
            ),
        }
        (preset_dir / f"{safe}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"name": safe, "artifact": artifact.name}
