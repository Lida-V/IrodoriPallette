# -*- coding: utf-8 -*-
"""
exp03: 分離モード(声質×口調)の品質診断と改善手法の比較

課題: exp01は「出力が全体としてA/Bどちらに近いか」しか測っておらず、
      分離モードの本質である「口調の保存」を測っていなかった。

ここでは 声質=声B(B) × 口調=声A(A) を対象に:
  timbre_index : 音色がBに移ったか(MFCC距離比 + F0レジスタ)→ 1が理想
  style_index  : 話し方がAのままか(レジスタ正規化後の抑揚・テンポ・間)→ 0が理想

比較する構成:
  base_A / base_B : 純粋クローン(基準点)
  s0_full   : 現行実装(全チャネル μσ 移植)
  s1_mu     : 平均のみ移植
  s2_ps     : ピッチシフトのみ(キャリアをB音域へ。抑揚カーブ・タイミング完全保存)
  s3_ps_mu  : ピッチシフト + 平均移植
  s4_ps_full: ピッチシフト + 全μσ移植
  s5_ps_mu_topup : s3 + B話者状態を30%連結(類似ブースト)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = r"C:\AI\Voice\Irodori-TTS"
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from irodori_tts.codec import patchify_latent  # noqa: E402
from irodori_tts.inference_runtime import (  # noqa: E402
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
    save_wav,
    _load_audio,
)
from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp03"
WAV_DIR = OUT / "wavs"
ART_DIR = OUT / "artifacts"
for d in (WAV_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

def _voice(env: str) -> Path:
    """素材音声のパスを環境変数から取得する(素材はリポジトリに含まれない)。"""
    v = os.environ.get(env)
    if not v:
        raise SystemExit(f"環境変数 {env} に素材音声(wav)のパスを指定してください(README参照)")
    return Path(v)

VOICE_A = _voice("PALLETTE_VOICE_A")  # 口調担当(スタイルキャリア)
VOICE_B = _voice("PALLETTE_VOICE_B")  # 声質担当

TEXTS = [
    "こんにちは。今日はとてもいい天気ですね。散歩にでも行きましょうか。",
    "ねえ、聞いてください。昨日、すごく面白いことがあったんですよ。本当にびっくりしました。",
]
SEED = 12345
NUM_STEPS = 40

LOG = open(OUT / "log.txt", "w", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def load_runtime() -> InferenceRuntime:
    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v4-Small")
    key = RuntimeKey(
        checkpoint=ckpt, model_device="cuda", model_precision="bf16",
        codec_device="cuda", codec_precision="fp32",
    )
    rt = InferenceRuntime.from_key(key)
    log("[load] runtime ready")
    return rt


# ---------------------------------------------------------------- materials
def encode_wav_tensor(rt, wav, sr) -> torch.Tensor:
    lat = rt.codec.encode_waveform(
        wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True
    )
    return lat[0].float().cpu()


def extract_tokens(rt, latent: torch.Tensor) -> torch.Tensor:
    model, cfg, dev = rt.model, rt.model_cfg, rt.model_device
    dtype = next(model.parameters()).dtype
    ref_patched = patchify_latent(latent.unsqueeze(0), cfg.latent_patch_size).to(dev, dtype)
    ref_mask = torch.ones((1, ref_patched.shape[1]), dtype=torch.bool, device=dev)
    text_ids, text_mask = rt.tokenizer.batch_encode(["あ"], max_length=8)
    cap_ids = cap_mask = None
    if cfg.use_caption_condition:
        cap_ids, cap_mask = rt.caption_tokenizer.batch_encode([""], max_length=8)
        cap_mask = cap_mask.clone(); cap_mask.zero_()
        cap_ids = cap_ids.to(dev); cap_mask = cap_mask.to(dev)
    with torch.inference_mode():
        _, _, ref_state, _, _, _ = model.encode_conditions(
            text_input_ids=text_ids.to(dev), text_mask=text_mask.to(dev),
            ref_latent=ref_patched, ref_mask=ref_mask,
            caption_input_ids=cap_ids, caption_mask=cap_mask,
        )
    return ref_state[0, 1:].float().cpu().contiguous()


def finalize(tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([tokens.mean(0, keepdim=True), tokens], dim=0).contiguous()


def f0_median_hz(y: np.ndarray, sr: int) -> float:
    import librosa

    f0, _, _ = librosa.pyin(y, fmin=60, fmax=600, sr=sr, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0)]
    return float(np.median(v)) if v.size else float("nan")


# ---------------------------------------------------------------- morphs
def pitch_shift_wav(y: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    import librosa

    if abs(semitones) < 0.05:
        return y
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=semitones)


def adain(carrier: torch.Tensor, target: torch.Tensor, mode: str) -> torch.Tensor:
    mu_c, sd_c = carrier.mean(0), carrier.std(0).clamp_min(1e-6)
    mu_t, sd_t = target.mean(0), target.std(0).clamp_min(1e-6)
    if mode == "mu":
        return carrier + (mu_t - mu_c)
    return (carrier - mu_c) / sd_c * sd_t + mu_t


# ---------------------------------------------------------------- synth
def synth(rt, name, *, ref_embed=None, ref_latents=None, text, seed=SEED) -> Path:
    req = SamplingRequest(
        text=text, ref_embed=ref_embed, ref_latents=ref_latents,
        seed=seed, num_steps=NUM_STEPS,
    )
    res = rt.synthesize(req)
    out = WAV_DIR / f"{name}.wav"
    save_wav(out, res.audio, res.sample_rate)
    log(f"[gen] {name}: {res.audio.shape[-1]/res.sample_rate:.2f}s")
    return out


def main() -> None:
    import librosa

    rt = load_runtime()

    # ---- 素材の読み込み・分析 ----
    wavA, srA = _load_audio(str(VOICE_A))
    wavB, srB = _load_audio(str(VOICE_B))
    yA = wavA.mean(0).numpy() if wavA.ndim == 2 else wavA.numpy()
    yB = wavB.mean(0).numpy() if wavB.ndim == 2 else wavB.numpy()
    f0A = f0_median_hz(librosa.resample(yA, orig_sr=srA, target_sr=22050), 22050)
    f0B = f0_median_hz(librosa.resample(yB, orig_sr=srB, target_sr=22050), 22050)
    shift_st = 12.0 * math.log2(f0B / f0A)
    log(f"[mat] f0A={f0A:.1f}Hz f0B={f0B:.1f}Hz shift={shift_st:+.2f}st")

    latA = encode_wav_tensor(rt, wavA, srA)
    latB = encode_wav_tensor(rt, wavB, srB)
    tokB = extract_tokens(rt, latB)
    tokA = extract_tokens(rt, latA)

    # ピッチシフト済みキャリア(A音声をB音域へ)
    yA_ps = pitch_shift_wav(yA.astype(np.float32), srA, shift_st)
    latA_ps = encode_wav_tensor(rt, torch.from_numpy(yA_ps).unsqueeze(0), srA)

    # ---- 構成ごとの条件付けを準備 ----
    def emb_path(name: str, tokens: torch.Tensor) -> str:
        p = ART_DIR / f"{name}.speaker.safetensors"
        save_speaker_inversion_safetensors(p, {"speaker_embedding": finalize(tokens)})
        return str(p)

    def lat_path(name: str, lat: torch.Tensor) -> str:
        p = ART_DIR / f"{name}.pt"
        torch.save(lat.contiguous(), p)
        return str(p)

    def topup_tokens(hybrid_lat: torch.Tensor, ratio: float) -> torch.Tensor:
        th = extract_tokens(rt, hybrid_lat)
        n = max(1, int(round(tokB.shape[0] * ratio)))
        return torch.cat([th, tokB[:n]], dim=0)

    configs: dict[str, dict] = {
        "base_A": {"ref_embed": emb_path("base_A", tokA)},
        "base_B": {"ref_embed": emb_path("base_B", tokB)},
        "s0_full": {"ref_latents": [lat_path("s0", adain(latA, latB, "full"))]},
        "s1_mu": {"ref_latents": [lat_path("s1", adain(latA, latB, "mu"))]},
        "s2_ps": {"ref_latents": [lat_path("s2", latA_ps)]},
        "s3_ps_mu": {"ref_latents": [lat_path("s3", adain(latA_ps, latB, "mu"))]},
        "s4_ps_full": {"ref_latents": [lat_path("s4", adain(latA_ps, latB, "full"))]},
        "s5_ps_mu_topup": {"ref_embed": emb_path("s5", topup_tokens(adain(latA_ps, latB, "mu"), 0.3))},
    }

    manifest = {"f0A": f0A, "f0B": f0B, "shift_st": shift_st, "texts": TEXTS, "runs": {}}
    for name, cond in configs.items():
        paths = []
        for i, text in enumerate(TEXTS):
            try:
                paths.append(str(synth(rt, f"{name}_t{i}", text=text, **cond)))
            except Exception:
                log(f"[ERROR] {name}_t{i}\n{traceback.format_exc()}")
        manifest["runs"][name] = {"cond": {k: v for k, v in cond.items()}, "wavs": paths}

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    log("[done] generation complete")


if __name__ == "__main__":
    main()
