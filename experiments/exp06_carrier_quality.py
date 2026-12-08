# -*- coding: utf-8 -*-
"""
exp06: 分離モードの「機械ボイス化」の原因診断と修正候補の比較

Part 1: モデルに渡している参照潜在をcodecでデコードし、
        「モデルが聴いている音」の品質劣化がどの操作で起きるかを特定
        (ピッチシフト量 / STFT設定 / 平均移植 のどれが犯人か)

Part 2: 修正候補でTTS生成し、品質プロキシ + 声質/口調指標を計測
        cur    : 現行(フルシフト14.9st + μ移植)
        fft    : 現行 + STFT長め(n_fft=4096)
        cap6   : シフト±6st上限 + μ移植
        cap6tp : cap6 + クリーンB話者状態を35%連結(トップアップ)
        clean  : シフトなし + μ移植 + B状態50%連結(DSP完全不使用)
"""
from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = r"C:\AI\Voice\Irodori-TTS"
sys.path.insert(0, REPO)

import librosa  # noqa: E402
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
OUT = HERE / "results" / "exp06"
WAV_DIR = OUT / "wavs"
DEC_DIR = OUT / "decoded_refs"
ART_DIR = OUT / "artifacts"
for d in (WAV_DIR, DEC_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

def _voice(env: str) -> Path:
    """素材音声のパスを環境変数から取得する(素材はリポジトリに含まれない)。"""
    v = os.environ.get(env)
    if not v:
        raise SystemExit(f"環境変数 {env} に素材音声(wav)のパスを指定してください(README参照)")
    return Path(v)

VOICE_A = _voice("PALLETTE_VOICE_A")  # 口調担当(スタイルキャリア)
VOICE_B = _voice("PALLETTE_VOICE_B")  # 声質担当
TEXT = "こんにちは。今日はとてもいい天気ですね。散歩にでも行きましょうか。"
SEED = 12345
FULL_SHIFT = None  # 実測から算出
SR_AN = 22050

LOG = open(OUT / "log.txt", "w", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


# ---------------------------------------------------------------- 品質プロキシ
def quality_proxies(y: np.ndarray, sr: int = SR_AN) -> dict:
    """機械音・金属音の検出プロキシ。
    voiced_prob: pyinの有声確率平均(低い=ピッチ構造が壊れている)
    flatness   : 有声区間のスペクトル平坦度(高い=倍音構造が濁っている)
    jitter     : F0の局所変動(高い=ピッチが不安定)
    """
    f0, vflag, vprob = librosa.pyin(
        y, fmin=60, fmax=600, sr=sr, frame_length=1024, hop_length=256
    )
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    flat = librosa.feature.spectral_flatness(S=S)[0]
    n = min(len(flat), len(vflag))
    voiced = vflag[:n].astype(bool)
    flat_v = float(np.mean(flat[:n][voiced])) if voiced.any() else float(np.mean(flat))
    v = f0[np.isfinite(f0)]
    jitter = float(np.mean(np.abs(np.diff(v)) / v[:-1])) if v.size > 2 else 0.0
    return {
        "voiced_prob": round(float(np.nanmean(vprob)), 3),
        "flatness_v": round(flat_v, 4),
        "jitter": round(jitter, 4),
    }


def mfcc_vec(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=SR_AN, n_mfcc=20)[1:]
    return np.concatenate([m.mean(1), m.std(1)])


def cos_dist(a, b) -> float:
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def reg_st(y: np.ndarray) -> float:
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=600, sr=SR_AN, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0)]
    return float(12 * np.log2(np.median(v) / 55.0)) if v.size else 0.0


# ---------------------------------------------------------------- ヘルパ
def load_runtime() -> InferenceRuntime:
    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v4-Small")
    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=ckpt, model_device="cuda", model_precision="bf16",
        codec_device="cuda", codec_precision="fp32"))
    log("[load] runtime ready")
    return rt


def encode(rt, y: np.ndarray, sr: int) -> torch.Tensor:
    wav = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
    return rt.codec.encode_waveform(
        wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True
    )[0].float().cpu()


def decode_to_np(rt, lat: torch.Tensor) -> np.ndarray:
    audio = rt.codec.decode_latent(lat.unsqueeze(0)).float().cpu()[0, 0].numpy()
    return librosa.resample(audio, orig_sr=rt.codec.sample_rate, target_sr=SR_AN)


def extract_tokens(rt, latent: torch.Tensor) -> torch.Tensor:
    model, cfg, dev = rt.model, rt.model_cfg, rt.model_device
    dtype = next(model.parameters()).dtype
    ref = patchify_latent(latent.unsqueeze(0), cfg.latent_patch_size).to(dev, dtype)
    mask = torch.ones((1, ref.shape[1]), dtype=torch.bool, device=dev)
    tid, tmask = rt.tokenizer.batch_encode(["あ"], max_length=8)
    cid = cmask = None
    if cfg.use_caption_condition:
        cid, cmask = rt.caption_tokenizer.batch_encode([""], max_length=8)
        cmask = cmask.clone(); cmask.zero_()
        cid = cid.to(dev); cmask = cmask.to(dev)
    with torch.inference_mode():
        _, _, st, _, _, _ = model.encode_conditions(
            text_input_ids=tid.to(dev), text_mask=tmask.to(dev),
            ref_latent=ref, ref_mask=mask, caption_input_ids=cid, caption_mask=cmask)
    return st[0, 1:].float().cpu().contiguous()


def finalize(tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([tokens.mean(0, keepdim=True), tokens], dim=0).contiguous()


def synth(rt, name, *, ref_embed=None, ref_latents=None) -> Path:
    res = rt.synthesize(SamplingRequest(
        text=TEXT, ref_embed=ref_embed, ref_latents=ref_latents, seed=SEED, num_steps=40))
    out = WAV_DIR / f"{name}.wav"
    save_wav(out, res.audio, res.sample_rate)
    log(f"[gen] {name}: {res.audio.shape[-1] / res.sample_rate:.2f}s")
    return out


def main() -> None:
    rt = load_runtime()

    wavA, srA = _load_audio(str(VOICE_A))
    wavB, srB = _load_audio(str(VOICE_B))
    yA = (wavA.mean(0) if wavA.ndim == 2 else wavA).numpy().astype(np.float32)
    yB = (wavB.mean(0) if wavB.ndim == 2 else wavB).numpy().astype(np.float32)

    yA22 = librosa.resample(yA, orig_sr=srA, target_sr=SR_AN)
    yB22 = librosa.resample(yB, orig_sr=srB, target_sr=SR_AN)
    f0A = float(np.nanmedian(librosa.pyin(yA22, fmin=60, fmax=600, sr=SR_AN)[0]))
    f0B = float(np.nanmedian(librosa.pyin(yB22, fmin=60, fmax=600, sr=SR_AN)[0]))
    full_shift = 12.0 * math.log2(f0B / f0A)
    log(f"[mat] f0A={f0A:.1f} f0B={f0B:.1f} full_shift={full_shift:+.2f}st")

    def ps(y, sr, st, **kw):
        return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=st, **kw)

    latA = encode(rt, yA, srA)
    latB = encode(rt, yB, srB)
    muA, muB = latA.mean(0), latB.mean(0)
    tokB = extract_tokens(rt, latB)

    s09 = full_shift * 0.9
    cap6 = math.copysign(min(6.0, abs(full_shift)), full_shift)

    lat_cur = encode(rt, ps(yA, srA, s09), srA)
    lat_fft = encode(rt, ps(yA, srA, s09, n_fft=4096, hop_length=1024), srA)
    lat_cap6 = encode(rt, ps(yA, srA, cap6), srA)

    # ---------------- Part 1: 参照そのものの品質診断 ----------------
    log("\n=== Part1: モデルが聴いている参照音声の品質 ===")
    part1 = {}
    variants = {
        "A_clean": latA,
        "A_ps_full": lat_cur,
        "A_ps_full_fft4096": lat_fft,
        "A_ps_cap6": lat_cap6,
        "A_clean_mu": (latA + 0.9 * (muB - muA)),
        "A_ps_full_mu": (lat_cur + 0.9 * (muB - lat_cur.mean(0))),
        "A_ps_cap6_mu": (lat_cap6 + 0.9 * (muB - lat_cap6.mean(0))),
    }
    for name, lat in variants.items():
        y = decode_to_np(rt, lat)
        import soundfile as sf
        sf.write(DEC_DIR / f"{name}.wav", y, SR_AN)
        q = quality_proxies(y)
        part1[name] = q
        log(f"[ref-quality] {name:<22} voiced={q['voiced_prob']:.3f} "
            f"flat={q['flatness_v']:.4f} jitter={q['jitter']:.4f}")

    # ---------------- Part 2: 修正候補のTTS生成 ----------------
    log("\n=== Part2: 修正候補の生成と計測 ===")

    def emb(name, tokens):
        p = ART_DIR / f"{name}.speaker.safetensors"
        save_speaker_inversion_safetensors(p, {"speaker_embedding": finalize(tokens)})
        return str(p)

    def latf(name, lat):
        p = ART_DIR / f"{name}.pt"
        torch.save(lat.contiguous(), p)
        return str(p)

    def topup(lat_hybrid, ratio):
        th = extract_tokens(rt, lat_hybrid)
        n = max(1, int(round(tokB.shape[0] * ratio)))
        return torch.cat([th, tokB[:n]], dim=0)

    lat_cap6mu = (lat_cap6 + 0.9 * (muB - lat_cap6.mean(0))).contiguous()
    lat_cleanmu = (latA + 0.9 * (muB - muA)).contiguous()
    lat_curmu = (lat_cur + 0.9 * (muB - lat_cur.mean(0))).contiguous()

    configs = {
        "base_A": {"ref_latents": [latf("baseA", latA)]},
        "base_B": {"ref_latents": [latf("baseB", latB)]},
        "cur": {"ref_latents": [latf("cur", lat_curmu)]},
        "fft": {"ref_latents": [latf("fft", (lat_fft + 0.9 * (muB - lat_fft.mean(0))))]},
        "cap6": {"ref_latents": [latf("cap6", lat_cap6mu)]},
        "cap6tp": {"ref_embed": emb("cap6tp", topup(lat_cap6mu, 0.35))},
        "clean_tp50": {"ref_embed": emb("clean50", topup(lat_cleanmu, 0.5))},
    }
    refA_v, refB_v = mfcc_vec(yA22), mfcc_vec(yB22)
    part2 = {}
    for name, cond in configs.items():
        try:
            p = synth(rt, name, **cond)
        except Exception:
            log(f"[ERROR] {name}\n{traceback.format_exc()}")
            continue
        y, _ = librosa.load(p, sr=SR_AN, mono=True)
        y, _ = librosa.effects.trim(y, top_db=35)
        q = quality_proxies(y)
        v = mfcc_vec(y)
        dA, dB = cos_dist(v, refA_v), cos_dist(v, refB_v)
        row = {**q, "sim": round(dA / (dA + dB + 1e-9), 3), "reg_st": round(reg_st(y), 2)}
        part2[name] = row
        log(f"[out] {name:<11} sim={row['sim']:.3f} reg={row['reg_st']:>6.2f} "
            f"voiced={row['voiced_prob']:.3f} flat={row['flatness_v']:.4f} jitter={row['jitter']:.4f}")

    (OUT / "report.json").write_text(
        json.dumps({"part1": part1, "part2": part2, "full_shift": full_shift},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("[done]")


if __name__ == "__main__":
    main()
