# -*- coding: utf-8 -*-
"""
exp01: Irodori-TTS 声モーフィング方式の検証実験

検証する方式:
  concat      : 参照潜在をチャンク交互連結し、時間比率で混合(v4の学習時参照構成に近い)
  state_lerp  : 話者エンコーダ出力を時間リサンプル後に線形補間(ref_embed注入)
  state_lerp_nf: state_lerp + トークンノルム保存補正
  state_concat: 話者状態を比率トリムして連結
  adain_state : キャリアAの話者状態に、A/B混合のチャネル統計を移植(声質軸候補)
  adain_latent: キャリアAのcodec潜在に、B潜在のチャネル統計を移植(声質軸候補)

さらに:
  state_identity: 抽出状態の恒等性検証(通常ref経路との一致性)
  timing        : num_steps / sway でのプレビュー遅延計測

実行: C:\\AI\\Voice\\Irodori-TTS\\.venv\\Scripts\\python.exe exp01_morph_methods.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 承認なしのダウンロードを防止(キャッシュのみ使用)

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
)
from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp01"
WAV_DIR = OUT / "wavs"
EMB_DIR = OUT / "embeds"
LAT_DIR = OUT / "latents"
for d in (WAV_DIR, EMB_DIR, LAT_DIR):
    d.mkdir(parents=True, exist_ok=True)

def _voice(env: str) -> Path:
    """素材音声のパスを環境変数から取得する(素材はリポジトリに含まれない)。"""
    v = os.environ.get(env)
    if not v:
        raise SystemExit(f"環境変数 {env} に素材音声(wav)のパスを指定してください(README参照)")
    return Path(v)


VOICE_A = _voice("PALLETTE_VOICE_A")  # 高音側の素材
VOICE_B = _voice("PALLETTE_VOICE_B")  # 低音側(異性想定)の素材
VOICE_C = _voice("PALLETTE_VOICE_C")  # Aと同系統の素材
PAIRS = [
    # (name, voiceA, voiceB)  A=r0側 / B=r1側
    ("voiceA_x_voiceB", VOICE_A, VOICE_B),
    ("voiceA_x_voiceC", VOICE_A, VOICE_C),
]
FULL_METHOD_PAIR = "voiceA_x_voiceB"  # 全方式を回すペア(コントラスト大)
LIGHT_METHODS = ["concat", "state_lerp"]  # 同性ペアで回す方式

TEXT = "こんにちは。今日はいい天気ですね。この声は、ふたつの声をまぜて作っています。"
PREVIEW_TEXT = "こんにちは、テストです。"
SEED = 12345
RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]
NUM_STEPS = 40
CHUNK_SECONDS = 2.5  # concat方式のチャンク長

LOG_PATH = OUT / "log.txt"
_log_fh = open(LOG_PATH, "w", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)
    _log_fh.write(msg + "\n")
    _log_fh.flush()


# ----------------------------------------------------------------------------
# runtime
# ----------------------------------------------------------------------------

def load_runtime() -> InferenceRuntime:
    t0 = time.perf_counter()
    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v4-Small")
    key = RuntimeKey(
        checkpoint=ckpt,
        model_device="cuda",
        model_precision="bf16",
        codec_device="cuda",
        codec_precision="fp32",
    )
    rt = InferenceRuntime.from_key(key)
    log(f"[load] runtime ready in {time.perf_counter() - t0:.1f}s  ckpt={ckpt}")
    log(
        f"[load] latent_dim={rt.model_cfg.latent_dim} latent_patch={rt.model_cfg.latent_patch_size} "
        f"speaker_patch={rt.model_cfg.speaker_patch_size} speaker_dim={rt.model_cfg.speaker_dim} "
        f"max_ref_s={rt.default_max_ref_seconds} sr={rt.codec.sample_rate} hop={int(rt.codec.model.hop_length)}"
    )
    return rt


# ----------------------------------------------------------------------------
# 素材 → codec潜在 / 話者状態
# ----------------------------------------------------------------------------

def encode_material(rt: InferenceRuntime, wav_path: Path) -> torch.Tensor:
    """素材wav → codec潜在 (T, 32) fp32 cpu。runtimeの参照読み込みと同じ正規化(-16dB)。"""
    from irodori_tts.inference_runtime import _load_audio

    wav, sr = _load_audio(str(wav_path))
    lat = rt.codec.encode_waveform(
        wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True
    )  # (1, T, D)
    return lat[0].float().cpu()


def extract_speaker_tokens(rt: InferenceRuntime, latent: torch.Tensor) -> torch.Tensor:
    """codec潜在 (T,32) → 話者エンコーダ出力トークン (S, D) fp32 cpu(先頭の平均トークンは除く)。

    encode_conditions の通常参照経路をそのまま通し、返り値の ref_state から取り出す。
    """
    model = rt.model
    cfg = rt.model_cfg
    dev = rt.model_device
    dtype = next(model.parameters()).dtype

    ref_patched = patchify_latent(latent.unsqueeze(0), cfg.latent_patch_size).to(dev, dtype)
    ref_mask = torch.ones((1, ref_patched.shape[1]), dtype=torch.bool, device=dev)
    text_ids, text_mask = rt.tokenizer.batch_encode(["あ"], max_length=8)
    caption_ids = caption_mask = None
    if cfg.use_caption_condition:
        caption_ids, caption_mask = rt.caption_tokenizer.batch_encode([""], max_length=8)
        caption_mask = caption_mask.clone()
        caption_mask.zero_()
        caption_ids = caption_ids.to(dev)
        caption_mask = caption_mask.to(dev)

    with torch.inference_mode():
        _, _, ref_state, ref_mask_out, _, _ = model.encode_conditions(
            text_input_ids=text_ids.to(dev),
            text_mask=text_mask.to(dev),
            ref_latent=ref_patched,
            ref_mask=ref_mask,
            caption_input_ids=caption_ids,
            caption_mask=caption_mask,
        )
    # ref_state: (1, 1+S, D)  index0 = masked mean token
    return ref_state[0, 1:].float().cpu()


def finalize_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """混合済みトークン (S,D) → 平均トークンを先頭に付けた (S+1, D)。"""
    mean = tokens.mean(dim=0, keepdim=True)
    return torch.cat([mean, tokens], dim=0).contiguous()


def save_embed(tokens_with_mean: torch.Tensor, name: str) -> str:
    path = EMB_DIR / f"{name}.speaker.safetensors"
    save_speaker_inversion_safetensors(path, {"speaker_embedding": tokens_with_mean})
    return str(path)


def save_latent(latent: torch.Tensor, name: str) -> str:
    path = LAT_DIR / f"{name}.pt"
    torch.save(latent.contiguous(), path)
    return str(path)


# ----------------------------------------------------------------------------
# モーフィング方式
# ----------------------------------------------------------------------------

def resample_tokens(tokens: torch.Tensor, target_len: int) -> torch.Tensor:
    """(S,D) を時間軸で線形リサンプルして (target_len, D) に。"""
    if tokens.shape[0] == target_len:
        return tokens
    x = tokens.transpose(0, 1).unsqueeze(0)  # (1, D, S)
    y = torch.nn.functional.interpolate(x, size=target_len, mode="linear", align_corners=True)
    return y[0].transpose(0, 1).contiguous()


def morph_concat(latA: torch.Tensor, latB: torch.Tensor, r: float, frames_per_chunk: int) -> torch.Tensor:
    """潜在チャンク交互連結。rはBの時間比率。"""
    budget = latA.shape[0] + latB.shape[0]
    nB = int(round(budget * r))
    nB = min(nB, latB.shape[0] * 10)  # 素材が短い場合はループ許可(下でtile)
    nA = budget - nB

    def take(lat: torch.Tensor, n: int) -> list[torch.Tensor]:
        if n <= 0:
            return []
        reps = math.ceil(n / lat.shape[0])
        lat_full = lat.repeat(reps, 1)[:n]
        return list(lat_full.split(frames_per_chunk))

    chunksA = take(latA, nA)
    chunksB = take(latB, nB)
    pieces: list[torch.Tensor] = []
    ia = ib = 0
    while ia < len(chunksA) or ib < len(chunksB):
        if ia < len(chunksA):
            pieces.append(chunksA[ia]); ia += 1
        if ib < len(chunksB):
            pieces.append(chunksB[ib]); ib += 1
    return torch.cat(pieces, dim=0)


def morph_state_lerp(tokA: torch.Tensor, tokB: torch.Tensor, r: float, norm_fix: bool) -> torch.Tensor:
    target = max(4, int(round((1 - r) * tokA.shape[0] + r * tokB.shape[0])))
    a = resample_tokens(tokA, target)
    b = resample_tokens(tokB, target)
    mixed = (1 - r) * a + r * b
    if norm_fix:
        target_norm = (1 - r) * a.norm(dim=-1, keepdim=True) + r * b.norm(dim=-1, keepdim=True)
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return mixed


def morph_state_concat(tokA: torch.Tensor, tokB: torch.Tensor, r: float) -> torch.Tensor:
    budget = tokA.shape[0] + tokB.shape[0]
    nB = int(round(budget * r))
    nA = budget - nB
    nA = min(nA, tokA.shape[0])
    nB = min(nB, tokB.shape[0])
    if nA <= 0:
        return tokB[:nB]
    if nB <= 0:
        return tokA[:nA]
    return torch.cat([tokA[:nA], tokB[:nB]], dim=0)


def adain(carrier: torch.Tensor, statsA: torch.Tensor, statsB: torch.Tensor, r: float) -> torch.Tensor:
    """carrier (T,D) のチャネル統計を、(1-r)*A + r*B の統計に移植。statsX は (T_x, D) の元系列。"""
    muC, sdC = carrier.mean(0), carrier.std(0).clamp_min(1e-6)
    muA, sdA = statsA.mean(0), statsA.std(0).clamp_min(1e-6)
    muB, sdB = statsB.mean(0), statsB.std(0).clamp_min(1e-6)
    mu = (1 - r) * muA + r * muB
    sd = (1 - r) * sdA + r * sdB
    return (carrier - muC) / sdC * sd + mu


# ----------------------------------------------------------------------------
# 生成
# ----------------------------------------------------------------------------

def synthesize(rt: InferenceRuntime, name: str, *, ref_latents=None, ref_embed=None,
               text: str = TEXT, num_steps: int = NUM_STEPS, t_schedule: str = "linear",
               seed: int = SEED) -> dict:
    req = SamplingRequest(
        text=text,
        ref_latents=ref_latents,
        ref_embed=ref_embed,
        seed=seed,
        num_steps=num_steps,
        t_schedule_mode=t_schedule,
    )
    t0 = time.perf_counter()
    res = rt.synthesize(req)
    wall = time.perf_counter() - t0
    out_path = WAV_DIR / f"{name}.wav"
    save_wav(out_path, res.audio, res.sample_rate)
    dur = res.audio.shape[-1] / res.sample_rate
    stages = {k: round(v, 3) for k, v in res.stage_timings}
    log(f"[gen] {name}: {dur:.2f}s audio, wall={wall:.2f}s stages={stages}")
    return {"name": name, "path": str(out_path), "wall_sec": round(wall, 3),
            "audio_sec": round(dur, 3), "stages": stages}


# ----------------------------------------------------------------------------
# メイン
# ----------------------------------------------------------------------------

def main() -> None:
    rt = load_runtime()
    frames_per_chunk = max(1, int(round(CHUNK_SECONDS * rt.codec.sample_rate / int(rt.codec.model.hop_length))))
    manifest: dict = {"pairs": {}, "timing": [], "config": {
        "text": TEXT, "seed": SEED, "ratios": RATIOS, "num_steps": NUM_STEPS,
        "chunk_frames": frames_per_chunk,
    }}

    # ---- 素材の潜在・状態を準備 --------------------------------------------
    materials: dict[str, dict] = {}
    for _, pa, pb in PAIRS:
        for p in (pa, pb):
            key = p.stem
            if key in materials:
                continue
            t0 = time.perf_counter()
            lat = encode_material(rt, p)
            tok = extract_speaker_tokens(rt, lat)
            materials[key] = {"path": str(p), "latent": lat, "tokens": tok}
            log(f"[mat] {key}: latent {tuple(lat.shape)}, tokens {tuple(tok.shape)} "
                f"({time.perf_counter() - t0:.2f}s)")

    # ---- 恒等性検証: 通常ref経路 vs 抽出状態注入 ---------------------------
    for key in (VOICE_A.stem, VOICE_B.stem):
        lat_path = save_latent(materials[key]["latent"], f"identity_{key}")
        manifest.setdefault("identity", []).append(
            synthesize(rt, f"identity_ref_{key}", ref_latents=[lat_path]))
        emb_path = save_embed(finalize_tokens(materials[key]["tokens"]), f"identity_{key}")
        manifest["identity"].append(
            synthesize(rt, f"identity_state_{key}", ref_embed=emb_path))

    # ---- モーフィング方式 × 比率 -------------------------------------------
    for pair_name, pa, pb in PAIRS:
        A, B = materials[pa.stem], materials[pb.stem]
        methods = (["concat", "state_lerp", "state_lerp_nf", "state_concat",
                    "adain_state", "adain_latent"]
                   if pair_name == FULL_METHOD_PAIR else LIGHT_METHODS)
        pair_entry = {"voiceA": pa.stem, "voiceB": pb.stem, "methods": {}}
        manifest["pairs"][pair_name] = pair_entry

        for method in methods:
            runs = []
            for r in RATIOS:
                tag = f"{pair_name}__{method}__r{int(r * 100):03d}"
                try:
                    if method == "concat":
                        lat = morph_concat(A["latent"], B["latent"], r, frames_per_chunk)
                        runs.append(synthesize(rt, tag, ref_latents=[save_latent(lat, tag)]))
                    elif method in ("state_lerp", "state_lerp_nf"):
                        tok = morph_state_lerp(A["tokens"], B["tokens"], r,
                                               norm_fix=method.endswith("nf"))
                        runs.append(synthesize(rt, tag,
                                               ref_embed=save_embed(finalize_tokens(tok), tag)))
                    elif method == "state_concat":
                        tok = morph_state_concat(A["tokens"], B["tokens"], r)
                        runs.append(synthesize(rt, tag,
                                               ref_embed=save_embed(finalize_tokens(tok), tag)))
                    elif method == "adain_state":
                        tok = adain(A["tokens"], A["tokens"], B["tokens"], r)
                        runs.append(synthesize(rt, tag,
                                               ref_embed=save_embed(finalize_tokens(tok), tag)))
                    elif method == "adain_latent":
                        lat = adain(A["latent"], A["latent"], B["latent"], r)
                        runs.append(synthesize(rt, tag, ref_latents=[save_latent(lat, tag)]))
                except Exception:
                    log(f"[ERROR] {tag}\n{traceback.format_exc()}")
            pair_entry["methods"][method] = runs

    # ---- タイミング検証(プレビュー遅延) -----------------------------------
    lat_path = save_latent(materials[VOICE_A.stem]["latent"], "timing_ref")
    emb_path = save_embed(finalize_tokens(materials[VOICE_A.stem]["tokens"]), "timing_ref")
    # ウォームアップ
    synthesize(rt, "timing_warmup", ref_latents=[lat_path], text=PREVIEW_TEXT, num_steps=8,
               t_schedule="sway")
    for steps, sched in [(40, "linear"), (16, "sway"), (12, "sway"), (8, "sway"), (6, "sway")]:
        for src, kw in [("latent", {"ref_latents": [lat_path]}), ("embed", {"ref_embed": emb_path})]:
            info = synthesize(rt, f"timing_{src}_{sched}{steps}", text=PREVIEW_TEXT,
                              num_steps=steps, t_schedule=sched, **kw)
            info.update({"steps": steps, "schedule": sched, "ref_source": src})
            manifest["timing"].append(info)

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[done] manifest -> {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
