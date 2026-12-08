# -*- coding: utf-8 -*-
"""v5移行の検証: (1)状態注入の恒等性 (2)ブレンドの中間性 (3)演技の指定方法の比較。

(3)は「声質素材の声で、話し方素材のように読む」を次の2通りで作って比べる。
  caption: 声質素材 + style_caption + タグ(v5の公式経路)
  split  : engine の分離モード(ピッチシフト+平均統計移植)

素材は config.json の voiceDirs にあるボイス名で指定する:
  PALLETTE_CASES="声質|話し方|style_caption|開きタグ|閉じタグ;;..."
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

import librosa  # noqa: E402
from engine import MorphEngine, Recipe  # noqa: E402
from library import VoiceLibrary  # noqa: E402

TEXT = "今日は本当にありがとう。また一緒に出かけようね。"
OUT = ROOT / "experiments" / "results" / "exp07"
OUT.mkdir(parents=True, exist_ok=True)


def measure(path):
    y, sr = librosa.load(str(path), sr=22050)
    y, _ = librosa.effects.trim(y, top_db=40)
    f0 = librosa.pyin(y, fmin=70, fmax=700, sr=sr)[0]
    voiced = f0[np.isfinite(f0)]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)[1:].mean(1)
    stats = {
        "sec": round(len(y) / sr, 2),
        "voiced": round(float(len(voiced) / max(1, len(f0))), 2),
        "f0": round(float(np.median(voiced)), 1) if len(voiced) else 0.0,
        "f0_sd_st": round(float(np.std(12 * np.log2(voiced))), 2) if len(voiced) else 0.0,
    }
    return stats, mfcc


def index(v, a, b):
    """0 = aに近い, 1 = bに近い"""
    da, db = np.linalg.norm(v - a), np.linalg.norm(v - b)
    return round(float(da / (da + db + 1e-9)), 2)


def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    library = VoiceLibrary(
        [Path(d) if Path(d).is_absolute() else ROOT / d for d in cfg["voiceDirs"]]
    )
    voices = {v.voice_id: v for v in library.scan()}
    by_name = {v.name: v.voice_id for v in voices.values()}
    engine = MorphEngine(cfg)
    engine._load()
    engine.require_ready()

    from irodori_tts.inference_runtime import SamplingRequest, save_wav

    def run(label, **recipe):
        recipe.setdefault("text", TEXT)
        meta = engine.synthesize(Recipe.from_dict({"seed": 12345, **recipe}), voices)
        stats, vec = measure(ROOT / "cache" / "audio" / Path(meta["url"]).name)
        (OUT / f"{label}.wav").write_bytes(
            (ROOT / "cache" / "audio" / Path(meta["url"]).name).read_bytes()
        )
        print(label, json.dumps(stats, ensure_ascii=False), flush=True)
        return vec

    cases = [c.split("|") for c in os.environ["PALLETTE_CASES"].split(";;")]

    # (1) 恒等性: 通常の参照経路 vs 話者状態の注入
    a, b = by_name[cases[0][0]], by_name[cases[1][0]]
    res = engine.runtime.synthesize(
        SamplingRequest(text=TEXT, seed=12345, ref_wavs=[str(f) for f in voices[a].files])
    )
    save_wav(OUT / "identity_ref.wav", res.audio, res.sample_rate)
    ref_stats, ref_vec = measure(OUT / "identity_ref.wav")
    print("identity_ref", ref_stats)
    va = run("identity_inject", blend_weights={a: 1})
    vb = run("blend_other", blend_weights={b: 1})
    print("identity dist", round(float(np.linalg.norm(ref_vec - va)), 3),
          "/ 2声間の距離", round(float(np.linalg.norm(va - vb)), 3))

    # (2) ブレンドの中間性
    for r in (0.25, 0.5, 0.75):
        v = run(f"blend_{int(r * 100)}", blend_weights={a: 1 - r, b: r})
        print("  index", index(v, va, vb))

    # (3) 演技の指定方法
    for i, (timbre, style, caption, open_tag, close_tag) in enumerate(cases):
        t, s = by_name[timbre], by_name[style]
        print(f"--- case{i}: 声質={timbre} 話し方={style}")
        print("  話し方素材そのもの", measure(voices[s].files[0])[0])
        vt = run(f"case{i}_plain", blend_weights={t: 1})
        vs = run(f"case{i}_style_voice", blend_weights={s: 1})
        vc = run(f"case{i}_caption", blend_weights={t: 1}, style_caption=caption,
                 text=f"{open_tag}{TEXT}{close_tag}")
        vh = run(f"case{i}_split", mode="split", timbre_weights={t: 1}, style_weights={s: 1})
        print("  声の寄り(0=声質素材, 1=話し方素材の人): caption",
              index(vc, vt, vs), "split", index(vh, vt, vs))


if __name__ == "__main__":
    main()
