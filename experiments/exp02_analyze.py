# -*- coding: utf-8 -*-
"""
exp02: exp01の生成結果を客観指標で分析

指標:
  f0_mean      : pyinによる基本周波数平均(Hz, 有声フレームのみ)
  centroid     : スペクトル重心平均(Hz)
  sim_index    : MFCC統計ベクトルの距離比 d(x,A)/(d(x,A)+d(x,B))
                 0=A寄り, 1=B寄り。比率に対して単調に増えればモーフとして機能

出力: results/exp01/metrics.json, results/exp01/plot.png
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp01"
WAV_DIR = OUT / "wavs"
import os

VOICE_PATHS = {
    Path(os.environ[e]).stem: Path(os.environ[e])
    for e in ("PALLETTE_VOICE_A", "PALLETTE_VOICE_B", "PALLETTE_VOICE_C")
    if os.environ.get(e)
}
_STEM_A = Path(os.environ.get("PALLETTE_VOICE_A", "voiceA")).stem
_STEM_B = Path(os.environ.get("PALLETTE_VOICE_B", "voiceB")).stem

SR = 22050


def load(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    return y


def f0_mean(y: np.ndarray) -> float:
    f0, voiced, _ = librosa.pyin(
        y, fmin=60, fmax=600, sr=SR, frame_length=1024, hop_length=256
    )
    v = f0[np.isfinite(f0)]
    return float(np.median(v)) if v.size else float("nan")


def centroid(y: np.ndarray) -> float:
    c = librosa.feature.spectral_centroid(y=y, sr=SR)
    return float(np.mean(c))


def mfcc_vec(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)[1:]  # c0除外
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))

    # 素材の基準ベクトル
    refs: dict[str, dict] = {}
    for pair in manifest["pairs"].values():
        for k in (pair["voiceA"], pair["voiceB"]):
            if k not in refs:
                y = load(VOICE_PATHS[k])
                refs[k] = {"mfcc": mfcc_vec(y), "f0": f0_mean(y), "centroid": centroid(y)}
                print(f"[ref] {k}: f0={refs[k]['f0']:.1f}Hz centroid={refs[k]['centroid']:.0f}Hz")

    def analyze_wav(path: str, va: str, vb: str) -> dict:
        y = load(Path(path))
        v = mfcc_vec(y)
        dA = cos_dist(v, refs[va]["mfcc"])
        dB = cos_dist(v, refs[vb]["mfcc"])
        return {
            "f0_mean": round(f0_mean(y), 1),
            "centroid": round(centroid(y), 0),
            "d_A": round(dA, 4),
            "d_B": round(dB, 4),
            "sim_index": round(dA / (dA + dB + 1e-9), 4),
        }

    metrics: dict = {"identity": [], "pairs": {}}

    for item in manifest.get("identity", []):
        m = analyze_wav(item["path"], _STEM_A, _STEM_B)
        m["name"] = item["name"]
        metrics["identity"].append(m)
        print(f"[identity] {item['name']}: {m}")

    ratios = manifest["config"]["ratios"]
    for pair_name, pair in manifest["pairs"].items():
        va, vb = pair["voiceA"], pair["voiceB"]
        pair_metrics: dict = {}
        for method, runs in pair["methods"].items():
            rows = []
            for r, run in zip(ratios, runs):
                m = analyze_wav(run["path"], va, vb)
                m["ratio"] = r
                rows.append(m)
                print(f"[{pair_name}/{method}] r={r}: sim={m['sim_index']} "
                      f"f0={m['f0_mean']} d_A={m['d_A']} d_B={m['d_B']}")
            # 単調性スコア: sim_indexのスピアマン的単調度(隣接差分の符号一致率)
            sims = [row["sim_index"] for row in rows]
            diffs = np.diff(sims)
            mono = float(np.mean(diffs > 0)) if diffs.size else 0.0
            span = float(sims[-1] - sims[0]) if sims else 0.0
            pair_metrics[method] = {"rows": rows, "monotonicity": round(mono, 2),
                                    "span": round(span, 4)}
        metrics["pairs"][pair_name] = pair_metrics

    (OUT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- プロット ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pair_names = list(metrics["pairs"].keys())
    fig, axes = plt.subplots(2, len(pair_names), figsize=(7 * len(pair_names), 9),
                             squeeze=False)
    for col, pn in enumerate(pair_names):
        ax_sim, ax_f0 = axes[0][col], axes[1][col]
        for method, data in metrics["pairs"][pn].items():
            rs = [row["ratio"] for row in data["rows"]]
            ax_sim.plot(rs, [row["sim_index"] for row in data["rows"]], "o-", label=method)
            ax_f0.plot(rs, [row["f0_mean"] for row in data["rows"]], "o-", label=method)
        ax_sim.set_title(f"{pn}: MFCC sim_index (0=A, 1=B)")
        ax_sim.set_xlabel("ratio r (B weight)"); ax_sim.set_ylim(-0.05, 1.05)
        ax_sim.grid(alpha=0.3); ax_sim.legend(fontsize=8)
        ax_f0.set_title(f"{pn}: F0 median [Hz]")
        ax_f0.set_xlabel("ratio r (B weight)"); ax_f0.grid(alpha=0.3); ax_f0.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plot.png", dpi=110)
    print(f"[done] -> {OUT / 'metrics.json'}, {OUT / 'plot.png'}")


if __name__ == "__main__":
    main()
