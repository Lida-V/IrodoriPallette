# -*- coding: utf-8 -*-
"""README用の図を experiments/results/*.json の数値から生成する(素材名・音声は含めない)。

出力: docs/images/morph_methods.png, split_quality.png, pitch_shift_cap.png
前提: exp01〜exp06 を実行済みで experiments/results/ が存在すること(結果はGit管理外)。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

C = {"concat": "#4c78a8", "state_lerp": "#f58518", "state_lerp_nf": "#54a24b",
     "state_concat": "#e45756", "adain_state": "#b279a2", "adain_latent": "#9d755d"}
LABEL = {"concat": "concat (latent chunk interleave)", "state_lerp": "state_lerp (adopted)",
         "state_lerp_nf": "state_lerp + norm fix", "state_concat": "state concat",
         "adain_state": "AdaIN on speaker state", "adain_latent": "AdaIN on codec latent"}


def morph_methods() -> None:
    m = json.loads((RES / "exp01" / "metrics.json").read_text(encoding="utf-8"))
    pairs = list(m["pairs"].items())
    titles = ["Cross-gender pair (A: high voice, B: low voice)", "Same-gender pair (A, C)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (pname, methods), title in zip(axes, pairs, titles):
        for method, data in methods.items():
            xs = [r["ratio"] for r in data["rows"]]
            ys = [r["sim_index"] for r in data["rows"]]
            lw = 3.2 if method == "state_lerp" else 1.6
            ax.plot(xs, ys, "o-", color=C.get(method), lw=lw, label=LABEL.get(method, method))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("mix ratio r (weight of B / C)")
        ax.set_ylabel("MFCC similarity index (0 = A, 1 = B)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Voice morphing methods: how the output moves between two voices", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "morph_methods.png", dpi=130)
    plt.close(fig)


def split_quality() -> None:
    r = json.loads((RES / "exp03" / "metrics.json").read_text(encoding="utf-8"))["results"]
    order = ["s0_full", "s1_mu", "s2_ps", "s3_ps_mu", "s4_ps_full"]
    names = {"s0_full": "channel mean+std\nstat transfer\n(old)", "s1_mu": "mean-only\ntransfer",
             "s2_ps": "pitch shift\nonly", "s3_ps_mu": "pitch shift\n+ mean transfer\n(adopted)",
             "s4_ps_full": "pitch shift\n+ mean+std"}
    x = range(len(order))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [r[k]["timbre_index"] for k in order], w,
           label="timbre index (target: 1 = timbre voice)", color="#4c78a8")
    ax.bar([i + w / 2 for i in x], [r[k]["style_index"] for k in order], w,
           label="style index (target: 0 = style voice)", color="#e45756")
    ax.set_xticks(list(x))
    ax.set_xticklabels([names[k] for k in order], fontsize=8.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Timbre x style split: timbre moves while delivery stays (higher gap = better)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "split_quality.png", dpi=130)
    plt.close(fig)


def pitch_shift_cap() -> None:
    rep = json.loads((RES / "exp06" / "report.json").read_text(encoding="utf-8"))["part1"]
    order = ["A_clean", "A_ps_cap6", "A_ps_full"]
    names = {"A_clean": "original\nreference", "A_ps_cap6": "pitch shift\ncapped at +-6 st\n(adopted)",
             "A_ps_full": "full pitch shift\n(~15 st)"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    vals = [rep[k]["voiced_prob"] for k in order]
    bars = ax.bar([names[k] for k in order], vals, color=["#54a24b", "#f58518", "#e45756"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("voiced-frame probability of the decoded reference")
    ax.set_title("Large phase-vocoder shifts degrade the reference the model listens to", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "pitch_shift_cap.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    morph_methods()
    split_quality()
    pitch_shift_cap()
    print("figures ->", OUT)
