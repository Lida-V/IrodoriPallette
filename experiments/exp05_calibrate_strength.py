# -*- coding: utf-8 -*-
"""
exp05: 新分離エンジン(サーバーAPI経由)の強度キャリブレーション

声質=声B × 口調=声A を strength 0.6/0.75/0.9/1.0/1.2 で生成し、
出力の音域(semitone中央値)が「純声Bクローンの音域」にどれだけ近いか
+ MFCC類似を測る。逆方向(声質=声A×口調=声B)も要チェック。
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import librosa
import numpy as np

BASE = "http://127.0.0.1:7862"
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp05"
OUT.mkdir(parents=True, exist_ok=True)
def _voice(env: str) -> Path:
    """素材音声のパスを環境変数から取得する(素材はリポジトリに含まれない)。"""
    v = os.environ.get(env)
    if not v:
        raise SystemExit(f"環境変数 {env} に素材音声(wav)のパスを指定してください(README参照)")
    return Path(v)


TEXT = "こんにちは。今日はとてもいい天気ですね。散歩にでも行きましょうか。"
SEED = 12345
VOICE_A_ID = os.environ["PALLETTE_VOICE_A_ID"]  # GET /api/voices の id
VOICE_B_ID = os.environ["PALLETTE_VOICE_B_ID"]
SR = 22050


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_wav(url: str, name: str) -> Path:
    dst = OUT / f"{name}.wav"
    urllib.request.urlretrieve(BASE + url, dst)
    return dst


def reg_and_mfcc(path: Path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=600, sr=SR, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0)]
    reg = 12 * np.log2(np.median(v) / 55.0) if v.size else 0.0
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)[1:]
    return float(reg), np.concatenate([m.mean(1), m.std(1)])


def cos_dist(a, b):
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def synth(name: str, recipe: dict) -> Path:
    r = post("/api/synthesize", {"recipe": recipe, "final": True})
    if "error" in r:
        raise RuntimeError(f"{name}: {r['error']}")
    print(f"[gen] {name}: {r['audio_sec']}s wall={r['wall_sec']}s cached={r['cached']}")
    return fetch_wav(r["url"], name)


def main() -> None:
    base = {"text": TEXT, "seed": SEED, "num_steps": 40}
    runs = {}
    # 基準
    runs["pure_voiceA"] = synth("pure_voiceA", {**base, "mode": "blend",
                                                "blend_weights": {VOICE_A_ID: 1.0}})
    runs["pure_voiceB"] = synth("pure_voiceB", {**base, "mode": "blend",
                                              "blend_weights": {VOICE_B_ID: 1.0}})
    # 正方向: 声質=声B × 口調=声A
    for s in (0.6, 0.75, 0.9, 1.0, 1.2):
        runs[f"fw_{s}"] = synth(f"fw_{s}", {**base, "mode": "split",
                                            "timbre_weights": {VOICE_B_ID: 1.0},
                                            "style_weights": {VOICE_A_ID: 1.0},
                                            "split_strength": s})
    # 逆方向: 声質=声A × 口調=声B
    runs["rev_0.75"] = synth("rev_0.75", {**base, "mode": "split",
                                          "timbre_weights": {VOICE_A_ID: 1.0},
                                          "style_weights": {VOICE_B_ID: 1.0},
                                          "split_strength": 0.75})

    # 素材MFCC
    refs = {}
    for nm, env in [("voiceA", "PALLETTE_VOICE_A"), ("voiceB", "PALLETTE_VOICE_B")]:
        y, _ = librosa.load(_voice(env), sr=SR, mono=True)
        m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)[1:]
        refs[nm] = np.concatenate([m.mean(1), m.std(1)])

    print(f"\n{'name':<12} {'reg[st]':>8} {'d_voiceA':>9} {'d_voiceB':>8} {'sim(0=澄,1=透)':>14}")
    report = {}
    for name, path in runs.items():
        reg, vec = reg_and_mfcc(path)
        dA, dB = cos_dist(vec, refs["voiceA"]), cos_dist(vec, refs["voiceB"])
        sim = dA / (dA + dB + 1e-9)
        report[name] = {"reg_st": round(reg, 2), "sim": round(sim, 3)}
        print(f"{name:<12} {reg:>8.2f} {dA:>9.4f} {dB:>8.4f} {sim:>14.3f}")

    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
