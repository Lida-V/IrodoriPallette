# -*- coding: utf-8 -*-
"""
exp04: exp03の生成結果を「声質」と「口調」の別軸で採点

timbre_index: 音色の位置(0=声AA, 1=声BB)
  - MFCC統計ベクトルの距離比 + F0レジスタ(semitone)のA→B軸上の位置
style_index : 話し方の位置(0=Aの話し方, 1=Bの話し方)
  - レジスタ正規化した抑揚(std/range/変化量)・発話テンポ・間・音量ダイナミクス
    を base_A / base_B(同一テキスト生成)を両端とした軸上の位置で採点

理想の分離(声質=B×口調=A): timbre_index→1, style_index→0
separation = timbre_index - style_index(大きいほど良い)
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp03"
def _voice(env: str) -> Path:
    """素材音声のパスを環境変数から取得する(素材はリポジトリに含まれない)。"""
    v = os.environ.get(env)
    if not v:
        raise SystemExit(f"環境変数 {env} に素材音声(wav)のパスを指定してください(README参照)")
    return Path(v)

SR = 22050
EPS = 1e-9


def load(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    return y


def mfcc_vec(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)[1:]
    return np.concatenate([m.mean(1), m.std(1)])


def cos_dist(a, b) -> float:
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def f0_semitones(y: np.ndarray) -> np.ndarray:
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=600, sr=SR, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0)]
    return 12.0 * np.log2(v / 55.0) if v.size else np.array([])


def style_metrics(y: np.ndarray) -> dict:
    st = f0_semitones(y)
    reg = float(np.median(st)) if st.size else 0.0
    stn = st - reg  # レジスタ正規化
    intervals = librosa.effects.split(y, top_db=30)
    speech = sum((e - s) for s, e in intervals) / SR
    total = len(y) / SR
    onsets = librosa.onset.onset_detect(y=y, sr=SR, units="time")
    rms = librosa.feature.rms(y=y)[0]
    return {
        "reg_st": reg,  # style軸には使わない(timbre側)
        "contour_std": float(np.std(stn)) if stn.size else 0.0,
        "contour_range": float(np.percentile(stn, 90) - np.percentile(stn, 10)) if stn.size else 0.0,
        "liveliness": float(np.mean(np.abs(np.diff(stn)))) if stn.size > 1 else 0.0,
        "dur_total": total,
        "onset_rate": len(onsets) / max(speech, 0.1),
        "pause_ratio": 1.0 - speech / max(total, EPS),
        "energy_cv": float(np.std(rms) / (np.mean(rms) + EPS)),
    }


STYLE_KEYS = ["contour_std", "contour_range", "liveliness", "dur_total",
              "onset_rate", "pause_ratio", "energy_cv"]


def axis_position(x: float, a: float, b: float) -> tuple[float, float]:
    """A→B軸上の位置(クリップ付き)と、その指標の判別力(相対差)を返す。"""
    denom = b - a
    rel = abs(denom) / (abs(a) + abs(b) + EPS)
    if abs(denom) < EPS:
        return 0.5, 0.0
    p = (x - a) / denom
    return float(np.clip(p, -0.5, 1.5)), rel


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    n_texts = len(manifest["texts"])

    # 素材(声質の基準)
    refA = mfcc_vec(load(_voice("PALLETTE_VOICE_A")))
    refB = mfcc_vec(load(_voice("PALLETTE_VOICE_B")))

    # 全wavの生指標
    raw: dict[str, list[dict]] = {}
    for name, run in manifest["runs"].items():
        rows = []
        for w in run["wavs"]:
            y = load(Path(w))
            v = mfcc_vec(y)
            dA, dB = cos_dist(v, refA), cos_dist(v, refB)
            m = style_metrics(y)
            m["mfcc_sim"] = dA / (dA + dB + EPS)
            rows.append(m)
        raw[name] = rows
        print(f"[raw] {name}: " + ", ".join(
            f"{k}={rows[0][k]:.2f}" for k in ("mfcc_sim", "reg_st", "contour_std", "dur_total")))

    # ベースライン(テキストごと)
    results = {}
    for name, rows in raw.items():
        tps, sps = [], []
        for i in range(min(n_texts, len(rows))):
            A, B, X = raw["base_A"][i], raw["base_B"][i], rows[i]
            # timbre: mfcc位置 + レジスタ位置
            p_m, _ = axis_position(X["mfcc_sim"], A["mfcc_sim"], B["mfcc_sim"])
            p_r, _ = axis_position(X["reg_st"], A["reg_st"], B["reg_st"])
            tps.append(0.5 * p_m + 0.5 * p_r)
            # style: 判別力で重み付け
            num = den = 0.0
            for k in STYLE_KEYS:
                p, w = axis_position(X[k], A[k], B[k])
                num += w * p
                den += w
            sps.append(num / max(den, EPS))
        results[name] = {
            "timbre_index": round(float(np.mean(tps)), 3),
            "style_index": round(float(np.mean(sps)), 3),
            "separation": round(float(np.mean(tps)) - float(np.mean(sps)), 3),
        }

    (OUT / "metrics.json").write_text(json.dumps({"results": results, "raw": raw},
                                                 ensure_ascii=False, indent=2, default=float),
                                      encoding="utf-8")
    print()
    print(f"{'config':<16} {'timbre→1':>9} {'style→0':>9} {'separation':>11}")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["separation"]):
        print(f"{name:<16} {r['timbre_index']:>9} {r['style_index']:>9} {r['separation']:>11}")


if __name__ == "__main__":
    main()
