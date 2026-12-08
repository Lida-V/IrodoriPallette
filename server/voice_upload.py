# -*- coding: utf-8 -*-
"""画面から受け取った音声を声素材として登録する。

保存先は voices/<声の名前>/<用途>/NN.拡張子。同じ名前に追加すると、
同じ人の別クリップ(または別の話し方)として増える。
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from engine import EngineError
from library import AUDIO_EXTS
from voice_design import safe_name

PURPOSES = ("声質", "ささやき", "元気", "落ち着いた", "怒り", "悲しい", "ナレーション")
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_FILES = 30


def _next_index(folder: Path) -> int:
    used = [int(p.stem) for p in folder.glob("*") if p.stem.isdigit()]
    return max(used, default=0) + 1


def add_voice(
    voices_root: Path,
    files: list[tuple[str, bytes]],
    *,
    name: str,
    purpose: str = "声質",
    gender: str = "",
    voice_type: str = "",
) -> dict:
    """files は (元のファイル名, 中身)。全部読めた場合だけ登録する。"""
    from irodori_tts.audio_io import load_audio

    name = safe_name(name)
    if not name:
        raise EngineError("声の名前を入力してください")
    if purpose not in PURPOSES:
        raise EngineError(f"用途が不正です: {purpose}")
    if not files:
        raise EngineError("音声ファイルを選んでください")
    if len(files) > MAX_FILES:
        raise EngineError(f"一度に追加できるのは{MAX_FILES}ファイルまでです")

    seconds = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        staged: list[Path] = []
        for i, (filename, data) in enumerate(files):
            ext = Path(filename).suffix.lower()
            if ext not in AUDIO_EXTS:
                raise EngineError(f"対応していない形式です: {filename}")
            if len(data) > MAX_FILE_BYTES:
                raise EngineError(f"ファイルが大きすぎます(100MBまで): {filename}")
            path = Path(tmp) / f"{i}{ext}"
            path.write_bytes(data)
            # 生成時と同じ読み込み方で開けるかを先に確かめる
            try:
                wav, sr = load_audio(str(path))
                length = wav.shape[-1] / float(sr)
            except Exception as exc:  # noqa: BLE001
                raise EngineError(f"音声として読み込めません: {filename}") from exc
            if length < 1.0:
                raise EngineError(f"短すぎます(1秒以上必要): {filename}")
            seconds += length
            staged.append(path)

        folder = voices_root / name / purpose
        folder.mkdir(parents=True, exist_ok=True)
        index = _next_index(folder)
        for offset, path in enumerate(staged):
            shutil.move(str(path), str(folder / f"{index + offset:02d}{path.suffix}"))

    ann_path = voices_root / name / "annotation.json"
    ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.is_file() else {"name": name}
    if gender:
        ann["gender"] = gender
    if voice_type:
        ann["voice_type"] = voice_type
    ann_path.write_text(json.dumps(ann, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"voice_name": f"{name}_{purpose}", "added": len(files), "seconds": round(seconds, 1)}
