# -*- coding: utf-8 -*-
"""声素材フォルダのスキャン。

- 素材フォルダ直下の音声ファイル1つ = 1ボイス
- サブフォルダ = 複数クリップをまとめた1ボイス(同一話者の短クリップ束ね推奨構成)
- 2026-11-18 改修: 再帰スキャン対応。素材フォルダ配下の任意の深さのフォルダが
  直下に音声ファイルを持てば1ボイスとして扱う。表示名は素材フォルダからの
  相対パスを "_" でつないだもの(例: 001_キャラ名_声質)、グループは相対パスの
  先頭要素(キャラフォルダ名)。直下のボイスは従来どおりグループ=素材フォルダ名。
- フォルダに追加/更新/削除があれば次回スキャンで自動反映
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff", ".aif"}


@dataclass
class VoiceInfo:
    voice_id: str
    name: str
    files: list[Path]
    group: str  # 素材フォルダの表示名
    seconds: float = 0.0
    stat_key: str = ""  # (mtime,size)集約。変更検知とキャッシュキーに使う
    error: str = ""
    gender: str = ""  # annotation.json 由来(女性/男性)。無ければ空
    voice_type: str = ""  # annotation.json 由来(少女/青年/大人の女性など)。無ければ空


def _audio_files(folder: Path) -> list[Path]:
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS],
        key=lambda p: p.name,
    )


def _probe_seconds(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return 0.0


def _stat_key(files: list[Path]) -> str:
    h = hashlib.sha1()
    for f in files:
        st = f.stat()
        h.update(f"{f.as_posix()}|{st.st_mtime_ns}|{st.st_size};".encode("utf-8"))
    return h.hexdigest()


def _voice_id(base: Path, target: Path) -> str:
    return hashlib.sha1(str(target.resolve()).lower().encode("utf-8")).hexdigest()[:16]


class VoiceLibrary:
    def __init__(self, voice_dirs: list[Path]):
        self.voice_dirs = [Path(d) for d in voice_dirs]
        self._seconds_cache: dict[str, float] = {}  # stat_keyごとの合計秒数

    def scan(self) -> list[VoiceInfo]:
        voices: list[VoiceInfo] = []
        for base in self.voice_dirs:
            if not base.is_dir():
                continue
            base_group = base.name
            ann_cache: dict[str, dict] = {}

            def load_annotation(char_dir: Path) -> dict:
                key = str(char_dir)
                if key not in ann_cache:
                    ann: dict = {}
                    try:
                        p = char_dir / "annotation.json"
                        if p.is_file():
                            ann = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        ann = {}
                    ann_cache[key] = ann
                return ann_cache[key]

            # (対象パス, ファイル一覧, 表示名, グループ, 性別, 声の種類) を集める
            targets: list[tuple[Path, list[Path], str, str, str, str]] = []
            # 素材フォルダ直下の音声ファイルは従来どおり1ファイル=1ボイス
            for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file() and entry.suffix.lower() in AUDIO_EXTS:
                    targets.append((entry, [entry], entry.stem, base_group, "", ""))
            # サブフォルダは再帰的に走査し、直下に音声を持つフォルダを1ボイスとする
            subdirs = sorted(
                (p for p in base.rglob("*") if p.is_dir()),
                key=lambda p: str(p.relative_to(base)).lower(),
            )
            for folder in subdirs:
                files = _audio_files(folder)
                if not files:
                    continue
                rel_parts = folder.relative_to(base).parts
                name = "_".join(rel_parts)
                group = rel_parts[0] if len(rel_parts) >= 2 else base_group
                gender = ""
                voice_type = ""
                if len(rel_parts) >= 2:
                    ann = load_annotation(base / rel_parts[0])
                    gender = str(ann.get("gender", "") or "")
                    voice_type = str(ann.get("voice_type", "") or "")
                targets.append((folder, files, name, group, gender, voice_type))
            for entry, files, name, group, gender, voice_type in targets:
                try:
                    sk = _stat_key(files)
                    seconds = self._seconds_cache.get(sk)
                    if seconds is None:
                        seconds = sum(_probe_seconds(f) for f in files)
                        self._seconds_cache[sk] = seconds
                    voices.append(
                        VoiceInfo(
                            voice_id=_voice_id(base, entry),
                            name=name,
                            files=files,
                            group=group,
                            seconds=round(seconds, 2),
                            stat_key=sk,
                            gender=gender,
                            voice_type=voice_type,
                        )
                    )
                except OSError as exc:
                    voices.append(
                        VoiceInfo(
                            voice_id=_voice_id(base, entry),
                            name=name,
                            files=[],
                            group=group,
                            error=str(exc),
                        )
                    )
        return voices
