# -*- coding: utf-8 -*-
"""言葉の説明から声素材を作る(Irodori-TTS v5 の voice_caption)。

音源を配布しなくても使い始められるように、標準の声は説明文とシードだけを持ち、
各自の環境で生成して voices/ に保存する。保存した音声を参照素材にすることで、
以後は同じ声としてブレンドできる。
"""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

# 参照素材にする読み上げ文。1回の生成で作る(分けて生成すると別人になりうる)
SAMPLE_TEXT = (
    "こんにちは。今日はよく晴れた、気持ちのいい一日ですね。"
    "散歩をしながら、道ばたの花をゆっくり眺めていました。"
    "また近いうちに、お話しできたら嬉しいです。"
)

# (id, 性別, タイプ, 声の説明, シード)
DEFAULT_VOICES = [
    ("標準1_少女", "女性", "少女", "明るく澄んだ響きを持つ、高めの少女の声。なめらかでクリアな質感。", 1101),
    ("標準2_若い女性", "女性", "若い女性", "柔らかく軽やかな若い女性の声。中高音で、少しだけ息の混じる質感。", 1202),
    ("標準3_大人の女性", "女性", "大人の女性", "落ち着いた低めの大人の女性の声。温かみのある響きで、なめらかな質感。", 1303),
    ("標準4_ハスキー女性", "女性", "大人の女性", "中低音の大人の女性の声。ややハスキーで、かすれの混じる質感。", 1),
    ("標準5_少年", "男性", "少年", "元気な少年の声。高めの音域で、まっすぐで明るい響き。", 2101),
    ("標準6_青年", "男性", "青年", "爽やかな若い男性の声。中音域で、澄んでいて聞き取りやすい質感。", 1),
    ("標準7_大人の男性", "男性", "大人の男性", "低めの音域を持つ成人男性の声。胸に響く温かい声質。", 2303),
    ("標準8_渋い男性", "男性", "大人の男性", "とても低い年配の男性の声。重厚で、かすかな掠れが混じる質感。", 2),
]


def safe_name(name: str) -> str:
    return re.sub(r"[^\w\-ぁ-んァ-ヶ一-龠ー]", "_", name.strip()).strip("_")[:40]


def default_voice_list(voices_root: Path) -> list[dict]:
    return [
        {"id": vid, "gender": g, "voice_type": t, "caption": c, "created": (voices_root / vid).is_dir()}
        for vid, g, t, c, _seed in DEFAULT_VOICES
    ]


def design_voice(
    engine,
    voices_root: Path,
    *,
    name: str,
    caption: str = "",
    seed: int | None = None,
    gender: str = "",
    voice_type: str = "",
    default_id: str = "",
) -> dict:
    """voices_root/<名前>/声質/01.wav と annotation.json を作る。

    default_id を指定すると標準の声を作る(作成済みなら何もしない)。
    """
    from engine import EngineError

    if default_id:
        spec = next((v for v in DEFAULT_VOICES if v[0] == default_id), None)
        if spec is None:
            raise EngineError(f"標準の声が見つかりません: {default_id}")
        name, gender, voice_type, caption, seed = spec
        if (voices_root / name).is_dir():
            return {"name": name, "skipped": True}
    caption = caption.strip()
    if not caption:
        raise EngineError("声の説明を入力してください")
    name = safe_name(name) or "作った声"
    if (voices_root / name).exists():
        name = f"{name}_{secrets.token_hex(2)}"
    if seed is None:
        seed = secrets.randbelow(10**9)

    folder = voices_root / name
    wav_path = folder / "声質" / "01.wav"
    engine.design(caption, SAMPLE_TEXT, int(seed), wav_path)
    (folder / "annotation.json").write_text(
        json.dumps(
            {
                "name": name,
                "gender": gender,
                "voice_type": voice_type,
                "source": {"model": engine.checkpoint_source, "design": caption, "seed": int(seed)},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"name": name, "voice_name": f"{name}_声質", "seed": int(seed), "skipped": False}
