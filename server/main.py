# -*- coding: utf-8 -*-
"""IrodoriPallette サーバー。

起動:
  C:\\AI\\Voice\\Irodori-TTS\\.venv\\Scripts\\python.exe -m uvicorn main:app ^
      --app-dir server --host 127.0.0.1 --port 7862
(通常は Start-IrodoriPallette.bat を使う)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine import APP_ROOT, EngineError, MorphEngine, Recipe
from library import VoiceLibrary
from voice_design import default_voice_list, design_voice
from voice_upload import MAX_FILE_BYTES, add_voice

CONFIG_PATH = APP_ROOT / "config.json"
DEFAULT_CONFIG = {
    "irodoriRepo": "C:\\AI\\Voice\\Irodori-TTS",
    "checkpoint": "Aratako/Irodori-TTS-v5-Small",
    "modelDevice": "cuda",
    "modelPrecision": "bf16",
    "codecDevice": "cuda",
    "codecPrecision": "fp32",
    "allowOnline": False,
    "port": 7862,
    "voiceDirs": ["voices"],
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.is_file():
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    return cfg


config = load_config()
engine = MorphEngine(config)
# 言葉で作った声の保存先。voiceDirsに無くてもライブラリに表示する
DESIGN_ROOT = APP_ROOT / "voices"
voice_dirs = [Path(d) if Path(d).is_absolute() else APP_ROOT / d for d in config["voiceDirs"]]
if DESIGN_ROOT.resolve() not in [d.resolve() for d in voice_dirs]:
    voice_dirs.insert(0, DESIGN_ROOT)
library = VoiceLibrary(voice_dirs)

app = FastAPI(title="IrodoriPallette")

_voices_cache: dict = {"list": [], "at": 0.0}


def scan_voices(force: bool = False) -> list:
    now = time.time()
    if force or now - _voices_cache["at"] > 2.0:
        _voices_cache["list"] = library.scan()
        _voices_cache["at"] = now
    return _voices_cache["list"]


def voices_by_id() -> dict:
    return {v.voice_id: v for v in scan_voices()}


@app.on_event("startup")
def _startup() -> None:
    engine.start_loading()


@app.get("/api/status")
def api_status() -> dict:
    return {
        "state": engine.state,
        "detail": engine.state_detail,
        "checkpoint": config.get("checkpoint"),
        "voiceDirs": [str(d) for d in library.voice_dirs],
    }


@app.get("/api/voices")
def api_voices(force: int = 0) -> dict:
    voices = scan_voices(force=bool(force))
    return {
        "voices": [
            {
                "id": v.voice_id,
                "name": v.name,
                "group": v.group,
                "seconds": v.seconds,
                "files": len(v.files),
                "error": v.error,
                "gender": v.gender,
                "voice_type": v.voice_type,
            }
            for v in voices
        ]
    }


@app.get("/api/voices/{vid}/audio")
def api_voice_audio(vid: str):
    v = voices_by_id().get(vid)
    if v is None or not v.files:
        raise HTTPException(404, "voice not found")
    return FileResponse(str(v.files[0]))


class DesignBody(BaseModel):
    name: str = ""
    caption: str = ""
    seed: int | None = None
    gender: str = ""
    voice_type: str = ""
    default_id: str = ""


@app.get("/api/default_voices")
def api_default_voices() -> dict:
    return {"voices": default_voice_list(DESIGN_ROOT)}


@app.post("/api/design_voice")
def api_design_voice(body: DesignBody):
    try:
        DESIGN_ROOT.mkdir(exist_ok=True)
        result = design_voice(engine, DESIGN_ROOT, **body.model_dump())
        scan_voices(force=True)
        return result
    except (EngineError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/upload_voice")
def api_upload_voice(
    files: list[UploadFile] = File(...),
    name: str = Form(""),
    purpose: str = Form("声質"),
    gender: str = Form(""),
    voice_type: str = Form(""),
    x_pallette: str = Header(""),
):
    # multipartは他サイトのページからも送れてしまうため、独自ヘッダーを必須にする
    if x_pallette != "1":
        raise HTTPException(403, "このアプリの画面から追加してください")
    try:
        engine.require_ready()
        data = [(f.filename or "", f.file.read(MAX_FILE_BYTES + 1)) for f in files]
        DESIGN_ROOT.mkdir(exist_ok=True)
        result = add_voice(
            DESIGN_ROOT, data, name=name, purpose=purpose, gender=gender, voice_type=voice_type
        )
        scan_voices(force=True)
        return result
    except (EngineError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


class SynthBody(BaseModel):
    recipe: dict
    seq: int = 0
    final: bool = False


@app.post("/api/synthesize")
def api_synthesize(body: SynthBody):
    recipe = Recipe.from_dict(body.recipe)
    engine.latest_seq = max(engine.latest_seq, body.seq)
    try:
        result = engine.synthesize(
            recipe, voices_by_id(), seq=body.seq, final=body.final
        )
        return result
    except EngineError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


class RenderBody(BaseModel):
    recipe: dict
    name: str = ""


@app.post("/api/render")
def api_render(body: RenderBody):
    recipe = Recipe.from_dict(body.recipe)
    recipe.num_steps = max(recipe.num_steps, 40)
    recipe.t_schedule = "linear"
    try:
        result = engine.synthesize(recipe, voices_by_id(), final=True)
        if "error" in result:
            return JSONResponse(result, status_code=500)
        import re
        import shutil

        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"[^\w\-ぁ-んァ-ヶ一-龠ー]", "_", body.name).strip("_")
        out_name = f"{stamp}{('_' + safe) if safe else ''}.wav"
        out_dir = APP_ROOT / "outputs"
        out_dir.mkdir(exist_ok=True)
        src = APP_ROOT / "cache" / "audio" / Path(result["url"]).name
        dst = out_dir / out_name
        shutil.copyfile(src, dst)
        result.update({"file": str(dst), "url": f"/outputs/{out_name}"})
        return result
    except (EngineError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


class LinesBody(BaseModel):
    sets: list = []


@app.get("/api/lines")
def api_lines_get() -> dict:
    p = APP_ROOT / "lines.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"sets": []}


@app.post("/api/lines")
def api_lines_save(body: LinesBody) -> dict:
    p = APP_ROOT / "lines.json"
    p.write_text(
        json.dumps({"sets": body.sets}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "sets": len(body.sets)}


class SaveRefBody(BaseModel):
    recipe: dict
    name: str = ""


@app.post("/api/save_reference")
def api_save_reference(body: SaveRefBody):
    import re
    import shutil

    recipe = Recipe.from_dict(body.recipe)
    recipe.num_steps = max(recipe.num_steps, 40)
    recipe.t_schedule = "linear"
    try:
        result = engine.synthesize(recipe, voices_by_id(), final=True)
        if "error" in result:
            return JSONResponse(result, status_code=500)
        safe = re.sub(r"[^\w\-ぁ-んァ-ヶ一-龠ー]", "_", body.name.strip()).strip("_") or "voice"
        root = Path(config.get("referenceDir") or (APP_ROOT / "voices" / "作成ボイス"))
        folder = root / safe
        if folder.exists():
            safe = f"{safe}_{time.strftime('%H%M%S')}"
            folder = root / safe
        folder.mkdir(parents=True, exist_ok=True)
        src = APP_ROOT / "cache" / "audio" / Path(result["url"]).name
        dst = folder / f"{safe}.wav"
        shutil.copyfile(src, dst)
        names = {v.voice_id: v.name for v in scan_voices()}
        used_ids = set()
        for key in ("blend_weights", "timbre_weights", "style_weights"):
            used_ids.update((body.recipe.get(key) or {}).keys())
        (folder / "reference.json").write_text(
            json.dumps(
                {
                    "name": safe,
                    "savedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "recipe": body.recipe,
                    "voiceNames": {vid: names.get(vid, vid) for vid in sorted(used_ids)},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"file": str(dst), "voice_name": f"{root.name}_{safe}"}
    except (EngineError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


class PresetBody(BaseModel):
    name: str
    recipe: dict


@app.post("/api/presets")
def api_preset_save(body: PresetBody):
    if not body.name.strip():
        raise HTTPException(400, "プリセット名を入力してください")
    recipe = Recipe.from_dict(body.recipe)
    try:
        return engine.export_preset(body.name.strip(), recipe, voices_by_id())
    except EngineError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/api/presets")
def api_preset_list() -> dict:
    preset_dir = APP_ROOT / "presets"
    items = []
    if preset_dir.is_dir():
        for p in sorted(preset_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "name": data.get("name", p.stem),
                        "file": p.stem,
                        "savedAt": data.get("savedAt", ""),
                        "artifact": data.get("artifact", ""),
                        "voiceNames": data.get("voiceNames", {}),
                        "model": data.get("model", ""),
                    }
                )
            except Exception:  # noqa: BLE001
                continue
    return {"presets": items}


@app.get("/api/presets/{file}")
def api_preset_get(file: str):
    p = APP_ROOT / "presets" / f"{file}.json"
    if not p.is_file():
        raise HTTPException(404, "preset not found")
    return json.loads(p.read_text(encoding="utf-8"))


app.mount(
    "/cache/audio",
    StaticFiles(directory=str(APP_ROOT / "cache" / "audio")),
    name="cache-audio",
)
(APP_ROOT / "outputs").mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(APP_ROOT / "outputs")), name="outputs")
app.mount(
    "/",
    StaticFiles(directory=str(Path(__file__).parent / "static"), html=True),
    name="static",
)
