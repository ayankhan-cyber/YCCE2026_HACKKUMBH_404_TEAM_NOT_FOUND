"""Phase 8 -- local FastAPI server for teacher verification. Everything runs offline.

    python -m uvicorn app.server:app --port 8000      (or: python run_app.py)
"""
from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import audio, decode
from src.pipeline import CONF_HIGH, CONF_MED, Pipeline, render_overlay
from src.utils import ROOT

app = FastAPI(title="ED-03 Braille reader")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_pipe: Pipeline | None = None


def pipe() -> Pipeline:
    global _pipe
    if _pipe is None:
        _pipe = Pipeline()
    return _pipe


def _b64(img: np.ndarray, ext: str = ".jpg", q: int = 80) -> str:
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, q] if ext == ".jpg" else [])
    return "data:image/%s;base64,%s" % ("jpeg" if ext == ".jpg" else "png", base64.b64encode(buf.tobytes()).decode())


def _fit(img: np.ndarray, side: int = 1400) -> np.ndarray:
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/metrics")
def metrics() -> dict:
    """Dev-set numbers shown in the UI badge (read from the committed evaluation output; blind is not shown)."""
    f = ROOT / "logs" / "eval_dev.json"
    if not f.exists():
        return {"available": False}
    d = json.loads(f.read_text())
    return {"available": True, "dot_F1": d.get("dot_F1"), "cell_exact_F1": d.get("cell_exact_F1"), "CER": d.get("CER"),
            "verso_FPR": d.get("verso_FPR"), "split": d.get("split")}


@app.post("/predict")
async def predict(file: UploadFile = File(...), script: str = Form("english")) -> JSONResponse:
    if script not in decode.SCRIPTS:
        raise HTTPException(400, "unknown script")
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not an image")
    if max(img.shape[:2]) > 3200:
        img = _fit(img, 3200)
    out = pipe().run(img, auto_orient=True, script=script)
    dbg = out.pop("debug")
    prep, det, res = dbg["prep"], dbg["det"], dbg["grid"]
    grid_vis = cv2.cvtColor(prep.flat, cv2.COLOR_GRAY2BGR)
    for c in out["cells"]:
        x0, y0, x1, y1 = map(int, np.array(c["bbox_flat"]))
        cv2.rectangle(grid_vis, (x0, y0), (x1, y1), (0, 140, 255), 1)
    for x, y, _ in out["dots_flat"]:
        cv2.circle(grid_vis, (int(x), int(y)), 3, (0, 0, 255), -1)
    cells = [dict(c, level="high" if c["confidence"] >= CONF_HIGH else "medium" if c["confidence"] >= CONF_MED else "low")
             for c in out["cells"]]
    lines_n = out["text"].count("\n") + 1 if out["text"] else 0
    return JSONResponse(dict(
        text=out["text"], lines=out["lines_masks"], script=script, cells=cells, flags=out["flags"], decoder=out["decoder"], timings=out["timings"],
        light_dir_deg=out["light_dir_deg"], n_dots=out["n_dots"], n_verso_rejected=out["n_verso_rejected"],
        n_lines=lines_n, orientation_deg=out["orientation_deg"], grid_quality=out["grid_quality"],
        size=[img.shape[1], img.shape[0]], thresholds=dict(high=CONF_HIGH, medium=CONF_MED),
        image=_b64(_fit(img)), scale=_fit(img).shape[1] / img.shape[1],
        overlay=_b64(_fit(render_overlay(img, out, show_chars=False))),
        debug=dict(deskewed=_b64(_fit(prep.warped)), flattened=_b64(prep.flat, ".png"),
                   shadow_map=_b64(cv2.applyColorMap(det.feats_vis, cv2.COLORMAP_JET)), grid=_b64(grid_vis, ".png"))))


class Say(BaseModel):
    text: str


class Redecode(BaseModel):
    lines: list[list[int | None]]
    script: str = "english"


@app.post("/decode")
def redecode(body: Redecode) -> dict:
    """Re-decode already detected cells in another script (no image processing)."""
    if body.script not in decode.SCRIPTS:
        raise HTTPException(400, "unknown script")
    return {"text": decode.decode_lines(body.lines, body.script)}


@app.post("/tts")
def tts(body: Say) -> Response:
    """Offline TTS -> WAV bytes (pyttsx3)."""
    if not body.text.strip():
        raise HTTPException(400, "empty text")
    try:
        with tempfile.TemporaryDirectory() as d:
            f = audio.save_wav(body.text, Path(d) / "out.wav")
            return Response(f.read_bytes(), media_type="audio/wav")
    except Exception as e:
        raise HTTPException(500, f"TTS engine unavailable: {e}")
