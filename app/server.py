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
from src.assistant.gemini_assistant import Assistant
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
    f = ROOT / "logs" / "eval" / "dev_current.json"
    if not f.exists():
        return {"available": False}
    d = json.loads(f.read_text())
    return {"available": True, "dot_F1": d.get("dot_F1"), "cell_exact_F1": d.get("cell_exact_F1"), "CER": d.get("CER"),
            "verso_FPR": d.get("verso_FPR"), "split": d.get("split")}


def _final_run() -> str:
    f = ROOT / "checkpoints" / "FINAL"
    return f.read_text().strip() if f.exists() else "main"


def _jload(rel: str):
    f = ROOT / rel
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@app.get("/api/performance")
def performance() -> dict:
    """Everything the Model Performance view shows -- read from committed logs/evaluation files only (nothing hardcoded)."""
    import csv
    run = _final_run()
    hist = []
    mf = ROOT / "logs" / run / "metrics.csv"
    if mf.exists():
        with mf.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                hist.append({k: float(v) for k, v in r.items() if v not in ("", None)})
    cur = _jload("logs/eval/dev_current.json")
    cands = []
    for name, label, short in (("dev_baseline_v2", "Earlier grid (frozen row/line logic)", "Earlier"),
                               ("dev_lattice_grid", "Previous model + lattice grid", "Previous"),
                               ("dev_dsbi_focus_viterbi", "DSBI-focused detector", "DSBI-focus"),
                               ("dev_current", "Current final model", "Current")):
        j = _jload(f"logs/eval/{name}.json")
        if j:
            cands.append(dict(name=label, short=short, ckpt=j.get("ckpt"), thr=j.get("thr"),
                              **{k: j.get(k) for k in ("dot_F1", "cell_exact_F1", "CER", "WER", "exact_page_accuracy", "verso_FPR")}))
    ds = {}
    ann = _jload("data/processed/annotations.json") or []
    byid = {r["id"]: r for r in ann}
    for sp in ("train", "dev", "blind"):
        j = _jload(f"data/splits/{sp}.json") or {}
        ids = j.get("ids") or j.get("pages") or []
        c = {"angelina": 0, "dsbi": 0}
        for i in ids:
            r = byid.get(i if isinstance(i, str) else i.get("id"))
            if r:
                c[r["source"]] = c.get(r["source"], 0) + 1
        ds[sp] = dict(pages=j.get("n", len(ids)), **c)
    thr = _jload(f"checkpoints/{run}/threshold.json") or {}
    ck = ROOT / "checkpoints" / run / "best.pt"
    return dict(run=run, checkpoint=dict(path=f"checkpoints/{run}/best.pt", size_mb=round(ck.stat().st_size / 1e6, 2) if ck.exists() else None,
                                         threshold=thr.get("thr")),
                history=hist, dev=cur, candidates=cands, dataset=ds, decoder=decode.backend())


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


class Ask(BaseModel):
    question: str
    result: dict | None = None
    language: str = "English"


@app.post("/assistant")
def assistant(body: Ask) -> dict:
    """Optional explanations (Gemini if a key is configured, otherwise a local rule-based answer)."""
    return Assistant().ask(body.question, body.result, body.language)
