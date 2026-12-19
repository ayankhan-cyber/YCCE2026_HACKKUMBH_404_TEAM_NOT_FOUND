"""BRAILLE VISION AI -- Streamlit front end for the same trained pipeline the FastAPI app uses.

    streamlit run streamlit_app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import audio, decode
from src.assistant.gemini_assistant import Assistant
from src.pipeline import CONF_HIGH, CONF_MED, Pipeline, render_overlay

st.set_page_config(page_title="BRAILLE VISION AI", page_icon="⠿", layout="wide")


@st.cache_resource(show_spinner="Loading models…")
def get_pipeline() -> Pipeline:
    return Pipeline()


def fit(img: np.ndarray, side: int = 1400) -> np.ndarray:
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


st.title("⠿ BRAILLE VISION AI")
st.caption("Embossed Braille photo → text. Recognition runs locally with models trained from scratch.")

with st.sidebar:
    st.header("Settings")
    script = st.selectbox("Braille language", decode.SCRIPTS, index=0)
    st.markdown(f"Gemini assistant: **{'configured' if Assistant().available else 'offline (no key)'}**")
    st.caption("Photos are never sent to Gemini; only decoded text and a numeric summary, and only when you ask.")

tab_scan, tab_ai = st.tabs(["Scanner & verification", "Assistant"])

with tab_scan:
    up = st.file_uploader("Upload a smartphone photo (JPG, PNG, BMP, WEBP)", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None and st.button("Read this page", type="primary"):
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("This file is not a readable image.")
        else:
            with st.spinner("Reading…"):
                if max(img.shape[:2]) > 3200:
                    img = fit(img, 3200)
                out = get_pipeline().run(img, auto_orient=True, script=script)
            dbg = out.pop("debug")
            for c in out["cells"]:
                c["level"] = "high" if c["confidence"] >= CONF_HIGH else "medium" if c["confidence"] >= CONF_MED else "low"
            st.session_state.update(
                result=dict(out, script=script, n_lines=out["text"].count("\n") + 1 if out["text"] else 0),
                original=rgb(fit(img)), overlay=rgb(fit(render_overlay(img, out, show_chars=False))),
                flat=rgb(dbg["prep"].flat), shadow=rgb(cv2.applyColorMap(dbg["det"].feats_vis, cv2.COLORMAP_JET)),
                text=out["text"])

    r = st.session_state.get("result")
    if r:
        n = len(r["cells"])
        low = [c for c in r["cells"] if c["level"] == "low"]
        m = st.columns(4)
        m[0].metric("Cells", n)
        m[1].metric("Lines", r["n_lines"])
        m[2].metric("Low confidence", len(low))
        m[3].metric("Time", f"{sum(r['timings'].values()):.1f} s")

        a, b = st.columns(2)
        a.image(st.session_state["original"], caption="Original photo", use_container_width=True)
        b.image(st.session_state["overlay"], caption="Detected cells (green high, amber medium, red low)", use_container_width=True)
        with st.expander("Processing stages"):
            c1, c2 = st.columns(2)
            c1.image(st.session_state["flat"], caption="Illumination-corrected page", use_container_width=True)
            c2.image(st.session_state["shadow"], caption="Micro-shadow map", use_container_width=True)

        st.subheader("Decoded text — teacher verification")
        st.session_state["text"] = st.text_area("Edit to correct any mistakes", st.session_state["text"], height=200)
        if low:
            st.markdown("**Characters to check**")
            st.dataframe(pd.DataFrame([dict(line=c.get("line"), char=c.get("char"), braille=c.get("unicode"),
                                            confidence=round(c["confidence"], 2)) for c in low[:200]]), hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download .txt", st.session_state["text"], "braille_text.txt")
        if d2.button("🔊 Read aloud"):
            try:
                with tempfile.TemporaryDirectory() as d:
                    st.audio(audio.save_wav(st.session_state["text"], Path(d) / "out.wav").read_bytes(), format="audio/wav")
            except Exception as e:      # offline TTS engine can be missing
                st.warning(f"Text-to-speech is not available here ({type(e).__name__}).")
    else:
        st.info("Upload a photo and press **Read this page**.")

with tab_ai:
    st.write("Ask about the result or about Braille in general.")
    lang = st.selectbox("Answer language", ["English", "Hindi", "Marathi", "Tamil", "Bengali", "Spanish", "French"])
    q = st.text_input("Question", "Explain the low-confidence characters in this result.")
    if st.button("Ask"):
        with st.spinner("Thinking…"):
            ans = Assistant().ask(q, st.session_state.get("result"), lang)
        st.write(ans["answer"])
        st.caption("Answered by Gemini." if ans["source"] == "gemini" else f"Local answer. {ans.get('note', '')}")
