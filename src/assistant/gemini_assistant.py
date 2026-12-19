"""Optional Gemini assistant: explains results and answers Braille questions.

It never performs the recognition (that is the trained CV pipeline) and never receives the photo -- only the
decoded text and a short numeric summary.  The key is read from the environment (GEMINI_API_KEY) or a local,
git-ignored `.env` file; it is never logged or returned.  Without a key / network the assistant falls back to
a local rule-based explanation so the app keeps working offline.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SYSTEM = ("You help a teacher check text that a computer-vision system read from an embossed Braille photo. "
          "The recognised text and confidences come from that system; do not invent cells that were not given. "
          "Be brief, concrete and say when you are unsure.")


def load_env(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    p = path or ROOT / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def summarize(result: dict) -> str:
    """Compact, image-free description of a recognition result for the prompt."""
    cells = result.get("cells", [])
    low = [c for c in cells if c.get("level") == "low" or c.get("confidence", 1) < 0.45]
    lines = [f"Script: {result.get('script', 'english')}", f"Cells: {len(cells)}, lines: {result.get('n_lines', '?')}",
             f"Low-confidence cells: {len(low)}", "Decoded text:", (result.get("text") or "")[:3000]]
    for c in low[:15]:
        lines.append(f"- line {c.get('line', '?')}: '{c.get('char', '?')}' (confidence {c.get('confidence', 0):.2f})")
    return "\n".join(lines)


def local_explain(result: dict) -> str:
    """Offline fallback: plain explanation from the numbers, no model involved."""
    cells = result.get("cells", [])
    if not cells:
        return "No Braille cells were found. Keep all page edges in view, tilt the light about 15 degrees and retake the photo."
    low = [c for c in cells if c.get("level") == "low"]
    med = [c for c in cells if c.get("level") == "medium"]
    msg = [f"{len(cells)} cells were read; {len(low)} are low confidence and {len(med)} medium."]
    if low:
        msg.append("Check the red cells first: faint shadows, glare or a curved page are the usual causes.")
    if result.get("n_verso_rejected"):
        msg.append(f"{result['n_verso_rejected']} back-side dents were ignored.")
    if (result.get("grid_quality") or 1) < 0.5:
        msg.append("The grid fit was weak, so lines may be merged or shifted; try a flatter, better-lit photo.")
    return " ".join(msg)


class Assistant:
    def __init__(self, timeout: float = 20.0, retries: int = 2):
        load_env()
        self.timeout, self.retries = timeout, retries

    @property
    def available(self) -> bool:
        return bool(os.environ.get("GEMINI_API_KEY"))

    def ask(self, question: str, result: dict | None = None, language: str = "English") -> dict:
        """Return {"answer", "source"} where source is "gemini" or "local"."""
        fallback = local_explain(result) if result else "The assistant is offline; add a Gemini key to enable answers."
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            return {"answer": fallback, "source": "local", "note": "GEMINI_API_KEY is not set"}
        prompt = f"{SYSTEM}\nAnswer in {language}.\n\n" + (f"Recognition result:\n{summarize(result)}\n\n" if result else "") + f"Question: {question}"
        body = {"contents": [{"parts": [{"text": prompt}]}]}
        url = ENDPOINT.format(model=os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest"))
        err = "unknown error"
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=self.timeout)
                if r.status_code == 200:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    return {"answer": "".join(p.get("text", "") for p in parts).strip(), "source": "gemini"}
                err = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                time.sleep(min(8.0, 1.5 * 2 ** attempt))      # rate limit / transient: back off then retry
            except (requests.RequestException, KeyError, IndexError, ValueError) as e:
                err = type(e).__name__
                time.sleep(1.0)
        return {"answer": fallback, "source": "local", "note": f"Gemini unavailable ({err})"}
