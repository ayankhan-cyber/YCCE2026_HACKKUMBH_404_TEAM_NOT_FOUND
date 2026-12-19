from unittest import mock

import requests

from src.assistant import gemini_assistant as ga

RESULT = {"script": "english", "text": "hello", "n_lines": 1,
          "cells": [{"char": "h", "confidence": 0.9, "level": "high", "line": 0},
                    {"char": "e", "confidence": 0.2, "level": "low", "line": 0}]}


def _no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ga, "load_env", lambda *a, **k: None)


def test_local_fallback_without_key(monkeypatch):
    _no_key(monkeypatch)
    out = ga.Assistant().ask("explain", RESULT)
    assert out["source"] == "local" and "low confidence" in out["answer"]


def test_summary_has_no_image_and_lists_low_cells():
    s = ga.summarize(RESULT)
    assert "hello" in s and "confidence 0.20" in s


def test_gemini_success_and_key_in_header_only(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    resp = mock.Mock(status_code=200, json=lambda: {"candidates": [{"content": {"parts": [{"text": "ok answer"}]}}]})
    with mock.patch.object(requests, "post", return_value=resp) as p:
        out = ga.Assistant().ask("q", RESULT)
    assert out == {"answer": "ok answer", "source": "gemini"}
    assert "test-key" not in p.call_args.args[0] and p.call_args.kwargs["headers"]["x-goog-api-key"] == "test-key"
    assert p.call_args.kwargs["timeout"] > 0


def test_rate_limit_then_graceful_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ga.time, "sleep", lambda s: None)
    with mock.patch.object(requests, "post", return_value=mock.Mock(status_code=429)) as p:
        out = ga.Assistant(retries=2).ask("q", RESULT)
    assert p.call_count == 3 and out["source"] == "local" and "429" in out["note"] and "test-key" not in str(out)


def test_network_error_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ga.time, "sleep", lambda s: None)
    with mock.patch.object(requests, "post", side_effect=requests.ConnectTimeout()):
        out = ga.Assistant(retries=1).ask("q", RESULT)
    assert out["source"] == "local"


def test_streamlit_app_loads_without_error(monkeypatch):
    from streamlit.testing.v1 import AppTest
    _no_key(monkeypatch)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    assert not at.exception
    assert any("BRAILLE VISION AI" in t.value for t in at.title)
    at.tabs[1].button[0].click().run()          # assistant tab works offline with a local answer
    assert not at.exception
