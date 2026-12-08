import io
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

# Optional dependencies for DOCX, YouTube transcripts, and MP4 video encoding
try:
    import docx  # python-docx
except ImportError:
    docx = None

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

try:
    import imageio.v2 as imageio
    import numpy as np
except ImportError:
    imageio = None
    np = None


# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

APP_TITLE = "Cognify Studio AI — Gemini Study Workspace"
DEFAULT_MODEL = "gemini-2.5-flash"
AVAILABLE_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
]

SUPPORTED_LANGUAGES = [
    "English",
    "Urdu / اردو",
    "Spanish / Español",
    "Arabic / العربية",
    "French / Français",
    "German / Deutsch",
    "Hindi / हिन्दी",
    "Custom...",
]

MAX_CHARS_PER_SOURCE = 120_000
MAX_TOTAL_CONTEXT_CHARS = 300_000


@dataclass
class StudySource:
    """Represents an ingested source in the study workspace."""

    source_id: str
    title: str
    source_type: str  # "PDF", "TXT", "Markdown", "CSV/Excel", "DOCX", "YouTube", "Website"
    content: str
    status: str = "Ready"
    note: str = ""
    char_count: int = field(init=False)
    word_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.content)
        self.word_count = len(self.content.split())


# ---------------------------------------------------------------------------
# Styling & Session State
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    """Applies clean, modern NotebookLM-inspired visual styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .studio-header {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .studio-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.2rem 0;
        }
        .studio-subtitle {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
        }
        .source-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .source-title {
            font-weight: 600;
            font-size: 0.9rem;
            color: #0f172a;
            word-break: break-word;
        }
        .source-meta {
            font-size: 0.76rem;
            color: #64748b;
            margin-top: 0.15rem;
        }
        .flashcard-box {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-left: 5px solid #4f46e5;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin: 0.75rem 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .flashcard-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #4f46e5;
            margin-bottom: 0.4rem;
        }
        .quiz-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initializes persistent session state keys across reruns and tabs."""
    defaults: Dict[str, Any] = {
        "sources": [],
        "processed_upload_tokens": set(),
        "chat_history": [],
        "summary_data": None,
        "flashcards_data": None,
        "flashcard_index": 0,
        "flashcard_revealed": False,
        "quiz_data": None,
        "quiz_answers": {},
        "quiz_submitted": False,
        "chart_data": None,
        "video_data": None,
        "mp4_bytes": None,
        "mp4_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_generated_studio_outputs() -> None:
    """Clears studio artifacts when sources change so outputs stay aligned."""
    st.session_state.summary_data = None
    st.session_state.flashcards_data = None
    st.session_state.flashcard_index = 0
    st.session_state.flashcard_revealed = False
    st.session_state.quiz_data = None
    st.session_state.quiz_answers = {}
    st.session_state.quiz_submitted = False
    st.session_state.chart_data = None
    st.session_state.video_data = None
    st.session_state.mp4_bytes = None
    st.session_state.mp4_error = ""


# ---------------------------------------------------------------------------
# API Key & Gemini Client Helpers
# ---------------------------------------------------------------------------

def resolve_api_key(sidebar_key: str) -> str:
    """Reads GEMINI_API_KEY safely from st.secrets, environment, or sidebar input."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()

    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists locally
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    return ""


def get_gemini_client(api_key: str) -> genai.Client:
    """Creates an initialized Google GenAI client."""
    return genai.Client(api_key=api_key)


def _extract_json_from_text(raw_text: str) -> Any:
    """Parses JSON reliably even when wrapped in markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
        arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")

        candidates = []
        if obj_start != -1 and obj_end > obj_start:
            candidates.append(cleaned[obj_start : obj_end + 1])
        if arr_start != -1 and arr_end > arr_start:
            candidates.append(cleaned[arr_start : arr_end + 1])

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        raise ValueError("Model response could not be parsed as valid JSON.")


def call_gemini(
    api_key: str,
    model_name: str,
    prompt: str,
    system_instruction: Optional[str] = None,
    expect_json: bool = False,
    temperature: float = 0.35,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Calls Gemini with graceful error handling for rate limits, auth errors,
    and model availability issues. Returns (text_or_none, error_message_or_none).
    """
    if not api_key:
        return None, (
            "No Gemini API key found. Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` "
            "or environment variables, or paste your key in the sidebar."
        )

    config_kwargs: Dict[str, Any] = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if expect_json:
        config_kwargs["response_mime_type"] = "application/json"

    config = types.GenerateContentConfig(**config_kwargs)

    models_to_try = [model_name]
    if model_name != DEFAULT_MODEL:
        models_to_try.append(DEFAULT_MODEL)

    last_error = ""
    for idx, active_model in enumerate(models_to_try):
        try:
            client = get_gemini_client(api_key)
            response = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if not text:
                return None, "Gemini returned an empty response. Try rephrasing or checking your sources."
            if idx > 0:
                st.toast(f"Fell back to `{active_model}` after `{model_name}` was unavailable.", icon="ℹ️")
            return text, None

        except genai_errors.APIError as exc:
            msg = str(exc)
            last_error = msg
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                if idx + 1 < len(models_to_try):
                    continue
                return None, (
                    "Rate limit or quota reached for your Gemini API key. Wait a moment, "
                    "switch to a lighter model like `gemini-2.5-flash-lite`, or check AI Studio quota limits."
                )
            if "401" in msg or "403" in msg or "API_KEY_INVALID" in msg:
                return None, "Invalid Gemini API key or unauthorized access. Verify your key in Google AI Studio."
            if "404" in msg or "NOT_FOUND" in msg:
                if idx + 1 < len(models_to_try):
                    continue
                return None, f"Model `{active_model}` is not available for this API key/endpoint."

        except Exception as exc:
            last_error = str(exc)
            if idx + 1 < len(models_to_try):
                continue

    return None, f"Gemini API request failed: {last_error}"


# ---------------------------------------------------------------------------
# Source Ingestion & Extraction
# ---------------------------------------------------------------------------

def _truncate_text(text: str, limit: int = MAX_CHARS_PER_SOURCE) -> Tuple[str, str]:
    """Truncates overly large text cleanly with a note."""
    if len(text) <= limit:
        return text, ""
    truncated = text[:limit]
    return truncated, f"Truncated from {len(text):,} to {limit:,} chars to fit context window."


def extract_uploaded_file(uploaded_file: Any) -> Optional[StudySource]:
    """Extracts text from PDF, TXT, MD, CSV, XLSX, or DOCX uploads."""
    filename = uploaded_file.name
    lower = filename.lower()
    raw_bytes = uploaded_file.getvalue()

    if not raw_bytes:
        st.warning(f"`{filename}` is empty and was skipped.")
        return None

    try:
        if lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages_text = []
            for i, page in enumerate(reader.pages, start=1):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages_text.append(f
