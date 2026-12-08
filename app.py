import io
import json
import os
import re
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

APP_TITLE = "Notebook Studio — Gemini Study Workspace"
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
        # Attempt to locate outermost JSON object or array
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

    # Try selected model first, then fallback to gemini-2.5-flash if a different model fails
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
                    pages_text.append(f"[Page {i}]\n{extracted.strip()}")
            full_text = "\n\n".join(pages_text).strip()
            if not full_text:
                st.warning(f"No extractable text found in `{filename}` (it may be a scanned image PDF).")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"pdf_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="PDF",
                content=text,
                note=note,
            )

        if lower.endswith(".txt"):
            full_text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not full_text:
                st.warning(f"`{filename}` contains no text.")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"txt_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="TXT",
                content=text,
                note=note,
            )

        if lower.endswith(".md"):
            full_text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not full_text:
                st.warning(f"`{filename}` contains no markdown content.")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"md_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="Markdown",
                content=text,
                note=note,
            )

        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
            if df.empty:
                st.warning(f"`{filename}` has no rows.")
                return None
            summary_block = (
                f"Columns: {', '.join(map(str, df.columns))}\n"
                f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
                f"{df.head(200).to_markdown(index=False)}"
            )
            text, note = _truncate_text(summary_block)
            return StudySource(
                source_id=f"csv_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="CSV/Excel",
                content=text,
                note=note,
            )

        if lower.endswith((".xlsx", ".xls")):
            sheets = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None)
            parts = []
            for sheet_name, df in sheets.items():
                if not df.empty:
                    parts.append(
                        f"### Sheet: {sheet_name} ({df.shape[0]} rows x {df.shape[1]} cols)\n"
                        f"{df.head(150).to_markdown(index=False)}"
                    )
            full_text = "\n\n".join(parts).strip()
            if not full_text:
                st.warning(f"`{filename}` sheets are empty.")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"xlsx_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="CSV/Excel",
                content=text,
                note=note,
            )

        if lower.endswith(".docx"):
            if docx is None:
                st.error("`python-docx` is not installed. Add `python-docx` to `requirements.txt`.")
                return None
            document = docx.Document(io.BytesIO(raw_bytes))
            paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        paragraphs.append(" | ".join(cells))
            full_text = "\n\n".join(paragraphs).strip()
            if not full_text:
                st.warning(f"No readable text found in `{filename}`.")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"docx_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="DOCX",
                content=text,
                note=note,
            )

        st.warning(f"Unsupported file type for `{filename}`.")
        return None

    except Exception as exc:
        st.error(f"Could not read `{filename}`: {exc}")
        return None


def extract_youtube_video_id(url: str) -> Optional[str]:
    """Extracts a YouTube 11-character video ID from standard, short, or live URLs."""
    url = url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url

    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()

    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [""])[0]
            return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix) :].split("/")[0]
                return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None

    return None


def fetch_youtube_source(url: str) -> Optional[StudySource]:
    """Fetches captions/transcript from a YouTube video with clear error guidance."""
    video_id = extract_youtube_video_id(url)
    if not video_id:
        st.error("Please enter a valid YouTube video URL (such as `https://www.youtube.com/watch?v=...` or `https://youtu.be/...`).")
        return None

    if YouTubeTranscriptApi is None:
        st.error("`youtube-transcript-api` is not installed. Ensure it is included in `requirements.txt`.")
        return None

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.list(video_id)

        # Prefer English or first available transcript
        selected_transcript = None
        for lang_pref in (["en"], ["en-US", "en-GB"]):
            try:
                selected_transcript = transcript_list.find_transcript(lang_pref)
                break
            except Exception:
                continue

        if selected_transcript is None:
            for item in transcript_list:
                selected_transcript = item
                break

        if selected_transcript is None:
            st.warning(
                f"No captions/transcripts are available for YouTube video `{video_id}`. "
                "Captions may be disabled by the creator; try pasting the transcript into a `.txt` file instead."
            )
            return None

        fetched = selected_transcript.fetch()
        lines = []
        for snippet in fetched:
            txt = getattr(snippet, "text", None)
            if txt is None and isinstance(snippet, dict):
                txt = snippet.get("text", "")
            if txt and txt.strip():
                lines.append(txt.strip())

        full_text = " ".join(lines).strip()
        if not full_text:
            st.warning(f"Transcript for `{video_id}` was empty.")
            return None

        text, note = _truncate_text(full_text)
        lang_label = getattr(selected_transcript, "language_code", "auto")
        status_note = f"Transcript ({lang_label}). {note}".strip()
        return StudySource(
            source_id=f"yt_{video_id}",
            title=f"YouTube ({video_id})",
            source_type="YouTube",
            content=text,
            status="Ready",
            note=status_note,
        )

    except Exception as exc:
        st.warning(
            f"Unable to retrieve transcript for YouTube video `{video_id}` ({exc}). "
            "If captions are disabled or blocked on cloud IPs, download/copy the transcript and upload it as a `.txt` or `.md` file."
        )
        return None


def fetch_website_source(url: str) -> Optional[StudySource]:
    """Fetches a webpage and extracts clean readable article text."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/plain" in content_type or "text/markdown" in content_type:
            raw_text = resp.text.strip()
            title = urlparse(url).netloc or url
        else:
            soup = BeautifulSoup(resp.text, "html.parser")
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag and title_tag.get_text(strip=True) else urlparse(url).netloc

            for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
                tag.decompose()

            container = soup.find("article") or soup.find("main") or soup.body or soup
            blocks = []
            for el in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"]):
                line = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
                if len(line) >= 20 or el.name in ("h1", "h2", "h3"):
                    blocks.append(line)

            raw_text = "\n\n".join(blocks).strip()
            if not raw_text:
                raw_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True)).strip()

        if not raw_text:
            st.warning(f"No readable article text could be extracted from `{url}`.")
            return None

        text, note = _truncate_text(raw_text)
        clean_title = title[:80] if title else url
        return StudySource(
            source_id=f"web_{abs(hash(url))}",
            title=clean_title,
            source_type="Website",
            content=text,
            status="Ready",
            note=f"{url} {note}".strip(),
        )

    except requests.exceptions.Timeout:
        st.error(f"Timed out while fetching `{url}`.")
        return None
    except requests.exceptions.RequestException as exc:
        st.error(f"Failed to fetch website `{url}`: {exc}")
        return None
    except Exception as exc:
        st.error(f"Error parsing content from `{url}`: {exc}")
        return None


def build_grounded_context(sources: List[StudySource]) -> str:
    """Combines all active study sources with clear source attribution and size guard."""
    sections = []
    total_chars = 0
    for idx, src in enumerate(sources, start=1):
        header = f"=== SOURCE {idx}: [{src.source_type}] {src.title} ==="
        body = src.content
        remaining = MAX_TOTAL_CONTEXT_CHARS - total_chars - len(header) - 20
        if remaining <= 200:
            sections.append(f"=== SOURCE {idx}: [{src.source_type}] {src.title} ===\n[Omitted due to total context cap]")
            break
        if len(body) > remaining:
            body = body[:remaining] + "\n[...truncated for context budget...]"
        block = f"{header}\n{body}"
        sections.append(block)
        total_chars += len(block)
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Studio AI Generators (Language-Aware)
# ---------------------------------------------------------------------------

def generate_summary(api_key: str, model_name: str, context: str, language: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    prompt = f"""
Analyze the provided study sources and generate a comprehensive, well-structured study summary in **{language}**.
Ground every claim in the sources and cite source titles/types where helpful.

Return ONLY valid JSON with this exact structure:
{{
  "title": "Concise study guide title in {language}",
  "executive_summary": "2-4 sentence high-level overview in {language}",
  "key_takeaways": ["Takeaway 1 in {language}", "Takeaway 2 in {language}"],
  "core_concepts": [
    {{"concept": "Concept name in {language}", "explanation": "Clear explanation in {language}", "source": "Source title"}}
  ],
  "bulleted_highlights": ["Important detail or fact in {language}"]
}}

SOURCES:
{context}
"""
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.3)
    if err:
        return None, err
    try:
        return _extract_json_from_text(raw or ""), None
    except Exception as exc:
        return None, f"Failed to parse summary JSON: {exc}"


def generate_flashcards(api_key: str, model_name: str, context: str, language: str, count: int = 8) -> Tuple[Optional[List[Dict[str, str]]], Optional[str]]:
    prompt = f"""
Create {count} high-value study flashcards based strictly on the provided sources.
Write ALL text (front/question, back/answer, category, difficulty) in **{language}**.

Return ONLY valid JSON as a list of objects with this exact schema:
[
  {{
    "front": "Clear question or prompt in {language}",
    "back": "Accurate, concise answer in {language}",
    "category": "Topic or category in {language}",
    "difficulty": "Foundational | Intermediate | Advanced"
  }}
]

SOURCES:
{context}
"""
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.4)
    if err:
        return None, err
    try:
        parsed = _extract_json_from_text(raw or "")
        if isinstance(parsed, dict) and "flashcards" in parsed:
            parsed = parsed["flashcards"]
        if not isinstance(parsed, list) or not parsed:
            return None, "Flashcard generation returned an unexpected format."
        return parsed, None
    except Exception as exc:
        return None, f"Failed to parse flashcards JSON: {exc}"


def generate_quiz(api_key: str, model_name: str, context: str, language: str, num_questions: int = 5) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    prompt = f"""
Create a {num_questions}-question multiple-choice study quiz grounded in the provided sources.
Write ALL questions, options, and explanations in **{language}**.

Return ONLY valid JSON as a list of objects with this exact schema:
[
  {{
    "question": "Question text in {language}",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct_index": 0,
    "explanation": "Why the correct answer is right and why other options are incorrect, in {language}"
  }}
]
Ensure `correct_index` is an integer from 0 to 3 matching `options`.

SOURCES:
{context}
"""
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.35)
    if err:
        return None, err
    try:
        parsed = _extract_json_from_text(raw or "")
        if isinstance(parsed, dict) and "questions" in parsed:
            parsed = parsed["questions"]
        if not isinstance(parsed, list) or not parsed:
            return None, "Quiz generation returned an unexpected format."
        return parsed, None
    except Exception as exc:
        return None, f"Failed to parse quiz JSON: {exc}"


def generate_chart_spec(api_key: str, model_name: str, context: str, language: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Extracts quantitative metrics, comparisons, timelines, or—when qualitative—
    structured theme/concept importance weights for charting in Plotly.
    """
    prompt = f"""
Analyze the sources to build an informative data visualization in **{language}**.
1. If the sources contain explicit numbers, statistics, comparisons, timelines, rankings, or metrics, extract them accurately.
2. If the sources are purely qualitative or conceptual, extract the top 5-7 core themes/concepts from the sources and estimate their relative coverage/importance score (1 to 100) based on emphasis in the text, clearly marking `is_qualitative_estimate: true`.

Write ALL titles, labels, axis names, and notes in **{language}**.
Return ONLY valid JSON with this exact schema:
{{
  "chart_type": "bar | line | pie",
  "title": "Chart title in {language}",
  "x_label": "X-axis or category label in {language}",
  "y_label": "Y-axis or metric label in {language}",
  "is_qualitative_estimate": false,
  "insight_note": "Brief explanation of what the chart shows and how it reflects the sources, in {language}",
  "points": [
    {{"label": "Category or period in {language}", "value": 42.5, "detail": "Optional context in {language}"}}
  ]
}}

SOURCES:
{context}
"""
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.25)
    if err:
        return None, err
    try:
        parsed = _extract_json_from_text(raw or "")
        if not isinstance(parsed, dict) or not parsed.get("points"):
            return None, "Could not extract structured chart points from the sources."
        return parsed, None
    except Exception as exc:
        return None, f"Failed to parse chart specification JSON: {exc}"


def render_plotly_chart(spec: Dict[str, Any]) -> go.Figure:
    """Renders a clean Plotly figure from the extracted chart specification."""
    points = spec.get("points", [])
    df = pd.DataFrame(points)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)

    chart_type = (spec.get("chart_type") or "bar").lower()
    title = spec.get("title", "Source Data Overview")
    x_label = spec.get("x_label", "Category")
    y_label = spec.get("y_label", "Value")
    hover_cols = ["detail"] if "detail" in df.columns else None

    if chart_type == "line":
        fig = px.line(
            df,
            x="label",
            y="value",
            markers=True,
            title=title,
            labels={"label": x_label, "value": y_label},
            hover_data=hover_cols,
        )
    elif chart_type == "pie":
        fig = px.pie(
            df,
            names="label",
            values="value",
            title=title,
            hover_data=hover_cols,
        )
    else:
        fig = px.bar(
            df,
            x="label",
            y="value",
            title=title,
            labels={"label": x_label, "value": y_label},
            hover_data=hover_cols,
            color="value",
            color_continuous_scale="Blues",
        )

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=20),
        height=420,
    )
    return fig


def generate_video_storyboard(api_key: str, model_name: str, context: str, language: str, num_scenes: int = 5) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Generates a scene-by-scene explainer video script and storyboard in the target language."""
    prompt = f"""
Create a concise, educational {num_scenes}-scene video explainer script and storyboard based strictly on the provided sources.
Write ALL titles, narration, visual descriptions, and slide bullet points in **{language}**.

Return ONLY valid JSON with this exact schema:
{{
  "video_title": "Catchy explainer video title in {language}",
  "target_audience": "Audience description in {language}",
  "total_estimated_seconds": 60,
  "scenes": [
    {{
      "scene_number": 1,
      "heading": "Slide/scene title in {language}",
      "duration_seconds": 12,
      "narration": "Spoken voiceover script in {language}",
      "visual_description": "Visual or b-roll direction in {language}",
      "on_screen_points": ["Short slide bullet 1 in {language}", "Short slide bullet 2 in {language}"]
    }}
  ]
}}

SOURCES:
{context}
"""
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.4)
    if err:
        return None, err
    try:
        parsed = _extract_json_from_text(raw or "")
        if not isinstance(parsed, dict) or not parsed.get("scenes"):
            return None, "Video storyboard returned an unexpected format."
        return parsed, None
    except Exception as exc:
        return None, f"Failed to parse video storyboard JSON: {exc}"


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Loads a clean TrueType font if available on the host, falling back gracefully."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    """Wraps text into lines fitting within max_width pixels."""
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def render_slideshow_mp4(storyboard: Dict[str, Any], width: int = 1280, height: int = 720, fps: int = 2) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Renders slide frames with Pillow and encodes a silent MP4 slideshow via imageio/ffmpeg.
    Returns (mp4_bytes_or_none, error_message_or_none).
    """
    if imageio is None or np is None:
        return None, "Video encoding libraries (`imageio`, `numpy`) are not available in this environment."

    scenes = storyboard.get("scenes", [])
    if not scenes:
        return None, "No scenes available to render."

    title_font = _load_font(42, bold=True)
    sub_font = _load_font(24, bold=False)
    bullet_font = _load_font(28, bold=False)
    badge_font = _load_font(20, bold=True)

    frames_rgb: List[np.ndarray] = []

    try:
        for scene in scenes:
            img = Image.new("RGB", (width, height), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)

            # Top accent bar & scene badge
            draw.rectangle([0, 0, width, 10], fill=(99, 102, 241))
            scene_num = scene.get("scene_number", "")
            duration = max(2, min(int(scene.get("duration_seconds", 6)), 15))
            badge_text = f"SCENE {scene_num}  •  ~{duration}s"
            draw.rounded_rectangle([64, 42, 310, 82], radius=8, fill=(30, 41, 59))
            draw.text((80, 50), badge_text, font=badge_font, fill=(165, 180, 252))

            # Scene heading
            heading = str(scene.get("heading", ""))
            heading_lines = _wrap_text(draw, heading, title_font, width - 128)
            y = 112
            for line in heading_lines[:2]:
                draw.text((64, y), line, font=title_font, fill=(248, 250, 252))
                y += 52

            # Divider line
            y += 12
            draw.line([64, y, width - 64, y], fill=(51, 65, 85), width=2)
            y += 28

            # On-screen points
            points = scene.get("on_screen_points") or []
            if not points and scene.get("narration"):
                points = [str(scene.get("narration"))]

            for pt in points[:4]:
                wrapped = _wrap_text(draw, f"• {pt}", bullet_font, width - 150)
                for wline in wrapped[:3]:
                    if y < height - 135:
                        draw.text((76, y), wline, font=bullet_font, fill=(226, 232, 240))
                        y += 38
                y += 10

            # Bottom narration caption bar
            narration = str(scene.get("narration", ""))
            if narration:
                draw.rectangle([0, height - 105, width, height], fill=(2, 6, 23))
                narr_lines = _wrap_text(draw, narration, sub_font, width - 128)
                ny = height - 88
                for nline in narr_lines[:2]:
                    draw.text((64, ny), nline, font=sub_font, fill=(148, 163, 184))
                    ny += 32

            arr = np.asarray(img)
            for _ in range(duration * fps):
                frames_rgb.append(arr)

        if not frames_rgb:
            return None, "No video frames were generated."

        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            with imageio.get_writer(tmp_path, fps=fps, codec="libx264", quality=7) as writer:
                for frame in frames_rgb:
                    writer.append_data(frame)

            with open(tmp_path, "rb") as f:
                mp4_data = f.read()
            return mp4_data, None
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    except Exception as exc:
        return None, f"MP4 encoding failed in this environment ({exc}). You can still download the full script & storyboard."


def format_storyboard_markdown(storyboard: Dict[str, Any]) -> str:
    """Formats a storyboard dict into a clean downloadable Markdown script."""
    lines = [
        f"# {storyboard.get('video_title', 'Explainer Video Script')}",
        f"**Target Audience:** {storyboard.get('target_audience', 'General')}",
        f"**Estimated Duration:** ~{storyboard.get('total_estimated_seconds', 60)} seconds",
        "",
    ]
    for scene in storyboard.get("scenes", []):
        lines.append(f"## Scene {scene.get('scene_number', '')}: {scene.get('heading', '')} ({scene.get('duration_seconds', '')}s)")
        if scene.get("visual_description"):
            lines.append(f"- **Visual / Scene Direction:** {scene['visual_description']}")
        if scene.get("on_screen_points"):
            lines.append("- **On-Screen Slide Points:**")
            for pt in scene["on_screen_points"]:
                lines.append(f"  - {pt}")
        if scene.get("narration"):
            lines.append(f"- **Narration / Voiceover:** {scene['narration']}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UI Renderers: Sidebar, Chat, and Studio Tabs
# ---------------------------------------------------------------------------

def render_sidebar() -> Tuple[str, str, str]:
    """Renders the source panel, API key/model settings, and output language selector."""
    with st.sidebar:
        st.markdown("### ⚙️ Settings & Language")

        # Output Language Selector
        lang_choice = st.selectbox(
            "Output Language",
            options=SUPPORTED_LANGUAGES,
            index=0,
            help="All generated outputs—Summary, Flashcards, Quiz, Charts, and Video—will be produced in this language.",
        )
        if lang_choice == "Custom...":
            custom_lang = st.text_input("Specify Target Language", placeholder="e.g., Japanese, Turkish, Portuguese")
            output_language = custom_lang.strip() or "English"
        else:
            output_language = lang_choice

        # Model Selector
        selected_model = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_MODELS,
            index=0,
            help="Choose a current Gemini model. Falls back to gemini-2.5-flash if needed.",
        )

        # API Key Input (optional override)
        manual_key = st.text_input(
            "Gemini API Key (optional if set in Secrets/Env)",
            type="password",
            placeholder="AIza...",
            help="Reads from st.secrets['GEMINI_API_KEY'] or GEMINI_API_KEY env var automatically.",
        )
        api_key = resolve_api_key(manual_key)
        if api_key:
            st.caption("🔑 Gemini API key configured.")
        else:
            st.caption("⚠️ API key not yet set.")

        st.divider()
        st.markdown("### 📚 Study Sources")

        # 1. File Uploads
        uploaded_files = st.file_uploader(
            "Upload files (PDF, TXT, MD, CSV, XLSX, DOCX)",
            type=["pdf", "txt", "md", "csv", "xlsx", "xls", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            added_any = False
            for up in uploaded_files:
                token = f"{up.name}:{len(up.getvalue())}"
                if token not in st.session_state.processed_upload_tokens:
                    src = extract_uploaded_file(up)
                    st.session_state.processed_upload_tokens.add(token)
                    if src:
                        st.session_state.sources.append(src)
                        added_any = True
            if added_any:
                clear_generated_studio_outputs()
                st.toast("Added uploaded source(s).", icon="✅")

        # 2. YouTube Link
        with st.expander("🎬 Add YouTube Link", expanded=False):
            yt_url = st.text_input("YouTube URL", key="yt_url_input", placeholder="https://www.youtube.com/watch?v=...")
            if st.button("Fetch Transcript", key="add_yt_btn", use_container_width=True):
                if yt_url.strip():
                    with st.spinner("Fetching YouTube transcript..."):
                        yt_src = fetch_youtube_source(yt_url)
                    if yt_src:
                        st.session_state.sources.append(yt_src)
                        clear_generated_studio_outputs()
                        st.toast("Added YouTube transcript source.", icon="✅")
                        st.rerun()
                else:
                    st.info("Enter a YouTube URL first.")

        # 3. Website URL
        with st.expander("🌐 Add Website URL", expanded=False):
            web_url = st.text_input("Article / Webpage URL", key="web_url_input", placeholder="https://example.com/article")
            if st.button("Extract Article", key="add_web_btn", use_container_width=True):
                if web_url.strip():
                    with st.spinner("Extracting webpage content..."):
                        web_src = fetch_website_source(web_url)
                    if web_src:
                        st.session_state.sources.append(web_src)
                        clear_generated_studio_outputs()
                        st.toast("Added website source.", icon="✅")
                        st.rerun()
                else:
                    st.info("Enter a webpage URL first.")

        st.divider()

        # Active Sources List
        sources: List[StudySource] = st.session_state.sources
        st.markdown(f"**Active Sources ({len(sources)})**")

        if not sources:
            st.info("No sources added yet. Upload a file or add a YouTube/website link above.")
        else:
            if st.button("🗑️ Clear All Sources", key="clear_all_sources_btn", use_container_width=True):
                st.session_state.sources = []
                st.session_state.processed_upload_tokens = set()
                st.session_state.chat_history = []
                clear_generated_studio_outputs()
                st.rerun()

            remove_idx: Optional[int] = None
            for i, src in enumerate(sources):
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-title">{src.title}</div>
                        <div class="source-meta">{src.source_type} • {src.status} • {src.word_count:,} words ({src.char_count:,} chars)</div>
                        {f'<div class="source-meta">{src.note}</div>' if src.note else ''}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Remove", key=f"remove_src_{i}", use_container_width=True):
                    remove_idx = i

            if remove_idx is not None:
                st.session_state.sources.pop(remove_idx)
                clear_generated_studio_outputs()
                st.rerun()

    return api_key, selected_model, output_language


def render_chat_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders grounded Q&A over added sources."""
    st.markdown("#### 💬 Grounded Source Q&A")
    st.caption(f"Answers are grounded in your active sources and written in **{language}**.")

    if not context:
        st.info("Add at least one study source in the sidebar to ask questions grounded in your material.")
        return

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question about your sources...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
