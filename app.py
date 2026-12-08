import io
import json
import os
import re
import subprocess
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

try:
    import docx
except ImportError:
    docx = None

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import numpy as np
except ImportError:
    imageio = None
    imageio_ffmpeg = None
    np = None


APP_TITLE = "Cognify Studio AI — Gemini Study Workspace"
DEFAULT_MODEL = "gemini-3.8-flash"
AVAILABLE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-carbon",
    "gemini-4-neon",
    "Custom model ID...",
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

LANGUAGE_TO_TTS_CODE: Dict[str, str] = {
    "english": "en",
    "urdu": "ur",
    "urdu / اردو": "ur",
    "spanish": "es",
    "spanish / español": "es",
    "arabic": "ar",
    "arabic / العربية": "ar",
    "french": "fr",
    "french / français": "fr",
    "german": "de",
    "german / deutsch": "de",
    "hindi": "hi",
    "hindi / हिन्दी": "hi",
    "japanese": "ja",
    "turkish": "tr",
    "portuguese": "pt",
    "italian": "it",
    "korean": "ko",
    "russian": "ru",
    "chinese": "zh-CN",
}

MAX_CHARS_PER_SOURCE = 120_000
MAX_TOTAL_CONTEXT_CHARS = 300_000


@dataclass
class StudySource:
    """Represents an ingested source in the study workspace."""

    source_id: str
    title: str
    source_type: str
    content: str
    status: str = "Ready"
    note: str = ""
    char_count: int = field(init=False)
    word_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.content)
        self.word_count = len(self.content.split())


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
        "audio_mp3_bytes": None,
        "media_notice": "",
        "discovered_models": [],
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
    st.session_state.audio_mp3_bytes = None
    st.session_state.media_notice = ""


def resolve_api_key(sidebar_key: str) -> str:
    """Reads GEMINI_API_KEY safely from st.secrets, environment, or sidebar input."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()

    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    return ""


def get_gemini_client(api_key: str) -> genai.Client:
    """Creates an initialized Google GenAI client."""
    return genai.Client(api_key=api_key)


def list_available_gemini_models(api_key: str) -> List[str]:
    """Lists Gemini models accessible with the user's API key."""
    client = get_gemini_client(api_key)
    names: List[str] = []
    for m in client.models.list():
        raw_name = getattr(m, "name", "") or ""
        clean = raw_name.replace("models/", "").strip()
        if clean and "gemini" in clean and "embedding" not in clean and "imagen" not in clean and "veo" not in clean:
            if clean not in names:
                names.append(clean)
    return names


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
    """Calls Gemini with graceful error handling and fallback across current models."""
    if not api_key:
        return None, (
            "No Gemini API key found. Add GEMINI_API_KEY to .streamlit/secrets.toml "
            "or environment variables, or paste your key in the sidebar."
        )

    config_kwargs: Dict[str, Any] = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if expect_json:
        config_kwargs["response_mime_type"] = "application/json"

    config = types.GenerateContentConfig(**config_kwargs)

    fallback_candidates = [
        model_name,
        DEFAULT_MODEL,
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    models_to_try: List[str] = []
    for candidate in fallback_candidates:
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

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
                st.toast(f"Used fallback model `{active_model}`.", icon="ℹ️")
            return text, None

        except genai_errors.APIError as exc:
            msg = str(exc)
            last_error = msg
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                if idx + 1 < len(models_to_try):
                    continue
                return None, (
                    "Rate limit or quota reached for your Gemini API key. Wait a moment, "
                    "switch to a Flash-Lite model, or check Google AI Studio quota limits."
                )
            if "401" in msg or "403" in msg or "API_KEY_INVALID" in msg:
                return None, "Invalid Gemini API key or unauthorized access. Verify your key in Google AI Studio."
            if "404" in msg or "NOT_FOUND" in msg:
                if idx + 1 < len(models_to_try):
                    continue
                return None, (
                    f"Model `{active_model}` is not available for this API key or endpoint. "
                    "Click 'Check Available Models' in the sidebar to see active models on your key."
                )

        except Exception as exc:
            last_error = str(exc)
            if idx + 1 < len(models_to_try):
                continue

    return None, f"Gemini API request failed: {last_error}"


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
        st.warning(f"{filename} is empty and was skipped.")
        return None

    try:
        if lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages_text: List[str] = []
            for i, page in enumerate(reader.pages, start=1):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages_text.append(f"[Page {i}]\n{extracted.strip()}")
            full_text = "\n\n".join(pages_text).strip()
            if not full_text:
                st.warning(f"No extractable text found in {filename} (it may be a scanned image PDF).")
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
                st.warning(f"{filename} contains no text.")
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
                st.warning(f"{filename} contains no markdown content.")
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
                st.warning(f"{filename} has no rows.")
                return None
            cols_str = ", ".join(str(c) for c in df.columns)
            table_md = df.head(200).to_markdown(index=False)
            summary_block = f"Columns: {cols_str}\nShape: {df.shape[0]} rows x {df.shape[1]} columns\n\n{table_md}"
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
            parts: List[str] = []
            for sheet_name, df in sheets.items():
                if not df.empty:
                    sheet_md = df.head(150).to_markdown(index=False)
                    parts.append(f"### Sheet: {sheet_name} ({df.shape[0]} rows x {df.shape[1]} cols)\n{sheet_md}")
            full_text = "\n\n".join(parts).strip()
            if not full_text:
                st.warning(f"{filename} sheets are empty.")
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
                st.error("python-docx is not installed. Add python-docx to requirements.txt.")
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
                st.warning(f"No readable text found in {filename}.")
                return None
            text, note = _truncate_text(full_text)
            return StudySource(
                source_id=f"docx_{filename}_{len(raw_bytes)}",
                title=filename,
                source_type="DOCX",
                content=text,
                note=note,
            )

        st.warning(f"Unsupported file type for {filename}.")
        return None

    except Exception as exc:
        st.error(f"Could not read {filename}: {exc}")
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
        st.error("Please enter a valid YouTube video URL.")
        return None

    if YouTubeTranscriptApi is None:
        st.error("youtube-transcript-api is not installed. Ensure it is included in requirements.txt.")
        return None

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.list(video_id)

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
                f"No captions/transcripts are available for YouTube video {video_id}. "
                "Captions may be disabled; try pasting the transcript into a .txt file instead."
            )
            return None

        fetched = selected_transcript.fetch()
        lines: List[str] = []
        for snippet in fetched:
            txt = getattr(snippet, "text", None)
            if txt is None and isinstance(snippet, dict):
                txt = snippet.get("text", "")
            if txt and txt.strip():
                lines.append(txt.strip())

        full_text = " ".join(lines).strip()
        if not full_text:
            st.warning(f"Transcript for {video_id} was empty.")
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
            f"Unable to retrieve transcript for YouTube video {video_id} ({exc}). "
            "If captions are disabled or blocked on cloud IPs, copy the transcript into a .txt or .md file."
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
            title = (
                title_tag.get_text(strip=True)
                if title_tag and title_tag.get_text(strip=True)
                else urlparse(url).netloc
            )

            for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
                tag.decompose()

            container = soup.find("article") or soup.find("main") or soup.body or soup
            blocks: List[str] = []
            for el in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"]):
                line = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
                if len(line) >= 20 or el.name in ("h1", "h2", "h3"):
                    blocks.append(line)

            raw_text = "\n\n".join(blocks).strip()
            if not raw_text:
                raw_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True)).strip()

        if not raw_text:
            st.warning(f"No readable article text could be extracted from {url}.")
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
        st.error(f"Timed out while fetching {url}.")
        return None
    except requests.exceptions.RequestException as exc:
        st.error(f"Failed to fetch website {url}: {exc}")
        return None
    except Exception as exc:
        st.error(f"Error parsing content from {url}: {exc}")
        return None


def build_grounded_context(sources: List[StudySource]) -> str:
    """Combines all active study sources with clear source attribution and size guard."""
    sections: List[str] = []
    total_chars = 0
    for idx, src in enumerate(sources, start=1):
        header = f"=== SOURCE {idx}: [{src.source_type}] {src.title} ==="
        body = src.content
        remaining = MAX_TOTAL_CONTEXT_CHARS - total_chars - len(header) - 20
        if remaining <= 200:
            sections.append(f"{header}\n[Omitted due to total context cap]")
            break
        if len(body) > remaining:
            body = body[:remaining] + "\n[...truncated for context budget...]"
        block = f"{header}\n{body}"
        sections.append(block)
        total_chars += len(block)
    return "\n\n".join(sections)


def generate_summary(
    api_key: str, model_name: str, context: str, language: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Generates a structured study summary in the target language."""
    prompt = (
        f"Analyze the provided study sources and generate a structured summary in **{language}**.\n"
        f"Ground every claim in the sources and cite source titles where helpful.\n"
        f'Return ONLY valid JSON with keys: "title", "executive_summary", "key_takeaways" (list of strings), '
        f'"core_concepts" (list of {{"concept": ..., "explanation": ..., "source": ...}}), '
        f'and "bulleted_highlights" (list of strings).\n\nSOURCES:\n{context}'
    )
    raw, err = call_gemini(api_key, model_name, prompt, expect_json=True, temperature=0.3)
    if err:
        return None, err
    try:
        return _extract_json_from_text(raw or ""), None
    except Exception as exc:
        return None, f"Failed to parse summary JSON: {exc}"


def generate_flashcards(
    api_key: str, model_name: str, context: str, language: str, count: int = 8
) -> Tuple[Optional[List[Dict[str, str]]], Optional[str]]:
    """Generates study flashcards in the target language."""
    prompt = (
        f"Create {count} study flashcards based strictly on the provided sources.\n"
        f"Write ALL text in **{language}**.\n"
        f'Return ONLY valid JSON as a list of objects with keys: "front", "back", "category", "difficulty".\n\n'
        f"SOURCES:\n{context}"
    )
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


def generate_quiz(
    api_key: str, model_name: str, context: str, language: str, num_questions: int = 5
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """Generates a multiple-choice quiz in the target language."""
    prompt = (
        f"Create a {num_questions}-question multiple-choice quiz grounded in the provided sources.\n"
        f"Write ALL questions, options, and explanations in **{language}**.\n"
        f'Return ONLY valid JSON as a list of objects with keys: "question", "options" (4 strings), '
        f'"correct_index" (0..3), "explanation".\n\nSOURCES:\n{context}'
    )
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


def generate_chart_spec(
    api_key: str, model_name: str, context: str, language: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extracts quantitative data or qualitative concept importance weights for Plotly."""
    prompt = (
        f"Analyze the sources to build a chart specification in **{language}**.\n"
        f"Extract real numbers/comparisons/timelines if present; if purely qualitative, extract 5-7 core themes "
        f"with relative importance scores (1-100) and set is_qualitative_estimate to true.\n"
        f'Return ONLY valid JSON with keys: "chart_type" ("bar"|"line"|"pie"), "title", "x_label", "y_label", '
        f'"is_qualitative_estimate", "insight_note", and "points" (list of {{"label": ..., "value": number, "detail": ...}}).\n\n'
        f"SOURCES:\n{context}"
    )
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


def generate_video_storyboard(
    api_key: str, model_name: str, context: str, language: str, num_scenes: int = 5
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Generates a scene-by-scene explainer video script and storyboard in the target language."""
    prompt = (
        f"Create a {num_scenes}-scene educational video script and storyboard in **{language}** based on the sources.\n"
        f"Keep each scene's narration natural to speak aloud in **{language}** (around 20-45 words per scene).\n"
        f'Return ONLY valid JSON with keys: "video_title", "target_audience", "total_estimated_seconds", '
        f'and "scenes" (list of {{"scene_number": int, "heading": str, "duration_seconds": int, '
        f'"narration": str, "visual_description": str, "on_screen_points": [str]}}).\n\n'
        f"SOURCES:\n{context}"
    )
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


def resolve_tts_lang_code(language: str) -> str:
    """Maps a UI language label to a gTTS language code."""
    key = (language or "English").strip().lower()
    if key in LANGUAGE_TO_TTS_CODE:
        return LANGUAGE_TO_TTS_CODE[key]
    for prefix, code in [
        ("urdu", "ur"),
        ("spanish", "es"),
        ("arabic", "ar"),
        ("french", "fr"),
        ("german", "de"),
        ("hindi", "hi"),
        ("english", "en"),
    ]:
        if prefix in key:
            return code
    # If user typed a 2-letter code like 'tr' or 'ja'
    if re.fullmatch(r"[a-z]{2}(?:-[A-Za-z]{2})?", language.strip()):
        return language.strip()
    return "en"


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Loads a TrueType font if present on the system, otherwise default bitmap font."""
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> List[str]:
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


def _render_scene_frame(
    scene: Dict[str, Any],
    duration_sec: float,
    width: int,
    height: int,
    title_font: ImageFont.ImageFont,
    sub_font: ImageFont.ImageFont,
    bullet_font: ImageFont.ImageFont,
    badge_font: ImageFont.ImageFont,
) -> np.ndarray:
    """Renders a single slide image array for a scene."""
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 10], fill=(99, 102, 241))
    scene_num = scene.get("scene_number", "")
    badge_text = f"SCENE {scene_num}  •  ~{max(1, round(duration_sec))}s"
    draw.rounded_rectangle([64, 42, 320, 82], radius=8, fill=(30, 41, 59))
    draw.text((80, 50), badge_text, font=badge_font, fill=(165, 180, 252))

    heading = str(scene.get("heading", ""))
    heading_lines = _wrap_text(draw, heading, title_font, width - 128)
    y = 112
    for line in heading_lines[:2]:
        draw.text((64, y), line, font=title_font, fill=(248, 250, 252))
        y += 52

    y += 12
    draw.line([64, y, width - 64, y], fill=(51, 65, 85), width=2)
    y += 28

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

    narration = str(scene.get("narration", ""))
    if narration:
        draw.rectangle([0, height - 105, width, height], fill=(2, 6, 23))
        narr_lines = _wrap_text(draw, narration, sub_font, width - 128)
        ny = height - 88
        for nline in narr_lines[:2]:
            draw.text((64, ny), nline, font=sub_font, fill=(148, 163, 184))
            ny += 32

    return np.asarray(img)


def _get_ffmpeg_binary() -> Optional[str]:
    """Resolves the ffmpeg executable path via imageio_ffmpeg or PATH."""
    if imageio_ffmpeg is not None:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.exists(exe):
                return exe
        except Exception:
            pass
    return "ffmpeg"


def render_voiced_video_and_audio(
    storyboard: Dict[str, Any],
    language: str,
    width: int = 1280,
    height: int = 720,
    fps: int = 2,
) -> Tuple[Optional[bytes], Optional[bytes], str]:
    """
    Generates spoken voiceover MP3 per scene using gTTS, concatenates voiceover audio,
    and muxes synchronized slide frames + voiceover into an MP4 video with audio.
    Returns (mp4_bytes, combined_mp3_bytes, notice_message).
    """
    scenes = storyboard.get("scenes", [])
    if not scenes:
        return None, None, "No scenes available to generate audio or video."

    if gTTS is None:
        return None, None, "gTTS is not installed. Add gTTS to requirements.txt to enable voiceover."

    if imageio is None or np is None:
        return None, None, "imageio and numpy are required to render video frames."

    tts_lang = resolve_tts_lang_code(language)
    title_font = _load_font(42, bold=True)
    sub_font = _load_font(24, bold=False)
    bullet_font = _load_font(28, bold=False)
    badge_font = _load_font(20, bold=True)

    ffmpeg_exe = _get_ffmpeg_binary()
    frames_rgb: List[np.ndarray] = []
    scene_mp3_paths: List[str] = []
    combined_audio_parts: List[bytes] = []
    notices: List[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, scene in enumerate(scenes, start=1):
            narration_text = str(scene.get("narration") or scene.get("heading") or "").strip()
            fallback_duration = float(max(3, min(int(scene.get("duration_seconds", 6)), 15)))
            scene_duration = fallback_duration

            if narration_text:
                scene_mp3 = os.path.join(tmp_dir, f"scene_{idx}.mp3")
                try:
                    tts = gTTS(text=narration_text, lang=tts_lang, slow=False)
                    tts.save(scene_mp3)
                    with open(scene_mp3, "rb") as af:
                        mp3_data = af.read()
                    combined_audio_parts.append(mp3_data)
                    scene_mp3_paths.append(scene_mp3)

                    # Measure actual audio duration using ffprobe/ffmpeg if possible
                    probe_cmd = [ffmpeg_exe, "-i", scene_mp3]
                    probe_res = subprocess.run(
                        probe_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", probe_res.stderr or "")
                    if dur_match:
                        hours = int(dur_match.group(1))
                        mins = int(dur_match.group(2))
                        secs = float(dur_match.group(3))
                        measured = hours * 3600 + mins * 60 + secs
                        if measured > 0.5:
                            scene_duration = measured + 0.4
                except Exception as exc:
                    notices.append(f"Scene {idx} voice synthesis fallback ({exc}).")

            frame_arr = _render_scene_frame(
                scene=scene,
                duration_sec=scene_duration,
                width=width,
                height=height,
                title_font=title_font,
                sub_font=sub_font,
                bullet_font=bullet_font,
                badge_font=badge_font,
            )
            num_frames = max(1, int(round(scene_duration * fps)))
            for _ in range(num_frames):
                frames_rgb.append(frame_arr)

        combined_mp3_bytes = b"".join(combined_audio_parts) if combined_audio_parts else None

        if not frames_rgb:
            return None, combined_mp3_bytes, "No slide frames could be generated."

        silent_mp4_path = os.path.join(tmp_dir, "slides_silent.mp4")
        voiced_mp4_path = os.path.join(tmp_dir, "slides_voiced.mp4")

        try:
            with imageio.get_writer(silent_mp4_path, fps=fps, codec="libx264", quality=7) as writer:
                for frame in frames_rgb:
                    writer.append_data(frame)
        except Exception as exc:
            return None, combined_mp3_bytes, f"Slide MP4 encoding failed ({exc}). Audio track is still available."

        if not scene_mp3_paths:
            with open(silent_mp4_path, "rb") as vf:
                return vf.read(), combined_mp3_bytes, "Generated slide video; voiceover audio could not be synthesized."

        # Concatenate all scene MP3 files cleanly via ffmpeg concat demuxer
        concat_list_path = os.path.join(tmp_dir, "concat_list.txt")
        merged_mp3_path = os.path.join(tmp_dir, "full_voiceover.mp3")
        with open(concat_list_path, "w", encoding="utf-8") as lf:
            for mp3_path in scene_mp3_paths:
                safe_path = mp3_path.replace("'", "'\\''")
                lf.write(f"file '{safe_path}'\n")

        concat_cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list_path,
            "-c:a",
            "libmp3lame",
            "-q:a",
            "4",
            merged_mp3_path,
        ]
        concat_proc = subprocess.run(concat_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        audio_input_path = merged_mp3_path if (concat_proc.returncode == 0 and os.path.exists(merged_mp3_path)) else scene_mp3_paths[0]

        mux_cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            silent_mp4_path,
            "-i",
            audio_input_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            voiced_mp4_path,
        ]
        mux_proc = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if mux_proc.returncode == 0 and os.path.exists(voiced_mp4_path):
            with open(voiced_mp4_path, "rb") as vf:
                mp4_bytes = vf.read()
            notice_text = f"Voiced MP4 generated (TTS language: {tts_lang}). " + " ".join(notices)
            return mp4_bytes, combined_mp3_bytes, notice_text.strip()

        with open(silent_mp4_path, "rb") as vf:
            mp4_bytes = vf.read()
        fallback_notice = (
            f"Audio muxing returned code {mux_proc.returncode}; provided video and separate voiceover audio. "
            + " ".join(notices)
        )
        return mp4_bytes, combined_mp3_bytes, fallback_notice.strip()


def format_storyboard_markdown(storyboard: Dict[str, Any]) -> str:
    """Formats a storyboard dict into a clean downloadable Markdown script."""
    lines: List[str] = [
        f"# {storyboard.get('video_title', 'Explainer Video Script')}",
        f"**Target Audience:** {storyboard.get('target_audience', 'General')}",
        f"**Estimated Duration:** ~{storyboard.get('total_estimated_seconds', 60)} seconds",
        "",
    ]
    for scene in storyboard.get("scenes", []):
        s_num = scene.get("scene_number", "")
        s_head = scene.get("heading", "")
        s_dur = scene.get("duration_seconds", "")
        lines.append(f"## Scene {s_num}: {s_head} ({s_dur}s)")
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


def render_sidebar() -> Tuple[str, str, str]:
    """Renders the source panel, API key/model settings, and output language selector."""
    with st.sidebar:
        st.markdown("### ⚙️ Settings & Language")

        lang_choice = st.selectbox(
            "Output Language",
            options=SUPPORTED_LANGUAGES,
            index=0,
            help="All generated outputs use this language.",
        )
        if lang_choice == "Custom...":
            custom_lang = st.text_input("Specify Target Language", placeholder="e.g., Japanese, Turkish")
            output_language = custom_lang.strip() or "English"
        else:
            output_language = lang_choice

        manual_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            placeholder="AIza...",
            help="Reads from st.secrets['GEMINI_API_KEY'] or GEMINI_API_KEY env var automatically.",
        )
        api_key = resolve_api_key(manual_key)
        st.caption("🔑 Gemini API key configured." if api_key else "⚠️ API key not yet set.")

        model_options = list(AVAILABLE_MODELS)
        if st.session_state.discovered_models:
            for dm in st.session_state.discovered_models:
                if dm not in model_options:
                    model_options.insert(len(model_options) - 1, dm)

        model_choice = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=0,
            help="Choose a current Gemini model or enter a custom model ID.",
        )
        if model_choice == "Custom model ID...":
            custom_model = st.text_input("Custom Model ID", value=DEFAULT_MODEL)
            selected_model = custom_model.strip() or DEFAULT_MODEL
        else:
            selected_model = model_choice

        if api_key and st.button("🔍 Check Available Models", key="btn_check_models", use_container_width=True):
            with st.spinner("Checking models for your API key..."):
                try:
                    found = list_available_gemini_models(api_key)
                    st.session_state.discovered_models = found
                    st.success(f"Found {len(found)} Gemini models.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not list models: {exc}")

        st.divider()
        st.markdown("### 📚 Study Sources")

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

        with st.expander("🎬 Add YouTube Link", expanded=False):
            yt_url = st.text_input(
                "YouTube URL",
                key="yt_url_input",
                placeholder="https://www.youtube.com/watch?v=...",
            )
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

        with st.expander("🌐 Add Website URL", expanded=False):
            web_url = st.text_input(
                "Article / Webpage URL",
                key="web_url_input",
                placeholder="https://example.com/article",
            )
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

        sources: List[StudySource] = st.session_state.sources
        st.markdown(f"**Active Sources ({len(sources)})**")

        if not sources:
            st.info("No sources added yet. Upload a file or add a YouTube or website link above.")
        else:
            if st.button("🗑️ Clear All Sources", key="clear_all_sources_btn", use_container_width=True):
                st.session_state.sources = []
                st.session_state.processed_upload_tokens = set()
                st.session_state.chat_history = []
                clear_generated_studio_outputs()
                st.rerun()

            remove_idx: Optional[int] = None
            for i, src in enumerate(sources):
                note_html = f'<div class="source-meta">{src.note}</div>' if src.note else ""
                meta_line = f"{src.source_type} • {src.status} • {src.word_count:,} words ({src.char_count:,} chars)"
                st.markdown(
                    f'<div class="source-card"><div class="source-title">{src.title}</div>'
                    f'<div class="source-meta">{meta_line}</div>{note_html}</div>',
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

        recent_history = st.session_state.chat_history[-6:]
        history_lines = [f"{item['role'].upper()}: {item['content']}" for item in recent_history]
        history_text = "\n".join(history_lines)

        grounded_prompt = (
            f"You are a helpful study assistant. Answer the user's question in **{language}** "
            f"using ONLY the provided sources.\n"
            f"If the answer cannot be found in the sources, state clearly that the sources do not cover that point.\n"
            f"Reference source titles when citing facts.\n\n"
            f"RECENT CONVERSATION:\n{history_text}\n\n"
            f"SOURCES:\n{context}"
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking from your sources..."):
                answer, err = call_gemini(api_key, model_name, grounded_prompt, temperature=0.25)
            if err:
                st.error(err)
            else:
                st.markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})


def render_summary_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders structured summary, key takeaways, core concepts, and highlights."""
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.markdown("#### 📝 Study Summary & Key Concepts")
        st.caption(f"Generated in **{language}** from your active sources.")
    with col_b:
        gen_clicked = st.button("Generate Summary", key="btn_gen_summary", type="primary", use_container_width=True)

    if not context:
        st.info("Add at least one source in the sidebar to generate a summary.")
        return

    if gen_clicked:
        with st.spinner(f"Generating structured summary in {language}..."):
            data, err = generate_summary(api_key, model_name, context, language)
        if err:
            st.error(err)
        else:
            st.session_state.summary_data = data
            st.toast("Summary ready.", icon="📝")

    data = st.session_state.summary_data
    if not data:
        st.info("Click **Generate Summary** to create an executive overview, core concepts, and bulleted highlights.")
        return

    st.subheader(data.get("title", "Study Summary"))
    st.markdown("**Executive Summary**")
    st.write(data.get("executive_summary", ""))

    takeaways = data.get("key_takeaways") or []
    if takeaways:
        st.markdown("**Key Takeaways**")
        for item in takeaways:
            st.markdown(f"- {item}")

    concepts = data.get("core_concepts") or []
    if concepts:
        st.markdown("**Core Concepts**")
        for concept_item in concepts:
            c_title = concept_item.get("concept", "Concept")
            c_exp = concept_item.get("explanation", "")
            c_src = concept_item.get("source", "")
            src_badge = f" — *Source: {c_src}*" if c_src else ""
            st.markdown(f"- **{c_title}:** {c_exp}{src_badge}")

    highlights = data.get("bulleted_highlights") or []
    if highlights:
        st.markdown("**Bulleted Highlights**")
        for h in highlights:
            st.markdown(f"* {h}")


def render_flashcards_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders interactive study flashcards with flip/reveal, navigation, and export."""
    c1, c2, c3 = st.columns([2.5, 1, 1])
    with c1:
        st.markdown("#### 🃏 Interactive Flashcards")
        st.caption(f"Study cards in **{language}** with category and difficulty tags.")
    with c2:
        card_count = st.number_input(
            "Cards",
            min_value=4,
            max_value=20,
            value=8,
            step=2,
            label_visibility="collapsed",
        )
    with c3:
        gen_clicked = st.button("Generate Cards", key="btn_gen_cards", type="primary", use_container_width=True)

    if not context:
        st.info("Add at least one source in the sidebar to generate flashcards.")
        return

    if gen_clicked:
        with st.spinner(f"Creating {int(card_count)} flashcards in {language}..."):
            cards, err = generate_flashcards(api_key, model_name, context, language, count=int(card_count))
        if err:
            st.error(err)
        else:
            st.session_state.flashcards_data = cards
            st.session_state.flashcard_index = 0
            st.session_state.flashcard_revealed = False
            st.toast("Flashcards generated.", icon="🃏")

    cards = st.session_state.flashcards_data
    if not cards:
        st.info("Click **Generate Cards** to build an interactive flashcard deck.")
        return

    idx = max(0, min(st.session_state.flashcard_index, len(cards) - 1))
    st.session_state.flashcard_index = idx
    card = cards[idx]

    category = card.get("category", "General")
    difficulty = card.get("difficulty", "Standard")
    front_text = card.get("front", "")
    back_text = card.get("back", "")

    st.markdown(
        f'<div class="flashcard-box"><div class="flashcard-label">Card {idx + 1} of {len(cards)} • {category} • {difficulty}</div>'
        f'<div style="font-size: 1.15rem; font-weight: 600; color: #0f172a;">{front_text}</div></div>',
        unsafe_allow_html=True,
    )

    if st.session_state.flashcard_revealed:
        st.success(f"**Answer:** {back_text}")

    nav1, nav2, nav3 = st.columns([1, 1, 1])
    with nav1:
        if st.button("⬅️ Previous", key="fc_prev", use_container_width=True, disabled=(idx == 0)):
            st.session_state.flashcard_index = idx - 1
            st.session_state.flashcard_revealed = False
            st.rerun()
    with nav2:
        flip_label = "Hide Answer" if st.session_state.flashcard_revealed else "Flip / Reveal Answer"
        if st.button(flip_label, key="fc_flip", use_container_width=True):
            st.session_state.flashcard_revealed = not st.session_state.flashcard_revealed
            st.rerun()
    with nav3:
        if st.button("Next ➡️", key="fc_next", use_container_width=True, disabled=(idx >= len(cards) - 1)):
            st.session_state.flashcard_index = idx + 1
            st.session_state.flashcard_revealed = False
            st.rerun()

    st.download_button(
        label="📥 Export Flashcards (JSON)",
        data=json.dumps(cards, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="flashcards.json",
        mime="application/json",
    )


def render_quiz_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders an interactive multiple-choice quiz with answer checking, scoring, and explanations."""
    c1, c2, c3 = st.columns([2.5, 1, 1])
    with c1:
        st.markdown("#### 🧠 Practice Quiz")
        st.caption(f"Test your understanding in **{language}** with instant feedback.")
    with c2:
        num_q = st.number_input(
            "Questions",
            min_value=3,
            max_value=12,
            value=5,
            step=1,
            label_visibility="collapsed",
        )
    with c3:
        gen_clicked = st.button("Generate Quiz", key="btn_gen_quiz", type="primary", use_container_width=True)

    if not context:
        st.info("Add at least one source in the sidebar to generate a quiz.")
        return

    if gen_clicked:
        with st.spinner(f"Generating {int(num_q)}-question quiz in {language}..."):
            questions, err = generate_quiz(api_key, model_name, context, language, num_questions=int(num_q))
        if err:
            st.error(err)
        else:
            st.session_state.quiz_data = questions
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = False
            st.toast("Quiz generated.", icon="🧠")

    questions = st.session_state.quiz_data
    if not questions:
        st.info("Click **Generate Quiz** to create a grounded multiple-choice quiz.")
        return

    for q_idx, q in enumerate(questions):
        options = q.get("options") or []
        if not options:
            continue
        q_label = f"Q{q_idx + 1}. {q.get('question', '')}"
        st.markdown(f'<div class="quiz-card"><strong>{q_label}</strong></div>', unsafe_allow_html=True)

        prev_choice = st.session_state.quiz_answers.get(q_idx)
        default_idx = options.index(prev_choice) if prev_choice in options else 0

        selected = st.radio(
            f"Select an answer for Q{q_idx + 1}:",
            options=options,
            index=default_idx,
            key=f"quiz_q_{q_idx}",
            label_visibility="collapsed",
        )
        st.session_state.quiz_answers[q_idx] = selected

        if st.session_state.quiz_submitted:
            correct_idx = int(q.get("correct_index", 0))
            correct_idx = max(0, min(correct_idx, len(options) - 1))
            correct_option = options[correct_idx]
            explanation = q.get("explanation", "")

            if selected == correct_option:
                st.success(f"Correct! {explanation}")
            else:
                st.error(f"Incorrect. Correct answer: **{correct_option}**. {explanation}")

    col_sub, col_reset = st.columns([1, 1])
    with col_sub:
        if st.button("✅ Check Answers & Score", key="btn_submit_quiz", type="primary", use_container_width=True):
            st.session_state.quiz_submitted = True
            st.rerun()
    with col_reset:
        if st.button("🔄 Reset Quiz", key="btn_reset_quiz", use_container_width=True):
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = False
            st.rerun()

    if st.session_state.quiz_submitted:
        score = 0
        for q_idx, q in enumerate(questions):
            options = q.get("options") or []
            if options:
                c_idx = max(0, min(int(q.get("correct_index", 0)), len(options) - 1))
                if st.session_state.quiz_answers.get(q_idx) == options[c_idx]:
                    score += 1
        st.metric("Quiz Score", f"{score} / {len(questions)}")


def render_charts_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders interactive Plotly charts from extracted data or qualitative theme weights."""
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.markdown("#### 📊 Graphs & Source Charts")
        st.caption(f"Extracts quantitative metrics or core concept weights in **{language}**.")
    with col_b:
        gen_clicked = st.button("Generate Chart", key="btn_gen_chart", type="primary", use_container_width=True)

    if not context:
        st.info("Add at least one source in the sidebar to generate a chart.")
        return

    if gen_clicked:
        with st.spinner(f"Analyzing data and building chart in {language}..."):
            spec, err = generate_chart_spec(api_key, model_name, context, language)
        if err:
            st.error(err)
        else:
            st.session_state.chart_data = spec
            st.toast("Chart generated.", icon="📊")

    spec = st.session_state.chart_data
    if not spec:
        st.info("Click **Generate Chart** to visualize metrics, comparisons, or key source themes.")
        return

    if spec.get("is_qualitative_estimate"):
        st.info(
            "Your sources appear largely qualitative or conceptual, so this chart shows relative topic/theme weight "
            "estimated from source emphasis rather than raw measured statistics."
        )

    fig = render_plotly_chart(spec)
    st.plotly_chart(fig, use_container_width=True)

    if spec.get("insight_note"):
        st.markdown(f"**Insight:** {spec['insight_note']}")

    with st.expander("View Extracted Chart Data"):
        st.dataframe(pd.DataFrame(spec.get("points", [])), use_container_width=True)


def render_video_tab(api_key: str, model_name: str, language: str, context: str) -> None:
    """Renders a scene-by-scene explainer video script/storyboard with spoken voiceover MP4 & MP3."""
    c1, c2, c3 = st.columns([2.5, 1, 1])
    with c1:
        st.markdown("#### 🎬 Video Overview & Voiceover Narration")
        st.caption(
            f"Generates a voiced MP4 video, narration audio track, and storyboard in **{language}**."
        )
    with c2:
        scenes_count = st.number_input(
            "Scenes",
            min_value=3,
            max_value=8,
            value=5,
            step=1,
            label_visibility="collapsed",
        )
    with c3:
        gen_clicked = st.button("Generate Video", key="btn_gen_video", type="primary", use_container_width=True)

    if not context:
        st.info("Add at least one source in the sidebar to generate a voiced video overview.")
        return

    if gen_clicked:
        with st.spinner(f"Writing {int(scenes_count)}-scene video storyboard in {language}..."):
            storyboard, err = generate_video_storyboard(
                api_key, model_name, context, language, num_scenes=int(scenes_count)
            )

        if err:
            st.error(err)
        else:
            st.session_state.video_data = storyboard
            st.session_state.mp4_bytes = None
            st.session_state.audio_mp3_bytes = None
            st.session_state.media_notice = ""

            with st.spinner("Synthesizing voiceover speech and rendering MP4 video..."):
                mp4_bytes, mp3_bytes, notice = render_voiced_video_and_audio(storyboard, language)
            st.session_state.mp4_bytes = mp4_bytes
            st.session_state.audio_mp3_bytes = mp3_bytes
            st.session_state.media_notice = notice
            st.toast("Voiced video overview ready.", icon="🎬")

    storyboard = st.session_state.video_data
    if not storyboard:
        st.info("Click **Generate Video** to create a voiced MP4 slideshow, narration audio, and script.")
        return

    st.subheader(storyboard.get("video_title", "Explainer Video"))
    st.caption(
        f"Audience: {storyboard.get('target_audience', 'Learners')} • "
        f"Estimated Runtime: ~{storyboard.get('total_estimated_seconds', 60)}s"
    )

    if st.session_state.media_notice:
        st.caption(st.session_state.media_notice)

    if st.session_state.mp4_bytes:
        st.video(st.session_state.mp4_bytes)
        st.download_button(
            label="📥 Download Voiced Video (MP4)",
            data=st.session_state.mp4_bytes,
            file_name="voiced_explainer_video.mp4",
            mime="video/mp4",
        )

    if st.session_state.audio_mp3_bytes:
        st.markdown("**🔊 Voiceover Audio Track**")
        st.audio(st.session_state.audio_mp3_bytes, format="audio/mp3")
        st.download_button(
            label="📥 Download Voiceover Audio (MP3)",
            data=st.session_state.audio_mp3_bytes,
            file_name="voiceover_narration.mp3",
            mime="audio/mpeg",
        )

    script_md = format_storyboard_markdown(storyboard)
    st.download_button(
        label="📄 Download Full Script & Storyboard (.md)",
        data=script_md.encode("utf-8"),
        file_name="video_storyboard.md",
        mime="text/markdown",
    )

    st.markdown("---")
    for scene in storyboard.get("scenes", []):
        s_num = scene.get("scene_number", "")
        s_head = scene.get("heading", "")
        s_dur = scene.get("duration_seconds", "")
        with st.expander(f"Scene {s_num}: {s_head} (~{s_dur}s)", expanded=(s_num == 1)):
            if scene.get("visual_description"):
                st.markdown(f"**Visual Direction:** {scene['visual_description']}")
            if scene.get("on_screen_points"):
                st.markdown("**On-Screen Slide Bullets:**")
                for pt in scene["on_screen_points"]:
                    st.markdown(f"- {pt}")
            if scene.get("narration"):
                st.markdown(f"**Narration / Voiceover:** {scene['narration']}")


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()

    api_key, selected_model, output_language = render_sidebar()

    st.markdown(
        f'<div class="studio-header"><div class="studio-title">📚 {APP_TITLE}</div>'
        f'<div class="studio-subtitle">Grounded Q&amp;A, summaries, flashcards, quizzes, charts, and voiced video storyboards • '
        f'Model: <strong>{selected_model}</strong> • Language: <strong>{output_language}</strong></div></div>',
        unsafe_allow_html=True,
    )

    sources: List[StudySource] = st.session_state.sources
    context = build_grounded_context(sources) if sources else ""

    m1, m2, m3 = st.columns(3)
    m1.metric("Active Sources", len(sources))
    m2.metric("Total Source Words", f"{sum(s.word_count for s in sources):,}")
    m3.metric("Output Language", output_language)

    tab_chat, tab_summary, tab_cards, tab_quiz, tab_charts, tab_video = st.tabs(
        [
            "💬 Chat & Q&A",
            "📝 Summary",
            "🃏 Flashcards",
            "🧠 Quiz",
            "📊 Graphs & Charts",
            "🎬 Video",
        ]
    )

    with tab_chat:
        render_chat_tab(api_key, selected_model, output_language, context)
    with tab_summary:
        render_summary_tab(api_key, selected_model, output_language, context)
    with tab_cards:
        render_flashcards_tab(api_key, selected_model, output_language, context)
    with tab_quiz:
        render_quiz_tab(api_key, selected_model, output_language, context)
    with tab_charts:
        render_charts_tab(api_key, selected_model, output_language, context)
    with tab_video:
        render_video_tab(api_key, selected_model, output_language, context)


if __name__ == "__main__":
    main()
