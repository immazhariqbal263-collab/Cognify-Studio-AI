# Cognify Studio AI — Gemini Study Workspace

A modular, NotebookLM-inspired study and research web application built with **Streamlit** and the official **Google GenAI SDK (`google-genai`)**. Add documents, YouTube links, and articles, ask grounded questions, switch output languages dynamically, and generate summaries, flashcards, quizzes, interactive charts, and video storyboards/slideshows.

## Features

- **Multi-Source Ingestion:**
  - Upload **PDF** (`.pdf`), **Text** (`.txt`), **Markdown** (`.md`), **CSV / Excel** (`.csv`, `.xlsx`, `.xls`), and **Word** (`.docx`) files.
  - Add **YouTube** video links to extract available transcripts/captions (with clear fallback guidance if captions are disabled).
  - Add **Website / Article URLs** to extract clean readable text.
  - Manage sources in the sidebar with word/character counts, individual removal, or full reset.
- **Dynamic Output Language Switching:**
  - Generate outputs in **English**, **Urdu / اردو**, **Spanish / Español**, **Arabic / العربية**, **French / Français**, **German / Deutsch**, **Hindi / हिन्दी**, or any **Custom** language.
- **NotebookLM-Style Studio Workspace:**
  - **Chat & Q&A:** Grounded answers referencing your added sources.
  - **Summary:** Executive summary, key takeaways, core concepts, and bulleted highlights.
  - **Flashcards:** Interactive study cards with category/difficulty tags, answer reveal, previous/next navigation, and JSON export.
  - **Quiz:** Interactive multiple-choice practice quiz with instant answer checking, explanations, and score tracking.
  - **Graphs & Charts:** Interactive Plotly charts built from extracted numbers/metrics—or structured theme/concept weights when sources are qualitative.
  - **Video:** Scene-by-scene explainer video script & storyboard (visual direction, slide points, narration) with Markdown export and slideshow MP4 generation when video encoding dependencies are available.

## Model Selection & Free-Tier Note

The app defaults to `gemini-2.5-flash` and lets you switch to `gemini-2.5-flash-lite` or `gemini-2.5-pro` in the sidebar, with automatic fallback to `gemini-2.5-flash` if another model is unavailable or hits a rate limit.

Because Gemini model availability, rate limits, and free-tier quotas in Google AI Studio can evolve over time, check the official **Google AI Studio / Gemini API documentation** for the latest active model IDs and free-tier limits before deploying.

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
