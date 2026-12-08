# Cognify Studio AI — Gemini Study Workspace

A modular, NotebookLM-inspired study and research web application built with **Streamlit** and the official **Google GenAI SDK (`google-genai`)**. Add documents, YouTube links, and articles, ask grounded questions, switch output languages dynamically, and generate summaries, flashcards, quizzes, interactive charts, and video storyboards/slideshows.

## Features

- **Multi-Source Ingestion:** Upload **PDF**, **TXT**, **Markdown**, **CSV/Excel**, **DOCX**, **YouTube** transcripts, and **Website** articles with word/character counts and source management.
- **Dynamic Output Language Switching:** Generate outputs in **English**, **Urdu / اردو**, **Spanish / Español**, **Arabic / العربية**, **French / Français**, **German / Deutsch**, **Hindi / हिन्दी**, or any **Custom** language.
- **Studio Workspace:** Grounded **Chat & Q&A**, **Summary**, **Flashcards** (with JSON export), **Quiz** (with instant scoring and explanations), **Graphs & Charts** (Plotly charts from extracted metrics or qualitative concept weights), and **Video** (scene-by-scene storyboard, Markdown export, and MP4 slide video).

## Model Selection & Free-Tier Note

Defaults to `gemini-2.5-flash` with UI selection for `gemini-2.5-flash-lite` and `gemini-2.5-pro`, plus automatic fallback to `gemini-2.5-flash`. Check Google AI Studio documentation for current model availability and free-tier quotas.

## Local Setup & Deployment

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
