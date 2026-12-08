# Cognify Studio AI — Gemini Study Workspace

A modular, NotebookLM-inspired study and research web application built with **Streamlit** and the official **Google GenAI SDK (`google-genai`)**.

## Voiced Video & Audio Overview

The **Video** tab generates scene-by-scene narration scripts in your chosen output language, synthesizes spoken voiceover audio via `gTTS`, matches slide durations to the narration length, and muxes the slide video and voiceover track into a playable/downloadable **MP4 video** alongside a standalone **MP3 audio** player/download.

## Model Selection & Free-Tier Note

Defaults to `gemini-3.8-flash`, with options for `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-carbon`, `gemini-4-neon`, a **Custom model ID** field, and a **Check Available Models** button in the sidebar that queries `client.models.list()` for your API key. Check Google AI Studio for current model availability and free-tier quotas.

## Setup & Deployment

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
