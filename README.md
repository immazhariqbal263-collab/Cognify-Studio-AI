# 🧠 Cognify Studio AI — Multimodal NotebookLM Alternative

**Cognify Studio AI** is an open-source, AI-powered research and learning workspace inspired by Google's NotebookLM. Built with **Streamlit** and powered by **Google AI Studio (Gemini 2.5 Flash)**, it transforms static PDFs and notes into interactive audio podcasts, visual mind-maps, infographics, flashcards, video storyboards, and quizzes.

## ✨ Key Features

- **📚 Multi-Source Knowledge Base:** Upload multiple PDFs or paste raw text/articles.
- **💬 Grounded AI Research Chat:** Ask questions in English or Urdu and get answers strictly grounded in your uploaded sources, plus one-click *Executive Summaries* and *ELI5 (Explain Like I'm 5)* modes.
- **🎧 AI Audio Podcast Generator:** Converts your documents into a lively two-host dialogue with playable and downloadable **MP3 audio**.
- **📊 Graphs & Infographics:** Generates interactive **Mermaid.js Mind-Maps** and **Plotly Data Infographics**.
- **🗂️ Smart Flashcards:** Active-recall Q&A cards with flip-to-reveal answers.
- **🎬 Video Script & Visual Storyboard:** Scene-by-scene narration scripts paired with AI visual generation prompts.
- **🎯 Socratic Mastery Quiz:** Auto-generated multiple-choice tests with instant explanations.

## 🚀 Quick Deployment on Streamlit Cloud

1. **Fork or Upload** this repository (`app.py`, `requirements.txt`, `README.md`) to your **GitHub** account.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **"New app"**, select your repository, and set the main file path to `app.py`.
4. Click **Deploy!**
5. Once live, enter your free API key from [Google AI Studio](https://aistudio.google.com/) in the app's sidebar.

## 🛠️ Local Installation

```bash
git clone [https://github.com/your-username/cognify-studio-ai.git](https://github.com/your-username/cognify-studio-ai.git)
cd cognify-studio-ai
pip install -r requirements.txt
streamlit run app.py
