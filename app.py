import json
import re
from io import BytesIO
from google import genai
from gtts import gTTS
from gtts.lang import tts_langs
import pandas as pd
import plotly.express as px
from pypdf import PdfReader
import streamlit as st
import streamlit.components.v1 as components

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Cognify Studio AI | Multimodal Workspace",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# NotebookLM-style output languages mapped to gTTS language codes where supported
LANGUAGE_OPTIONS = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Hindi": "hi",
    "Arabic": "ar",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-CN",
    "Turkish": "tr",
    "Russian": "ru",
    "Dutch": "nl",
}

SUPPORTED_TTS_LANGS = tts_langs()

# --- CUSTOM MODERN UI/UX CSS ---
st.markdown(
    """
<style>
    /* Main Background & Fonts */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Custom Header Card */
    .hero-box {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1rem;
    }

    /* Flashcard Styling */
    .flashcard {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid #38bdf8;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 15px rgba(56, 189, 248, 0.15);
    }
    .flashcard-q {
        color: #38bdf8;
        font-weight: 700;
        font-size: 1.1rem;
        margin-bottom: 8px;
    }

    /* Storyboard Card */
    .scene-card {
        background: rgba(30, 41, 59, 0.7);
        border-left: 4px solid #c084fc;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(255, 255, 255, 0.03);
        padding: 8px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #cbd5e1;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6 !important;
        color: white !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# --- SESSION STATE INITIALIZATION ---
defaults = {
    "source_text": "",
    "chat_history": [],
    "podcast_script": "",
    "podcast_audio": None,
    "flashcards": [],
    "mermaid_code": "",
    "infographic_data": None,
    "video_storyboard": [],
    "quiz_data": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --- HELPER FUNCTIONS ---
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def generate_ai_response(api_key: str, prompt: str) -> str:
    client = get_gemini_client(api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def extract_json(text: str):
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return json.loads(text.strip())


def resolve_tts_lang(selected_language: str) -> str:
    code = LANGUAGE_OPTIONS.get(selected_language, "en")
    if code in SUPPORTED_TTS_LANGS:
        return code
    base_code = code.split("-")[0]
    return base_code if base_code in SUPPORTED_TTS_LANGS else "en"


def text_to_audio_bytes(text: str, selected_language: str) -> BytesIO:
    clean_text = re.sub(r"[*#`]", "", text)
    tts_lang = resolve_tts_lang(selected_language)
    tts = gTTS(text=clean_text, lang=tts_lang, slow=False)
    fp = BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp


def render_mermaid(code: str):
    html_code = f"""
    <div class="mermaid" style="background: #1e293b; padding: 20px; border-radius: 12px; text-align: center;">
        {code}
    </div>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
    </script>
    """
    components.html(html_code, height=450, scrolling=True)


# --- SIDEBAR: API KEY, LANGUAGE & SOURCES ---
with st.sidebar:
    st.markdown("## ⚙️ Studio Configuration")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    api_key_input = st.text_input(
        "🔑 Google AI Studio API Key",
        value=secret_key,
        type="password",
        placeholder="AIzaSy...",
        help="Get your API key from Google AI Studio (aistudio.google.com).",
    )
    api_key = api_key_input.strip()

    output_language = st.selectbox(
        "🌐 Output Language",
        options=list(LANGUAGE_OPTIONS.keys()),
        index=0,
        help="Choose the language for AI responses, podcasts, flashcards, storyboards, and quizzes.",
    )

    st.divider()
    st.markdown("## 📚 Knowledge Sources")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    pasted_text = st.text_area(
        "Or Paste Notes / Article Text",
        height=150,
        placeholder="Paste your research notes, lecture text, or article here...",
    )

    if st.button(
        "🚀 Load & Process Sources",
        use_container_width=True,
        type="primary",
    ):
        combined_text = ""
        if uploaded_files:
            for file in uploaded_files:
                if file.name.lower().endswith(".pdf"):
                    reader = PdfReader(file)
                    for page in reader.pages:
                        combined_text += (page.extract_text() or "") + "\n"
                else:
                    combined_text += file.read().decode("utf-8", errors="ignore") + "\n"
        if pasted_text.strip():
            combined_text += "\n" + pasted_text.strip()

        if combined_text.strip():
            st.session_state.source_text = combined_text[:35000]
            st.success(
                f"Loaded {len(st.session_state.source_text):,} characters into Studio."
            )
        else:
            st.warning("Please upload a file or paste some text first.")

    if st.session_state.source_text:
        st.info(
            f"Active Context: **{len(st.session_state.source_text):,} chars**"
        )
        if st.button("🗑️ Clear Workspace", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# --- MAIN HEADER ---
st.markdown(
    """
<div class="hero-box">
    <div class="hero-title">🧠 Cognify Studio AI</div>
    <div class="hero-subtitle">Next-Gen Multimodal Notebook • Audio Podcasts • Mind-Maps & Infographics • Video Storyboards • Smart Flashcards</div>
</div>
""",
    unsafe_allow_html=True,
)

if not api_key:
    st.warning(
        "Enter your **Google AI Studio API Key** in the sidebar (or set `GEMINI_API_KEY` in Streamlit Secrets) to get started."
    )
    st.stop()

if not st.session_state.source_text:
    st.info(
        "Upload a **PDF/TXT file** or paste text in the sidebar, then click **Load & Process Sources**."
    )
    st.stop()

st.caption(f"Current output language: **{output_language}**")

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💬 AI Research Chat",
    "🎧 Audio Podcast",
    "📊 Graphs & Infographics",
    "🗂️ Flashcards",
    "🎬 Video Storyboard",
    "🎯 Socratic Quiz & ELI5",
])

# ==========================================
# TAB 1: AI RESEARCH CHAT & BRIEFING
# ==========================================
with tab1:
    col1, col2 = st.columns([2, 1])

    with col2:
        st.markdown("### ⚡ Quick Actions")
        if st.button("📝 Generate Executive Summary", use_container_width=True):
            with st.spinner("Summarizing sources..."):
                prompt = (
                    f"Write all output in {output_language}. "
                    f"Create a structured, bulleted executive summary with key takeaways from the following source text:\n\n"
                    f"{st.session_state.source_text}"
                )
                summary = generate_ai_response(api_key, prompt)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": summary}
                )
                st.rerun()

        if st.button(
            "👶 Explain Like I'm 5 (ELI5)", use_container_width=True
        ):
            with st.spinner("Simplifying concepts..."):
                prompt = (
                    f"Write all output in {output_language}. "
                    f"Explain the core concepts of this text in super simple, engaging language as if explaining to a curious beginner, using everyday analogies:\n\n"
                    f"{st.session_state.source_text}"
                )
                eli5 = generate_ai_response(api_key, prompt)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": eli5}
                )
                st.rerun()

    with col1:
        st.markdown("### 💬 Chat with Your Knowledge Base")
        chat_container = st.container(height=420)
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        user_q = st.chat_input(
            f"Ask anything about your documents (responses in {output_language})..."
        )
        if user_q:
            st.session_state.chat_history.append(
                {"role": "user", "content": user_q}
            )
            with st.spinner("Analyzing sources..."):
                prompt = (
                    f"You are an expert research assistant like NotebookLM. Answer the user's question accurately "
                    f"based ONLY on the provided source material. Write your entire response in {output_language}.\n\n"
                    f"Source Material:\n{st.session_state.source_text}\n\n"
                    f"User Question: {user_q}"
                )
                ans = generate_ai_response(api_key, prompt)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": ans}
                )
            st.rerun()

# ==========================================
# TAB 2: AUDIO PODCAST GENERATOR
# ==========================================
with tab2:
    st.markdown("### 🎧 AI Deep-Dive Audio Overview (Podcast Style)")
    st.write(
        f"Turn your sources into a two-host discussion in **{output_language}** with downloadable MP3 audio."
    )

    col_p1, col_p2 = st.columns([1, 2])
    with col_p1:
        tone = st.selectbox(
            "Podcast Style",
            [
                "Engaging & Conversational",
                "Academic Deep-Dive",
                "Fast-Paced News Brief",
            ],
        )
        if st.button(
            "🎙️ Generate Audio Podcast",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Writing script & synthesizing voice..."):
                prompt = (
                    f"Write an engaging, natural 2-minute podcast dialogue in {output_language} between two hosts, "
                    f"Alex and Maya, discussing the key insights from the text below. Style: {tone}. "
                    f"Keep it lively, clear, and insightful. Do not use stage directions like [laughs].\n\n"
                    f"Text:\n{st.session_state.source_text[:15000]}"
                )
                script = generate_ai_response(api_key, prompt)
                st.session_state.podcast_script = script
                st.session_state.podcast_audio = text_to_audio_bytes(
                    script, output_language
                )

    with col_p2:
        if st.session_state.podcast_audio:
            st.success("Podcast ready. Play or download below:")
            st.audio(st.session_state.podcast_audio, format="audio/mp3")
            st.download_button(
                label="⬇️ Download MP3 Podcast",
                data=st.session_state.podcast_audio,
                file_name="cognify_podcast.mp3",
                mime="audio/mp3",
            )
            with st.expander("📜 View Full Podcast Transcript", expanded=True):
                st.markdown(st.session_state.podcast_script)

# ==========================================
# TAB 3: GRAPHS, MIND-MAPS & INFOGRAPHICS
# ==========================================
with tab3:
    st.markdown("### 📊 Visual Mind-Maps & Data Infographics")
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        st.markdown("#### 🕸️ Interactive Concept Mind-Map")
        if st.button("Generate Mind-Map", use_container_width=True):
            with st.spinner("Building visual knowledge graph..."):
                prompt = (
                    f"Create a Mermaid.js flowchart (graph TD) representing the main concepts and their relationships "
                    f"from the text below. Label nodes in {output_language}. Return ONLY valid Mermaid code inside "
                    f"```mermaid ... ``` block, with simple node labels and no quotes or parentheses inside node text.\n\n"
                    f"Text:\n{st.session_state.source_text[:15000]}"
                )
                res = generate_ai_response(api_key, prompt)
                match = re.search(r"```mermaid\s*(.*?)\s*```", res, re.DOTALL)
                code = match.group(1) if match else res
                st.session_state.mermaid_code = code

        if st.session_state.mermaid_code:
            render_mermaid(st.session_state.mermaid_code)

    with g_col2:
        st.markdown("#### 📈 Key Metrics & Topic Weight Infographic")
        if st.button("Generate Data Infographic", use_container_width=True):
            with st.spinner("Extracting data points for infographic..."):
                prompt = (
                    f"Analyze the text and extract 5 to 6 key themes, components, or quantitative metrics with an "
                    f"estimated importance or percentage score (summing around 100). Write the 'Topic' labels in "
                    f"{output_language}. Return ONLY a JSON list inside ```json ... ``` like:\n"
                    f'[{{"Topic": "Concept A", "Score": 35}}, {{"Topic": "Concept B", "Score": 25}}]\n\n'
                    f"Text:\n{st.session_state.source_text[:15000]}"
                )
                res = generate_ai_response(api_key, prompt)
                try:
                    st.session_state.infographic_data = extract_json(res)
                except Exception:
                    st.error(
                        "Could not parse chart data. Please click Generate again."
                    )

        if st.session_state.infographic_data:
            df = pd.DataFrame(st.session_state.infographic_data)
            fig = px.bar(
                df,
                x="Score",
                y="Topic",
                orientation="h",
                color="Score",
                color_continuous_scale="Viridis",
                title="Key Concepts & Importance Breakdown",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#f8fafc",
            )
            st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 4: SMART FLASHCARDS
# ==========================================
with tab4:
    st.markdown("### 🗂️ AI Study Flashcards")
    num_cards = st.slider("Number of Flashcards", 4, 12, 6)
    if st.button("✨ Generate Flashcards", type="primary"):
        with st.spinner("Creating active-recall flashcards..."):
            prompt = (
                f"Generate {num_cards} high-yield study flashcards (Question & Answer) in {output_language} "
                f"from the text below. Return ONLY a JSON list inside ```json ... ``` format:\n"
                f'[{{"question": "...", "answer": "..."}}]\n\n'
                f"Text:\n{st.session_state.source_text[:15000]}"
            )
            res = generate_ai_response(api_key, prompt)
            try:
                st.session_state.flashcards = extract_json(res)
            except Exception:
                st.error("Failed to generate flashcards. Try again.")

    if st.session_state.flashcards:
        cols = st.columns(2)
        for idx, card in enumerate(st.session_state.flashcards):
            with cols[idx % 2]:
                st.markdown(
                    f"""
                <div class="flashcard">
                    <div class="flashcard-q">Q{idx+1}: {card['question']}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
                with st.expander("👁️ Reveal Answer"):
                    st.write(card["answer"])

# ==========================================
# TAB 5: VIDEO SCRIPT & VISUAL STORYBOARD
# ==========================================
with tab5:
    st.markdown("### 🎬 AI Video Explainer & Visual Storyboard")
    st.write(
        f"Generate a scene-by-scene explainer script and visual prompts in **{output_language}**."
    )

    if st.button("🎥 Generate Video Storyboard", type="primary"):
        with st.spinner("Directing scenes & writing narration..."):
            prompt = (
                f"Create a 5-scene explainer video storyboard in {output_language} based on the text below. "
                f"For each scene provide: scene_number, title, visual_prompt (for AI video/image generation), "
                f"and voiceover_script. Return ONLY a JSON list inside ```json ... ```:\n"
                f'[{{"scene_number": 1, "title": "...", "visual_prompt": "...", "voiceover_script": "..."}}]\n\n'
                f"Text:\n{st.session_state.source_text[:15000]}"
            )
            res = generate_ai_response(api_key, prompt)
            try:
                st.session_state.video_storyboard = extract_json(res)
            except Exception:
                st.error("Error generating storyboard. Please try again.")

    if st.session_state.video_storyboard:
        for scene in st.session_state.video_storyboard:
            st.markdown(
                f"""
            <div class="scene-card">
                <h4>🎞️ Scene {scene['scene_number']}: {scene['title']}</h4>
                <p><strong>🎨 Visual / B-Roll Prompt:</strong> <em>{scene['visual_prompt']}</em></p>
                <p><strong>🎙️ Voiceover Script:</strong> {scene['voiceover_script']}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

# ==========================================
# TAB 6: INTERACTIVE QUIZ MODE
# ==========================================
with tab6:
    st.markdown("### 🎯 Socratic AI Mastery Quiz")
    if st.button("🧠 Generate Practice Quiz", type="primary"):
        with st.spinner("Preparing assessment questions..."):
            prompt = (
                f"Create 5 multiple-choice questions (MCQs) in {output_language} to test deep understanding "
                f"of the text below. Return ONLY a JSON list inside ```json ... ```:\n"
                f'[{{"question": "...", "options": ["A", "B", "C", "D"], "correct_answer": "Exact text of correct option", "explanation": "..."}}]\n\n'
                f"Text:\n{st.session_state.source_text[:15000]}"
            )
            res = generate_ai_response(api_key, prompt)
            try:
                st.session_state.quiz_data = extract_json(res)
            except Exception:
                st.error("Could not generate quiz. Please try again.")

    if st.session_state.quiz_data:
        for i, q in enumerate(st.session_state.quiz_data):
            st.markdown(f"**{i+1}. {q['question']}**")
            choice = st.radio(
                "Select an answer:",
                q["options"],
                key=f"quiz_{i}",
                index=None,
            )
            if choice:
                if choice == q["correct_answer"]:
                    st.success(f"✅ Correct! {q['explanation']}")
                else:
                    st.error(
                        f"❌ Incorrect. Correct answer: **{q['correct_answer']}** — {q['explanation']}"
                    )
            st.divider()
