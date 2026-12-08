import json
import re
from io import BytesIO
from google import genai
from gtts import gTTS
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
    .flashcard-a {
        color: #e2e8f0;
        font-size: 0.98rem;
        border-top: 1px dashed rgba(255,255,255,0.15);
        padding-top: 8px;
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
if "source_text" not in st.session_state:
    st.session_state.source_text = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "podcast_script" not in st.session_state:
    st.session_state.podcast_script = ""
if "podcast_audio" not in st.session_state:
    st.session_state.podcast_audio = None
if "flashcards" not in st.session_state:
    st.session_state.flashcards = []
if "mermaid_code" not in st.session_state:
    st.session_state.mermaid_code = ""
if "infographic_data" not in st.session_state:
    st.session_state.infographic_data = None
if "video_storyboard" not in st.session_state:
    st.session_state.video_storyboard = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = []


# --- HELPER FUNCTIONS ---
def get_gemini_client(api_key):
    return genai.Client(api_key=api_key)


def generate_ai_response(api_key, prompt):
    client = get_gemini_client(api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def extract_json(text):
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return json.loads(text.strip())


def text_to_audio_bytes(text):
    clean_text = re.sub(r"[*#`]", "", text)
    tts = gTTS(text=clean_text, lang="en", slow=False)
    fp = BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp


def render_mermaid(code):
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


# --- SIDEBAR: API KEY & SOURCES ---
with st.sidebar:
    st.markdown("## ⚙️ Studio Configuration")
    api_key = st.text_input(
        "🔑 Google AI Studio API Key",
        type="password",
        placeholder="AIzaSy...",
        help="Get your free API key from aistudio.google.com",
    )

    st.divider()
    st.markdown("## 📚 Knowledge Sources")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
    )
    pasted_text = st.text_area(
        "Or Paste Notes / Article Text",
        height=150,
        placeholder="Paste your research notes, lecture text, or article here...",
    )

    if st.button(
        "🚀 Load & Process Sources", use_container_width=True, type="primary"
    ):
        combined_text = ""
        if uploaded_files:
            for file in uploaded_files:
                if file.name.endswith(".pdf"):
                    reader = PdfReader(file)
                    for page in reader.pages:
                        combined_text += (page.extract_text() or "") + "\n"
                else:
                    combined_text += file.read().decode("utf-8") + "\n"
        if pasted_text.strip():
            combined_text += "\n" + pasted_text.strip()

        if combined_text.strip():
            st.session_state.source_text = combined_text[:35000]  # Safe limit
            st.success(
                f"✅ Loaded {len(st.session_state.source_text):,} characters into Studio!"
            )
        else:
            st.warning("⚠️ Please upload a file or paste some text first.")

    if st.session_state.source_text:
        st.info(
            f"📄 Active Context: **{len(st.session_state.source_text):,} chars**"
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
        "👈 براہ کرم بائیں جانب سائیڈ بار میں اپنی **Google AI Studio API Key** درج کریں تاکہ ایپ کام شروع کر سکے۔"
    )
    st.stop()

if not st.session_state.source_text:
    st.info(
        "👈 بائیں جانب سائیڈ بار سے کوئی **PDF فائل اپلوڈ کریں** یا **ٹیکسٹ پیسٹ کر کے 'Load & Process Sources'** پر کلک کریں۔"
    )
    st.stop()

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
                prompt = f"Create a structured, bulleted executive summary with key takeaways from the following source text:\n\n{st.session_state.source_text}"
                summary = generate_ai_response(api_key, prompt)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": summary}
                )

        if st.button(
            "👶 Explain Like I'm 5 (ELI5)", use_container_width=True
        ):
            with st.spinner("Simplifying concepts..."):
                prompt = f"Explain the core concepts of this text in super simple, engaging language as if explaining to a curious beginner, using everyday analogies:\n\n{st.session_state.source_text}"
                eli5 = generate_ai_response(api_key, prompt)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": eli5}
                )

    with col1:
        st.markdown("### 💬 Chat with Your Knowledge Base")
        chat_container = st.container(height=420)
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        user_q = st.chat_input(
            "Ask anything about your documents (English or Urdu)..."
        )
        if user_q:
            st.session_state.chat_history.append(
                {"role": "user", "content": user_q}
            )
            with st.spinner("Analyzing sources..."):
                prompt = f"""You are an expert research assistant like NotebookLM. Answer the user's question accurately based ONLY on the provided source material. Respond in the same language the user asked in.
                
                Source Material:
                {st.session_state.source_text}
                
                User Question: {user_q}"""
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
        "اپنے نوٹس کو دو میزبانوں (Alex اور Maya) کی دلچسپ آڈیو گفتگو میں تبدیل کریں۔"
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
                prompt = f"""Write an engaging, natural 2-minute podcast dialogue between two hosts, Alex and Maya, discussing the key insights from the text below. Style: {tone}. Keep it lively, clear, and insightful. Do not use stage directions like [laughs].
                
                Text:
                {st.session_state.source_text[:15000]}"""
                script = generate_ai_response(api_key, prompt)
                st.session_state.podcast_script = script
                st.session_state.podcast_audio = text_to_audio_bytes(script)

    with col_p2:
        if st.session_state.podcast_audio:
            st.success("🔊 Podcast Ready! Press play below:")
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
                prompt = f"""Create a Mermaid.js mindmap or flowchart (graph TD) representing the main concepts and their relationships from the text below. Return ONLY valid Mermaid code inside ```mermaid ... ``` block, with simple node labels (no special characters like quotes or parentheses inside node text).
                
                Text:
                {st.session_state.source_text[:15000]}"""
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
                prompt = f"""Analyze the text and extract 5 to 6 key themes, components, or quantitative metrics with an estimated importance or percentage score (summing around 100). Return ONLY a JSON list inside ```json ... ``` like:
                [{{"Topic": "Concept A", "Score": 35}}, {{"Topic": "Concept B", "Score": 25}}]
                
                Text:
                {st.session_state.source_text[:15000]}"""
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
            prompt = f"""Generate {num_cards} high-yield study flashcards (Question & Answer) from the text below. Return ONLY a JSON list inside ```json ... ``` format:
            [{{"question": "...", "answer": "..."}}]
            
            Text:
            {st.session_state.source_text[:15000]}"""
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
        "اپنے مواد سے یوٹیوب ویڈیو یا پریزنٹیشن کے لیے سین بائی سین اسکرپٹ اور ویژول پرامپٹس بنائیں۔"
    )

    if st.button("🎥 Generate Video Storyboard", type="primary"):
        with st.spinner("Directing scenes & writing narration..."):
            prompt = f"""Create a 5-scene explainer video storyboard based on the text below. For each scene provide: scene_number, title, visual_prompt (for AI video/image generation), and voiceover_script. Return ONLY a JSON list inside ```json ... ```:
            [{{"scene_number": 1, "title": "...", "visual_prompt": "...", "voiceover_script": "..."}}]
            
            Text:
            {st.session_state.source_text[:15000]}"""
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
            prompt = f"""Create 5 multiple-choice questions (MCQs) to test deep understanding of the text below. Return ONLY a JSON list inside ```json ... ```:
            [{{"question": "...", "options": ["A", "B", "C", "D"], "correct_answer": "Exact text of correct option", "explanation": "..."}}]
            
            Text:
            {st.session_state.source_text[:15000]}"""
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
