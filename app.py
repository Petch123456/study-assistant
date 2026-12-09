"""
AI Study Assistant & Quiz Generator (v5 - CoT Quiz & Responsible AI Edition)
- PDF -> text (per page) -> chunking -> embedding -> cosine-similarity retrieval (RAG)
- LLM: Gemini (google-genai SDK)
- Features: Summary, Chat Q&A (RAG on/off & Custom Prompting), Quiz Generation (Zero-shot, Few-shot, Role-based, Chain-of-Thought, Custom Prompt), Auto-grading
- Responsible AI: Hallucination disclaimers, Data privacy notice, Security & Copyright guidelines
- Design: Modern Responsive UI (Desktop, Tablet, Mobile) with CSS Grid/Flexbox & Glassmorphism
"""
import html
import json
import os
import re
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

# ---------------------------------------------------------------- Configuration
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"   # Multilingual, supports Thai & English
MAX_SUMMARY_CHARS = 150_000
DEFAULT_CHUNK, DEFAULT_OVERLAP = 1000, 200

# ---------------------------------------------------------------- Page Setup & Custom CSS
st.set_page_config(
    page_title="AI Study Assistant & Quiz Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

CSS = """
<style>
/* Import Thai & English Modern Fonts */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Prompt:wght@300;400;500;600;700&display=swap');

:root {
    --primary: #4F46E5;
    --primary-gradient: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
    --primary-soft: rgba(79, 70, 229, 0.08);
    --bg-card: #FFFFFF;
    --border-color: #E2E8F0;
    --text-main: #0F172A;
    --text-muted: #64748B;
    --radius-lg: 18px;
    --radius-md: 12px;
    --shadow-sm: 0 2px 8px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 10px 25px -5px rgba(79, 70, 229, 0.12);
}

/* Base Typography & Layout */
html, body, .stApp, .stMarkdown, p, li, label, button, input, textarea, h1, h2, h3, h4, h5, h6 {
    font-family: 'Prompt', 'Plus Jakarta Sans', -apple-system, sans-serif !important;
    color: var(--text-main);
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Responsive Hero Section */
.hero-container {
    background: var(--primary-gradient);
    border-radius: var(--radius-lg);
    padding: 32px 36px;
    margin-bottom: 24px;
    color: #FFFFFF;
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}

.hero-container::after {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 300px;
    height: 300px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 50%;
    pointer-events: none;
}

.hero-container h1 {
    color: #FFFFFF !important;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0 0 8px 0;
    line-height: 1.2;
    letter-spacing: -0.02em;
}

.hero-container p {
    color: rgba(255, 255, 255, 0.92) !important;
    margin: 0;
    font-size: 1.08rem;
    font-weight: 400;
}

.hero-container.compact {
    padding: 18px 24px;
    margin-bottom: 20px;
}

.hero-container.compact h1 {
    font-size: 1.5rem;
    margin: 0;
}

/* Responsive Feature Cards (Landing Page) */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 18px;
    margin-bottom: 24px;
}

.fcard {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 24px;
    height: 100%;
    box-shadow: var(--shadow-sm);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}

.fcard:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-md);
    border-color: #C7D2FE;
}

.fcard .ico {
    font-size: 2.2rem;
    margin-bottom: 12px;
    display: inline-block;
}

.fcard h4 {
    margin: 0 0 8px 0;
    color: var(--text-main);
    font-size: 1.2rem;
    font-weight: 600;
}

.fcard p {
    margin: 0;
    color: var(--text-muted);
    font-size: 0.95rem;
    line-height: 1.5;
}

/* Document Chip Badges */
.chip-group {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 20px;
}

.chip {
    display: inline-flex;
    align-items: center;
    background: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.88rem;
    font-weight: 600;
}

/* Button & Input Enhancements */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: var(--radius-md) !important;
    font-weight: 600 !important;
    padding: 0.65rem 1.4rem !important;
    transition: all 0.2s ease !important;
    border: none !important;
}

.stButton > button[kind="primary"] {
    background: var(--primary-gradient) !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.3) !important;
}

.stButton > button[kind="primary"]:hover {
    opacity: 0.95;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.4) !important;
}

/* Custom Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 2px solid #F1F5F9;
    padding-bottom: 4px;
    overflow-x: auto;
    white-space: nowrap;
}

.stTabs [data-baseweb="tab"] {
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
}

.stTabs [aria-selected="true"] {
    color: var(--primary) !important;
    background: #EEF2FF !important;
}

/* Card Containers */
div[data-testid="stForm"], div[data-testid="stContainer"] {
    border-radius: var(--radius-lg);
}

/* ==========================================
   Responsive Design Media Queries (Mobile/Tablet)
   ========================================== */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-top: 0.8rem;
    }
    
    .hero-container {
        padding: 20px 22px;
        border-radius: var(--radius-md);
        margin-bottom: 16px;
    }
    
    .hero-container h1 {
        font-size: 1.5rem;
    }
    
    .hero-container p {
        font-size: 0.95rem;
    }
    
    .feature-grid {
        grid-template-columns: 1fr;
        gap: 12px;
    }
    
    .fcard {
        padding: 16px;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-size: 0.9rem !important;
        padding: 8px 12px !important;
    }
    
    .chip {
        font-size: 0.8rem;
        padding: 4px 10px;
    }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- Gemini Client & Error Handler
@st.cache_resource
def get_client():
    key = None
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    key = key or os.environ.get("GEMINI_API_KEY")
    if not key:
        st.error("🔑 ไม่พบ GEMINI_API_KEY (โปรดตั้งค่าใน .streamlit/secrets.toml หรือ Environment Variable)")
        st.stop()
    return genai.Client(api_key=key)


def explain_error(e: Exception) -> str:
    msg = str(e)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "⏳ โควตาการใช้งานชั่วคราวเต็มแล้ว โปรดรอประมาณ 1 นาทีแล้วลองใหม่อีกครั้ง"
    if "404" in msg or "NOT_FOUND" in msg:
        return "🔧 ไม่พบโมเดลที่ระบุ โปรดตรวจสอบค่า LLM_MODEL หรือ EMBED_MODEL ที่ต้นไฟล์"
    if any(s in msg for s in ("API key", "API_KEY", "401", "403", "PERMISSION_DENIED")):
        return "🔑 GEMINI_API_KEY ไม่ถูกต้องหรือไม่มีสิทธิ์การใช้งาน โปรดตรวจสอบอีกครั้ง"
    return "❗ เกิดข้อผิดพลาดระบบ โปรดลองอีกครั้ง หรือตรวจสอบรายละเอียดข้อผิดพลาด"


@contextmanager
def guard():
    """Context manager to display friendly error UI instead of full backtrace."""
    try:
        yield
    except Exception as e:  # noqa: BLE001
        st.error(explain_error(e))
        with st.expander("🔍 รายละเอียดข้อผิดพลาดทางเทคนิค"):
            st.code(str(e)[:1500])


# ---------------------------------------------------------------- RAG Engine Functions
def extract_pages(file) -> list[dict]:
    reader = PdfReader(file)
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        text = (p.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def chunk_pages(pages: list[dict], size: int, overlap: int) -> list[dict]:
    chunks, step = [], max(size - overlap, 1)
    for p in pages:
        t = p["text"]
        for start in range(0, len(t), step):
            piece = t[start:start + size].strip()
            if len(piece) > 30:
                chunks.append({"page": p["page"], "text": piece})
            if start + size >= len(t):
                break
    return chunks


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    client = get_client()
    vecs = []
    for i in range(0, len(texts), 100):
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 100],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vecs.extend(e.values for e in res.embeddings)
    arr = np.array(vecs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def retrieve(query: str, k: int) -> list[dict]:
    q = embed_texts([query], "RETRIEVAL_QUERY")[0]
    scores = st.session_state.vectors @ q
    top = np.argsort(-scores)[:k]
    return [{**st.session_state.chunks[i], "score": float(scores[i])} for i in top]


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[หน้า {c['page']}]\n{c['text']}" for c in chunks)


def llm(prompt: str, json_mode: bool = False, temperature: float = 0.3) -> str:
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    res = get_client().models.generate_content(model=LLM_MODEL, contents=prompt, config=cfg)
    return res.text or ""


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- Prompts & Prompt Engineering Rules
SYSTEM_RULES = (
    "ตอบเป็นภาษาไทยอย่างกระชับและเข้าใจง่าย (คำศัพท์เทคนิคคงไว้เป็นภาษาอังกฤษได้) "
    "ใช้ข้อมูลจากเนื้อหาเอกสารที่ให้ไว้เท่านั้น ห้ามสันนิษฐานหรือเพิ่มข้อมูลนอกเหนือจากในเอกสาร"
)

QUIZ_FORMAT = """ตอบเป็น JSON array เท่านั้น แต่ละวัตถุใน array มีรูปแบบดังนี้:
{"type": "mcq" | "tf" | "short",
 "question": "ข้อความคำถาม",
 "choices": ["ตัวเลือก A", "ตัวเลือก B", "ตัวเลือก C", "ตัวเลือก D"],
 "answer": "A|B|C|D" (สำหรับ mcq), "true|false" (สำหรับ tf), "ข้อความเฉลยคำตอบ" (สำหรับ short),
 "explanation": "คำอธิบายเหตุผลสั้นๆ จากเนื้อหาเอกสาร",
 "page": เลขหน้าที่อ้างอิง}"""

FEW_SHOT = """ตัวอย่างข้อสอบคุณภาพสูง:
[{"type":"mcq","question":"ข้อใดคือหน้าที่หลักของ Activation Function?","choices":["เพิ่มความไม่เป็นเชิงเส้นให้โครงข่าย","ลดขนาดข้อมูล","เก็บน้ำหนักโมเดล","แบ่งข้อมูลเป็นชุด"],"answer":"A","explanation":"Activation Function ช่วยให้โครงข่ายประสาทเรียนรู้ความสัมพันธ์แบบไม่เป็นเชิงเส้นได้","page":3},
 {"type":"tf","question":"Overfitting คือภาวะที่โมเดลทำงานได้ดีบนข้อมูล Train แต่ประสิทธิภาพลดลงบนข้อมูลใหม่","answer":"true","explanation":"เป็นไปตามนิยามทางสถิติและ Machine Learning ใน Slide","page":5}]"""

SUMMARY_MODES = {
    "📋 สรุปเป็นหัวข้อหลัก-ย่อย": "สรุปเป็นหัวข้อหลักและหัวข้อย่อยแบบ Bullet Points พร้อมระบุเลขหน้าที่อ้างอิงท้ายหัวข้อ เช่น (หน้า 3)",
    "⚡ สรุปสั้นกระชับ (5 บรรทัด)": "สรุปใจความสำคัญที่สุดของเอกสารไม่เกิน 5 บรรทัด",
    "🔑 ตารางคำศัพท์สำคัญ & นิยาม": "สกัดคำศัพท์สำคัญพร้อมนิยามกระชับเป็นตาราง Markdown พร้อมระบุเลขหน้าที่อ้างอิง",
}


def build_quiz_prompt(style: str, context: str, n_mcq: int, n_tf: int, n_short: int, difficulty: str, custom_prompt_text: str = "") -> str:
    task = (
        f"สร้างชุดข้อสอบ: ปรนัย {n_mcq} ข้อ, ถูก/ผิด {n_tf} ข้อ, อัตนัยสั้น {n_short} ข้อ "
        f"ระดับความยาก: {difficulty}\n"
        "คำถามและตัวเลือกต้องสามารถอ้างอิงคำตอบได้จากเนื้อหาที่กำหนดเท่านั้น ตัวเลือกลวงต้องสมเหตุสมผล"
    )
    
    # Custom Prompt Mode
    if style == "Custom Prompt" and custom_prompt_text.strip():
        return f"{custom_prompt_text.strip()}\n\n{task}\n\n{QUIZ_FORMAT}\n\n=== เนื้อหาอ้างอิง ===\n{context}"

    body = f"{task}\n\n{QUIZ_FORMAT}\n\n=== เนื้อหาอ้างอิง ===\n{context}"
    if style == "Zero-shot":
        return body
    if style == "Few-shot":
        return f"{task}\n\n{QUIZ_FORMAT}\n\n{FEW_SHOT}\n\n=== เนื้อหาอ้างอิง ===\n{context}"
    if style == "Chain-of-Thought":
        cot = (
            "โปรดคิดและวิเคราะห์เนื้อหาอย่างเป็นลำดับขั้นตอน (Step-by-step reasoning) "
            "เพื่อดึงประเด็นสำคัญและจุดที่มักเข้าใจผิด นำมาสร้างคำถาม ตัวเลือกลวง และคำอธิบายเฉลยที่รัดกุม\n"
        )
        return f"{cot}{SYSTEM_RULES}\n\n{body}"
    
    # Role-based (Default)
    role = (
        "คุณคืออาจารย์มหาวิทยาลัยผู้เชี่ยวชาญการสร้างข้อสอบประเมินผล "
        "เน้นการวัดความเข้าใจเชิงลึกมากกว่าความจำ และออกแบบตัวเลือกลวงอย่างรัดกุม\n"
    )
    return role + SYSTEM_RULES + "\n\n" + body


def build_qa_prompt(prompt_style: str, query: str, context: str, use_rag: bool, custom_instruction: str = "") -> str:
    extra = f"คำสั่งพิเศษ: {custom_instruction.strip()}\n" if custom_instruction.strip() else ""

    if not use_rag:
        return f"{extra}ตอบคำถามต่อไปนี้เป็นภาษาไทยอย่างกระชับและชัดเจน\n\nคำถาม: {query}"
    
    base_ctx = f"=== เนื้อหาอ้างอิงจากชีทเรียน ===\n{context}\n\nคำถาม: {query}"
    
    if prompt_style == "Zero-shot":
        return f"{extra}{SYSTEM_RULES}\nตอบคำถามจากเนื้อหาอ้างอิงเท่านั้น และระบุเลขหน้าที่อ้างอิง\n\n{base_ctx}"
    elif prompt_style == "Few-shot":
        example = (
            "ตัวอย่างรูปแบบการตอบ:\n"
            "คำถาม: Activation Function คืออะไร?\n"
            "คำตอบ: Activation Function คือฟังก์ชันทางคณิตศาสตร์ที่เพิ่มความไม่เป็นเชิงเส้นให้โครงข่ายประสาท (อ้างอิง: หน้า 3)\n\n"
        )
        return f"{extra}{SYSTEM_RULES}\n{example}ตอบคำถามตามรูปแบบตัวอย่างข้างต้น:\n\n{base_ctx}"
    elif prompt_style == "Role-based":
        role = "คุณคืออาจารย์ผู้เชี่ยวชาญที่ใจดี คอยอธิบายทฤษฎียากๆ ให้เป็นเรื่องง่าย และยกตัวอย่างเปรียบเทียบในชีวิตประจำวัน\n"
        return f"{extra}{role}{SYSTEM_RULES}\n\n{base_ctx}"
    elif prompt_style == "Chain-of-Thought":
        cot = "โปรดแสดงขั้นตอนการวิเคราะห์และเหตุผลทีละข้อ (Step-by-step reasoning) ก่อนสรุปคำตอบสุดท้าย\n"
        return f"{extra}{SYSTEM_RULES}\n{cot}\n\n{base_ctx}"
    elif prompt_style == "Custom Prompt" and custom_instruction.strip():
        return f"{custom_instruction.strip()}\n\n{SYSTEM_RULES}\n\n{base_ctx}"
    
    return f"{extra}{SYSTEM_RULES}\n\n{base_ctx}"


# ---------------------------------------------------------------- Quiz Helpers & Markdown Generators
TYPE_LABEL = {"mcq": "ปรนัย (4 ตัวเลือก)", "tf": "ถูก / ผิด", "short": "อัตนัยตอบสั้น"}


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "ถูก", "1", "yes")


def mcq_correct_text(item) -> str:
    letter = str(item.get("answer", "")).strip().upper()[:1]
    choices = item.get("choices", [])
    idx = "ABCD".find(letter)
    return f"{letter}. {choices[idx]}" if 0 <= idx < len(choices) else letter


def grade_item(item, ans):
    """Return tuple (is_correct, correct_text). is_correct is None for short answers."""
    t = item.get("type")
    if t == "mcq":
        letter = str(item.get("answer", "")).strip().upper()[:1]
        return (bool(ans) and ans[0] == letter), mcq_correct_text(item)
    if t == "tf":
        correct = is_true(item.get("answer"))
        ok = bool(ans) and ((ans == "ถูก") == correct)
        return ok, "ถูก" if correct else "ผิด"
    return None, str(item.get("answer", ""))


def quiz_to_markdown(quiz, with_answers: bool) -> str:
    lines = ["# 📝 ชุดข้อสอบประเมินความรู้", ""]
    for i, it in enumerate(quiz, 1):
        lines.append(f"**ข้อที่ {i}. [{TYPE_LABEL.get(it.get('type'), '')}]** {it.get('question', '')}")
        if it.get("type") == "mcq":
            for j, c in enumerate(it.get("choices", [])[:4]):
                lines.append(f"   - {'ABCD'[j]}. {c}")
        lines.append("")
    if with_answers:
        lines += ["---", "# 🔑 เฉลยและคำอธิบาย", ""]
        for i, it in enumerate(quiz, 1):
            _, correct = grade_item(it, None)
            lines.append(f"**ข้อที่ {i}:** คำตอบที่ถูกต้องคือ `{correct}`\n*คำอธิบาย:* {it.get('explanation', '')} *(อ้างอิง: หน้า {it.get('page', '-')})*\n")
    return "\n".join(lines)


# ---------------------------------------------------------------- State Management Helpers
def build_index(pages, chunk_size, overlap):
    chunks = chunk_pages(pages, chunk_size, overlap)
    if not chunks:
        raise ValueError("ไม่พบข้อความในไฟล์ PDF (ไฟล์อาจเป็นภาพสแกนที่ต้องผ่านระบบ OCR)")
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    st.session_state.update(
        pages=pages, chunks=chunks, vectors=vectors, cfg_chunk=chunk_size, cfg_overlap=overlap
    )


def clear_quiz_widgets():
    for k in list(st.session_state.keys()):
        if re.fullmatch(r"q\d+", k):
            st.session_state.pop(k, None)


def reset_outputs():
    for k in ("quiz", "summary", "graded"):
        st.session_state.pop(k, None)
    st.session_state.chat = []
    clear_quiz_widgets()


def clear_document():
    for k in ("pages", "chunks", "vectors", "filename"):
        st.session_state.pop(k, None)
    reset_outputs()


def submit_quiz():
    st.session_state.graded = True


def retake_quiz():
    st.session_state.graded = False
    clear_quiz_widgets()


def clear_chat():
    st.session_state.chat = []


def render_hero(compact: bool = False):
    sub = "" if compact else "<p>อัปโหลดชีทเรียน PDF เพื่อสร้างสรุป ถาม-ตอบ อัจฉริยะ และข้อสอบประเมินผลพร้อมเฉลย</p>"
    st.markdown(
        f'<div class="hero-container {"compact" if compact else ""}">'
        f'<h1>📚 AI Study Assistant & Quiz Generator</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


# ================================================================ LANDING PAGE (No document uploaded)
if "chunks" not in st.session_state:
    render_hero()

    st.markdown(
        """
        <div class="feature-grid">
            <div class="fcard">
                <div class="ico">📝</div>
                <h4>สรุปเนื้อหาอัจฉริยะ</h4>
                <p>เลือกสรุปได้หลากหลายรูปแบบ ทั้งหัวข้อหลัก-ย่อย สรุปกระชับ หรือตารางศัพท์สำคัญ พร้อมระบุเลขหน้าอ้างอิง</p>
            </div>
            <div class="fcard">
                <div class="ico">💬</div>
                <h4>ระบบถาม-ตอบ (RAG)</h4>
                <p>ค้นหาและตอบคำถามจากชีทเรียนของคุณอย่างแม่นยำ พร้อมแสดงแหล่งที่มาของข้อความอ้างอิง</p>
            </div>
            <div class="fcard">
                <div class="ico">🧪</div>
                <h4>สร้างและทำข้อสอบ</h4>
                <p>สร้างข้อสอบปรนัย ถูก/ผิด และอัตนัย พร้อมโหมดทดสอบและตรวจคะแนนอัตโนมัติทันที</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    _, mid, _ = st.columns([0.1, 0.8, 0.1]) if st.session_state.get("is_mobile") else st.columns([1, 2.2, 1])
    with mid:
        with st.container(border=True):
            st.markdown("### 🚀 เริ่มต้นใช้งาน")
            st.caption("① อัปโหลดไฟล์ PDF  ➔  ② ประมวลผล RAG Index  ➔  ③ เริ่มเรียนรู้และสร้างข้อสอบ")
            up = st.file_uploader("ลากไฟล์ PDF มาวาง หรือกดเลือกไฟล์", type=["pdf"])
            st.caption("🔒 ข้อมูลของคุณปลอดภัย ประมวลผลเฉพาะเพื่อการศึกษาในเซสชันนี้เท่านั้น")
            go = st.button("✨ เริ่มประมวลผลชีทเรียน", type="primary", use_container_width=True, disabled=up is None)

        loaded = False
        if go and up is not None:
            with guard():
                with st.status("กำลังสกัดเนื้อหาและสร้าง Vector Index...", expanded=True) as status:
                    st.write("📖 สกัดข้อความจาก PDF...")
                    pages = extract_pages(up)
                    if not pages:
                        raise ValueError("อ่านข้อความจาก PDF ไม่ได้ (ไฟล์อาจเป็นภาพสแกน)")
                    st.write(f"✂️ แบ่ง Chunk และสร้าง Embedding สำหรับ {len(pages)} หน้า...")
                    build_index(pages, DEFAULT_CHUNK, DEFAULT_OVERLAP)
                    status.update(label="พร้อมใช้งานแล้ว 🎉", state="complete")
                st.session_state.filename = up.name
                reset_outputs()
                st.session_state.just_loaded = True
                loaded = True
        if loaded:
            st.rerun()
    st.stop()

# ================================================================ MAIN WORKSPACE (Document loaded)
render_hero(compact=True)
if st.session_state.pop("just_loaded", False):
    st.toast("ประมวลผลเอกสารสำเร็จ พร้อมใช้งาน!", icon="🎉")

name = st.session_state.get("filename", "document.pdf")
st.markdown(
    f'<div class="chip-group">'
    f'<span class="chip">📄 {html.escape(name)}</span>'
    f'<span class="chip">📖 {len(st.session_state.pages)} หน้า</span>'
    f'<span class="chip">🧩 {len(st.session_state.chunks)} Chunks</span>'
    f'</div>',
    unsafe_allow_html=True,
)

# ---- Sidebar Controls
reprocess = False
with st.sidebar:
    st.markdown("### 📄 เอกสารที่ใช้งานอยู่")
    st.write(f"**{name}**")
    st.caption(f"จำนวน {len(st.session_state.pages)} หน้า • {len(st.session_state.chunks)} Vector Chunks")
    st.button("🔄 เปลี่ยนเอกสารใหม่", use_container_width=True, on_click=clear_document)

    st.markdown("---")
    with st.expander("⚙️ ตั้งค่า RAG & Chunking"):
        top_k = st.slider("จำนวน Chunks ที่ดึงมาอ้างอิง (Top-k)", 2, 10, 5)
        cs = st.select_slider("ขนาด Chunk Size (ตัวอักษร)", [300, 600, 1000, 1500], value=st.session_state.cfg_chunk)
        ov = st.select_slider("ขนาด Overlap", [0, 100, 200], value=st.session_state.cfg_overlap)
        if st.button("ประมวลผล Index ใหม่", use_container_width=True):
            reprocess = True

    st.markdown("---")
    with st.expander("🛡️ Responsible AI & ข้อจำกัดระบบ", expanded=True):
        st.markdown("""
        ### ⚠️ ความเสี่ยงและข้อควรระวังในการใช้งาน AI
        
        #### 1. AI Hallucination
        AI อาจสร้างคำตอบที่ไม่ถูกต้องหรือไม่มีอยู่ในเอกสาร
        - ใช้ RAG เพื่อค้นหาข้อมูลจากเอกสารจริง
        - แสดงแหล่งอ้างอิงและเลขหน้าเมื่อมีข้อมูลรองรับ
        - ผู้ใช้ควรตรวจสอบคำตอบกับเอกสารต้นฉบับ
        
        #### 2. Data Privacy
        ข้อมูลในเอกสารจะถูกส่งไปประมวลผลผ่าน Gemini API
        - หลีกเลี่ยงการอัปโหลดข้อมูลส่วนบุคคลหรือข้อมูลลับ
        - ใช้เอกสารที่ไม่มีข้อมูลอ่อนไหวในการทดลอง
        - แจ้งผู้ใช้เกี่ยวกับการส่งข้อมูลไปยังบริการภายนอก
        
        #### 3. Security
        ระบบใช้ API Key เพื่อเชื่อมต่อกับ Gemini API
        - จัดเก็บ API Key ใน secrets.toml หรือ Environment Variables
        - ไม่เผยแพร่ API Key ลงใน Source Code สาธารณะ
        - จำกัดประเภทไฟล์และตรวจสอบข้อผิดพลาดจากการอัปโหลด
        
        #### 4. Copyright
        เอกสารที่นำมาใช้อาจมีข้อจำกัดด้านลิขสิทธิ์
        - ใช้เอกสารที่เป็นเจ้าของหรือได้รับอนุญาต
        - อ้างอิงแหล่งที่มาของเอกสาร
        
        ---
        
        ### ℹ️ ข้อจำกัดของระบบ
        - คุณภาพคำตอบขึ้นอยู่กับความถูกต้องของเอกสาร
        - RAG อาจค้นหาข้อมูลที่เกี่ยวข้องได้ไม่ครบถ้วน
        - AI อาจสร้างคำตอบหรือข้อสอบที่คลาดเคลื่อน
        - เมื่อปิด RAG ระบบจะไม่ส่งเนื้อหาเอกสารให้ AI
        
        **คำแนะนำ:** ควรตรวจสอบคำตอบ เฉลย และข้อสอบกับเอกสารต้นฉบับก่อนนำไปใช้งานเสมอ
        """)

    st.markdown("---")
    st.caption(f"🤖 LLM Engine: `{LLM_MODEL}`")
    st.caption(f"🔮 Embedding Model: `{EMBED_MODEL}`")
    st.caption("💡 ข้อแนะนำ: ตรวจสอบเนื้อหาอ้างอิงกับชีทเรียนต้นฉบับเสมอ")

if reprocess:
    redone = False
    with guard():
        with st.spinner("กำลังสร้าง Index ใหม่..."):
            build_index(st.session_state.pages, cs, ov)
        redone = True
    if redone:
        st.toast("อัปเดต Index เรียบร้อย", icon="✅")
        st.rerun()

# Workspace Main Navigation Tabs
tab_sum, tab_qa, tab_quiz, tab_take = st.tabs([
    "📝 สรุปเนื้อหา",
    "💬 ถาม-ตอบ (RAG & Prompting)",
    "🧪 ออกแบบข้อสอบ",
    "✍️ ทำข้อสอบ & ตรวจผล"
])

# ---------------------------------------------------------------- TAB 1: สรุปเนื้อหา
with tab_sum:
    st.markdown("#### 📝 สรุปเนื้อหาชีทเรียน")
    st.caption("เลือกรูปแบบสรุปที่ต้องการ AI จะประมวลผลจากเนื้อหาทั้งหมดในเอกสาร")
    
    options = list(SUMMARY_MODES)
    mode = st.segmented_control("รูปแบบการสรุป", options, default=options[0], label_visibility="collapsed") or options[0]
    
    if st.button("✨ เริ่มสร้างสรุปเนื้อหา", type="primary"):
        with guard():
            full = "\n\n".join(
                f"[หน้า {p['page']}]\n{p['text']}" for p in st.session_state.pages
            )[:MAX_SUMMARY_CHARS]
            with st.spinner("กำลังเรียบเรียงสรุปเนื้อหา..."):
                text = llm(f"{SYSTEM_RULES}\n\n{SUMMARY_MODES[mode]}\n\n=== เนื้อหาเอกสาร ===\n{full}")
            st.session_state.summary = {"mode": mode, "text": text}

    s = st.session_state.get("summary")
    if s:
        st.markdown(f"### ผลการสรุป: {s['mode']}")
        with st.container(border=True):
            st.markdown(s["text"])
        st.download_button("⬇️ ดาวน์โหลดสรุป (.md)", s["text"], file_name="summary.md")

# ---------------------------------------------------------------- TAB 2: ถาม-ตอบ (RAG & Custom Prompting)
with tab_qa:
    h1, h2 = st.columns([3, 1.2])
    h1.markdown("#### 💬 ถาม-ตอบและทดลอง Prompt Engineering")
    use_rag = h2.toggle("เปิดใช้งาน RAG (อิงเนื้อหาในชีท)", value=True)

    qa_col1, qa_col2 = st.columns([1, 1])
    with qa_col1:
        qa_style = st.selectbox(
            "🎯 สไตล์ Prompt Engineering ",
            ["Zero-shot", "Few-shot", "Role-based", "Chain-of-Thought", "Custom Prompt"],
            index=0
        )
    with qa_col2:
        custom_qa_instruction = st.text_input(
            "✍️ คำสั่งพิเศษ / Custom Instruction",
            placeholder="เช่น 'ตอบเป็นภาษาอังกฤษ', 'สรุปเป็นตาราง', 'อธิบายแบบง่ายๆ'"
        )

    chat = st.session_state.setdefault("chat", [])
    if not chat:
        st.info("💡 ลองเลือก Quick Prompt หรือพิมพ์คำถามร่วมกับ Custom Instruction ด้านบนได้เลย")
    
    for m in chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                st.caption(f"🔎 ตอบโดยใช้ RAG (สไตล์: {m.get('style', 'Standard')})" if m.get("rag") else "⚡ ตอบโดยไม่ใช้ RAG")
                if m.get("sources"):
                    with st.expander("🔍 ดูข้อความและเลขหน้าที่อ้างอิง"):
                        for h in m["sources"]:
                            st.markdown(f"**หน้า {h['page']}** (ค่าความเหมือน: `{h['score']:.3f}`)")
                            st.caption(h["text"])

    with st.form("qa_form", clear_on_submit=True):
        q = st.text_input("พิมพ์คำถามของคุณที่นี่...", placeholder="พิมพ์คำถามแล้วกด Enter หรือปุ่มส่ง...", label_visibility="collapsed")
        sent = st.form_submit_button("ส่งคำถาม 📨", use_container_width=True)
    
    if chat:
        st.button("🗑️ ล้างประวัติการสนทนา", on_click=clear_chat)

    if sent and q.strip():
        done = False
        with guard():
            with st.spinner("กำลังค้นหาข้อมูลและเรียบเรียงคำตอบ..."):
                hits = retrieve(q, top_k) if use_rag else []
                prompt = build_qa_prompt(qa_style, q, format_context(hits) if use_rag else "", use_rag, custom_qa_instruction)
                ans = llm(prompt)
            chat.append({"role": "user", "content": q})
            chat.append({"role": "assistant", "content": ans, "sources": hits, "rag": use_rag, "style": qa_style})
            done = True
        if done:
            st.rerun()

# ---------------------------------------------------------------- TAB 3: ออกแบบข้อสอบ
with tab_quiz:
    st.markdown("#### 🧪 ตั้งค่าและสร้างชุดข้อสอบ")
    st.caption("กำหนดจำนวนข้อ ระดับความยาก และรูปแบบ Prompt ในการสร้างข้อสอบ")
    
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    n_mcq = c1.number_input("ปรนัย (ข้อ)", 0, 15, 5)
    n_tf = c2.number_input("ถูก/ผิด (ข้อ)", 0, 10, 3)
    n_short = c3.number_input("อัตนัยสั้น (ข้อ)", 0, 5, 2)
    difficulty = c4.selectbox("ระดับความยาก", ["ง่าย", "ปานกลาง", "ยาก"], index=1)
    
    topic = st.text_input("เจาะจงหัวข้อที่ต้องการเน้น (ไม่บังคับ)", placeholder="เช่น Neural Networks")

    with st.expander("⚙️ เลือกสไตล์ Prompt"):
        style = st.radio("Prompt Style", ["Zero-shot", "Few-shot", "Role-based", "Chain-of-Thought", "Custom Prompt"], index=2, horizontal=True)
        custom_quiz_input = ""
        if style == "Custom Prompt":
            custom_quiz_input = st.text_area(
                "✍️ กำหนด Prompt / คำสั่งออกข้อสอบเองอย่างอิสระ",
                placeholder="เช่น 'จงออกข้อสอบที่เน้นการคำนวณสูตร Weighted Sum และออกตัวเลือกลวงจากจุดที่มักเข้าใจผิด...'",
                height=100
            )

    if st.button("✨ สร้างชุดข้อสอบทันที", type="primary", use_container_width=True):
        with guard():
            if topic.strip():
                ctx_chunks = retrieve(topic, max(top_k, 8))
            else:
                n = len(st.session_state.chunks)
                idx = np.linspace(0, n - 1, min(12, n)).astype(int)
                ctx_chunks = [st.session_state.chunks[i] for i in idx]
            
            prompt = build_quiz_prompt(style, format_context(ctx_chunks), n_mcq, n_tf, n_short, difficulty, custom_quiz_input)
            with st.spinner("กำลังสร้างข้อสอบจากเนื้อหาชีทเรียน..."):
                raw = llm(prompt, json_mode=True, temperature=0.7)
            
            quiz = parse_json(raw)
            st.session_state.setdefault("json_log", []).append({"style": style, "valid": isinstance(quiz, list)})
            
            if isinstance(quiz, list) and quiz:
                st.session_state.quiz = quiz
                st.session_state.quiz_style = style
                st.session_state.graded = False
                clear_quiz_widgets()
            else:
                st.error("โมเดลส่งคืนรูปแบบ JSON ไม่ถูกต้อง โปรดกดลองใหม่อีกครั้ง")
                st.code(raw[:1500])

    qz = st.session_state.get("quiz")
    if qz:
        st.success(f"✅ สร้างข้อสอบสำเร็จจำนวน {len(qz)} ข้อ (สไตล์ Prompt: {st.session_state.get('quiz_style', '-')})")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ ดาวน์โหลดข้อสอบ (ไม่มีเฉลย)", quiz_to_markdown(qz, False), file_name="quiz.md", use_container_width=True)
        d2.download_button("⬇️ ดาวน์โหลดข้อสอบ + เฉลยละเอียด", quiz_to_markdown(qz, True), file_name="quiz_with_answers.md", use_container_width=True)

    if st.session_state.get("json_log"):
        with st.expander("📊 ตารางสถิติความถูกต้องของรูปแบบ JSON (JSON Valid Rate)"):
            df = pd.DataFrame(st.session_state.json_log)
            st.dataframe(df.groupby("style")["valid"].agg(["mean", "count"]))

# ---------------------------------------------------------------- TAB 4: ทำข้อสอบ & ตรวจผล
with tab_take:
    quiz = st.session_state.get("quiz")
    if not quiz:
        st.info("ยังไม่มีชุดข้อสอบในระบบ โปรดสร้างชุดข้อสอบที่แท็บ “🧪 ออกแบบข้อสอบ” ก่อน")
    else:
        graded = st.session_state.get("graded", False)

        results = {}
        if graded:
            for i, item in enumerate(quiz):
                results[i] = grade_item(item, st.session_state.get(f"q{i}"))
            auto = [r for r in results.values() if r[0] is not None]
            score = sum(1 for r in auto if r[0])
            m1, m2 = st.columns([1, 3])
            m1.metric("สรุปคะแนน (ปรนัย & ถูก/ผิด)", f"{score} / {len(auto)}")
            m2.progress(score / len(auto) if auto else 0.0)
        else:
            answered = sum(1 for i in range(len(quiz)) if st.session_state.get(f"q{i}") not in (None, ""))
            st.progress(answered / len(quiz), text=f"ตอบแล้ว {answered} / {len(quiz)} ข้อ")

        for i, item in enumerate(quiz):
            t, key = item.get("type"), f"q{i}"
            with st.container(border=True):
                st.markdown(f'<span class="chip">ข้อที่ {i + 1} • {TYPE_LABEL.get(t, "")}</span>', unsafe_allow_html=True)
                st.markdown(f"**{item.get('question', '')}**")
                
                if t == "mcq":
                    labels = [f"{'ABCD'[j]}. {c}" for j, c in enumerate(item.get("choices", [])[:4])]
                    st.radio("เลือกคำตอบ", labels, index=None, key=key, disabled=graded, label_visibility="collapsed")
                elif t == "tf":
                    st.radio("เลือกคำตอบ", ["ถูก", "ผิด"], index=None, key=key, disabled=graded, label_visibility="collapsed")
                else:
                    st.text_area("คำตอบของคุณ", key=key, disabled=graded, label_visibility="collapsed",
                                 placeholder="พิมพ์คำตอบสั้นๆ ของคุณที่นี่...")

                if graded:
                    ok, correct = results[i]
                    expl = item.get("explanation", "")
                    if ok is True:
                        st.success(f"✅ ถูกต้อง — {expl}")
                    elif ok is False:
                        st.error(f"❌ คำตอบที่ถูกต้องคือ: {correct}\n\nคำอธิบาย: {expl}")
                    else:
                        st.info(f"📝 เฉลยแนะนำ: {correct}\n\nคำอธิบาย: {expl}")
                    st.caption(f"📍 อ้างอิงจากชีทเรียน: หน้า {item.get('page', '-')}")

        if graded:
            st.button("🔁 ทำใหม่อีกครั้ง (Reset)", use_container_width=True, on_click=retake_quiz)
        else:
            st.button("📨 ส่งคำตอบและตรวจคะแนน", type="primary", use_container_width=True, on_click=submit_quiz)
