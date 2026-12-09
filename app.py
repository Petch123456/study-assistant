"""
AI Study Assistant & Quiz Generator  (v2 - redesigned UI)
- PDF -> text (per page) -> chunking -> embedding -> cosine-similarity retrieval (RAG)
- LLM: Gemini (google-genai SDK)
- Features: summary, chat Q&A (RAG on/off), quiz generation (3 prompt styles), quiz mode with grading
"""
import html
import json
import os
import re
from contextlib import contextmanager

import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

# ---------------------------------------------------------------- config
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"   # multilingual, supports Thai
MAX_SUMMARY_CHARS = 150_000
DEFAULT_CHUNK, DEFAULT_OVERLAP = 1000, 200

st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Noto+Sans+Thai:wght@400;500;600;700&display=swap');
:root{
  --bg:#fbfbfd; --tile:#f5f5f7; --surf:#e8e8ed; --surf-hi:#dcdce1;
  --ink:#1d1d1f; --ink2:#6e6e73; --line:#d2d2d7; --line2:#e5e5ea;
  --blue:#006bd6; --blue-ink:#0058b0; --blue-bg:#e8f1fd; --orange:#bf4800;
  --red:#d70015; --red-bg:#fdebec; --green:#1e7a34; --green-bg:#e8f5eb;
  --amber:#9a5200; --amber-bg:#fdf2e6;
  --font:'Noto Sans Thai','Inter',sans-serif; --mono:'JetBrains Mono','Noto Sans Thai',monospace;
}
/* ---------- base ---------- */
html, body, .stApp { background: var(--bg) !important; color: var(--ink); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th { font-family: var(--font) !important; }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], #MainMenu, footer { display: none !important; }
.block-container { max-width: 1240px; padding: 1.5rem 1.5rem 3rem !important; }
.stApp p { line-height: 1.6; }

/* ---------- headline ---------- */
.headline-stack { text-align: center; padding: 1.2rem 0 1.8rem; }
.eyebrow { display: inline-block; color: var(--orange); font-size: .8125rem; font-weight: 600; margin-bottom: .25rem; }
.headline-stack h1 { margin: 0; padding: 0; font-size: clamp(1.75rem, 1.35rem + 1.4vw, 2.35rem); font-weight: 700; line-height: 1.15; color: var(--ink); }
.headline-stack .lede { color: var(--ink2); max-width: 54ch; margin: .6rem auto 0; font-size: clamp(1.05rem, 1rem + .25vw, 1.19rem); line-height: 1.55; }
.doc-status-bar { display: flex; flex-wrap: wrap; justify-content: center; gap: .5rem; margin-top: 1rem; }
.chip { display: inline-flex; align-items: center; gap: .25rem; background: var(--blue-bg); color: var(--blue-ink); border-radius: 9999px; padding: .25rem 1rem; font-size: .8125rem; font-weight: 500; line-height: 1.3; }
.chip.neutral { background: var(--tile); color: var(--ink); }
.chip.mono { font-family: var(--mono); font-size: .75rem; }

/* ---------- tiles ---------- */
div[class*="st-key-tile_"], div[class*="st-key-qcard_"] { background: var(--tile); border-radius: 1.25rem; padding: 1.5rem; gap: .75rem; }
div[class*="st-key-inset_"] { background: var(--bg); border-radius: .75rem; padding: 1rem; }
.tile-title { margin: 0 0 .25rem; font-size: clamp(1.25rem, 1.1rem + .5vw, 1.5rem); font-weight: 700; line-height: 1.25; color: var(--ink); }
.tile-sub { margin: 0 0 .5rem; color: var(--ink2); font-size: .9375rem; }
.tile-head { display: flex; justify-content: space-between; align-items: baseline; gap: .75rem; }
.tile-head h3 { margin: 0; padding: 0; font-size: 1.1rem; font-weight: 600; }
.tile-meta { font-size: .75rem; color: var(--ink2); white-space: nowrap; }
.sec-head h2 { margin: 0 0 .25rem; padding: 0; font-size: 1.1rem; font-weight: 600; color: var(--ink); line-height: 1.35; }
.field-hint { font-size: .75rem; color: var(--ink2); margin: 0; }
.empty-center { text-align: center; padding: 1.5rem 0; color: var(--ink2); }

/* ---------- document card / chunks ---------- */
.doc-item { background: var(--blue-bg); border-radius: .75rem; padding: 1rem; display: grid; gap: .25rem; }
.doc-item-title { font-weight: 600; font-size: .9375rem; color: var(--blue-ink); word-break: break-word; }
.doc-item-meta { font-size: .75rem; color: var(--ink2); }
.source-chunk-card { background: var(--bg); border-radius: .75rem; padding: .5rem 1rem; margin-top: .25rem; font-size: .8125rem; color: var(--ink); }
.source-chunk-head { display: flex; justify-content: space-between; font-weight: 600; font-size: .75rem; color: var(--blue-ink); margin-bottom: .25rem; }

/* ---------- features / kpi ---------- */
.feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .75rem; }
.feature { background: var(--bg); border-radius: .75rem; padding: 1rem; }
.feature .ico { font-size: 1.5rem; }
.feature h4 { margin: .25rem 0 .15rem; font-size: 1rem; font-weight: 600; }
.feature p { margin: 0; color: var(--ink2); font-size: .85rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .75rem; margin-top: .5rem; }
.figure { background: var(--bg); border-radius: 1.25rem; text-align: center; padding: 1.25rem .75rem; }
.figure .label { font-size: .8125rem; color: var(--ink2); font-weight: 500; }
.figure .value { font-size: clamp(1.75rem, 1.4rem + 1vw, 2.25rem); font-weight: 700; letter-spacing: -.03em; line-height: 1.15; margin-block: .25rem; font-variant-numeric: tabular-nums; }
.figure .caption { font-size: .75rem; color: var(--ink2); font-weight: 500; }

/* ---------- progress / banners ---------- */
.progress-label { display: flex; justify-content: space-between; font-size: .75rem; color: var(--ink2); margin: .25rem 0; }
.progress-label b { color: var(--blue-ink); font-family: var(--mono); font-weight: 500; }
.progress-track { width: 100%; height: 10px; border-radius: 9999px; background: var(--surf); overflow: hidden; }
.progress-fill { height: 100%; border-radius: 9999px; background: var(--blue); }
.feedback-banner { border-radius: .75rem; padding: 1rem; display: grid; gap: .25rem; font-size: .9375rem; }
.feedback-banner.ok { background: var(--green-bg); color: var(--green); }
.feedback-banner.bad { background: var(--red-bg); color: var(--red); }
.feedback-banner.info { background: var(--blue-bg); color: var(--blue-ink); }
.feedback-banner.warn { background: var(--amber-bg); color: var(--amber); }
.feedback-banner .cite { font-size: .75rem; opacity: .85; }
.quiz-label { font-size: .75rem; color: var(--ink2); margin: 0; }
.quiz-q { font-weight: 600; font-size: 1.1rem; line-height: 1.45; margin: 0 0 .25rem; }

/* ---------- chat ---------- */
.bubble-row { display: flex; justify-content: flex-end; }
.bubble.user { background: var(--blue); color: #fff; border-radius: 1.25rem; padding: .75rem 1.25rem; max-width: 88%; }
div[class*="st-key-msg_ai_"] { background: var(--bg); border-radius: 1.25rem; padding: 1rem 1.5rem; max-width: 88%; gap: .5rem; }
.badge-rag, .badge-norag { padding: 2px .5rem; border-radius: 9999px; font-weight: 600; font-size: .75rem; }
.badge-rag { background: var(--green-bg); color: var(--green); }
.badge-norag { background: var(--amber-bg); color: var(--amber); }

/* ---------- stats chart / table ---------- */
.bar-row { display: grid; grid-template-columns: 90px 1fr 90px; align-items: center; gap: .75rem; margin: .5rem 0; font-size: .8125rem; }
.bar-track { height: 16px; border-radius: 9999px; background: var(--surf); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 9999px; }
.bar-val { font-family: var(--mono); font-weight: 500; font-size: .75rem; }
.data-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; text-align: left; margin-top: .75rem; }
.data-table th { font-size: .8125rem; font-weight: 500; color: var(--ink2); padding: .5rem 1rem; border-bottom: 1px solid var(--line2); }
.data-table td { padding: .5rem 1rem; border-bottom: 1px solid var(--line2); font-size: .9375rem; }
.data-table tr:last-child td { border-bottom: 0; }
.source-footer { margin: 3rem auto 0; padding-top: 1.5rem; border-top: 1px solid var(--line2); color: var(--ink2); font-size: .8125rem; text-align: center; max-width: 68ch; }

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p { font-size: .8125rem; font-weight: 500; color: var(--ink); }
div[data-baseweb="input"], div[data-baseweb="select"] > div {
  border-radius: 9999px !important; background: var(--bg) !important; border: 1px solid var(--line) !important; min-height: 44px; }
div[data-baseweb="base-input"] { background: transparent !important; }
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within { border-color: var(--blue) !important; box-shadow: 0 0 0 3px var(--blue-bg) !important; }
div[data-baseweb="textarea"] { border-radius: .75rem !important; background: var(--bg) !important; border: 1px solid var(--line) !important; }
div[data-baseweb="textarea"] textarea { background: transparent !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--bg); border: 1px dashed var(--line); border-radius: .75rem; }

/* buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  min-height: 44px; border-radius: 9999px; border: 0; padding: .5rem 1.5rem; font-weight: 500; font-size: .9375rem; box-shadow: none; }
[data-testid^="stBaseButton-primary"] { background: var(--blue) !important; color: #fff !important; }
[data-testid^="stBaseButton-primary"] p { color: #fff !important; }
[data-testid^="stBaseButton-primary"]:hover { background: var(--blue-ink) !important; }
[data-testid^="stBaseButton-secondary"] { background: var(--surf) !important; color: var(--ink) !important; border: 0 !important; }
[data-testid^="stBaseButton-secondary"] p { color: var(--ink) !important; }
[data-testid^="stBaseButton-secondary"]:hover { background: var(--surf-hi) !important; }
.stButton > button:disabled, .stDownloadButton > button:disabled { opacity: .45; }

/* link-style + suggestion chips + action rows */
div[class*="st-key-link_"] button { background: transparent !important; color: var(--blue) !important; min-height: 0; padding: .25rem .25rem; font-size: .8125rem; }
div[class*="st-key-link_"] button p { color: var(--blue) !important; }
div[class*="st-key-row_"] { flex-direction: row !important; flex-wrap: wrap; align-items: center; gap: .5rem; }
div[class*="st-key-row_"] > div { width: auto !important; flex: 0 0 auto; }
div[class*="st-key-row_sugg"] button { background: var(--bg) !important; border: 1px solid var(--line) !important; min-height: 36px; padding: .25rem 1rem; font-size: .8125rem; }
div[class*="st-key-row_sugg"] button:hover { background: var(--blue-bg) !important; border-color: var(--blue-bg) !important; }
div[class*="st-key-row_sugg"] button p { font-size: .8125rem; }
div[class*="st-key-pill_"] { background: var(--bg); border-radius: 9999px; padding: .25rem 1rem; width: fit-content; min-height: 44px; justify-content: center; }

/* segmented tabs (Streamlit >= 1.5x: react-aria DOM) */
[role="tablist"] { background: var(--surf) !important; border-radius: 1.25rem; padding: 4px; gap: 4px; border-bottom: 0 !important; box-shadow: none !important; }
[role="tab"] { flex: 1 1 auto; display: flex; justify-content: center; align-items: center; min-height: 44px; border-radius: 9999px; background: transparent; padding: .25rem 1rem; cursor: pointer; border: 0 !important; }
[role="tab"] p { color: var(--ink) !important; font-size: .9375rem; font-weight: 500; }
[role="tab"]:hover { background: var(--surf-hi); }
[role="tab"][aria-selected="true"] { background: var(--bg) !important; }
[role="tab"][aria-selected="true"] p { color: var(--blue) !important; font-weight: 600; }
[role="tab"] > div:not([data-testid]) { display: none !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
[role="tabpanel"] { padding-top: 1.25rem; }

/* segmented control */
[data-testid="stButtonGroup"] [role="radiogroup"] { background: var(--surf); border-radius: 1.25rem; padding: 4px; gap: 4px; display: flex; flex-wrap: wrap; width: 100%; }
button[data-variant="segmented_control"] { flex: 1 1 auto; min-height: 44px; border-radius: 9999px !important; border: 0 !important; background: transparent !important; box-shadow: none !important; justify-content: center; }
button[data-variant="segmented_control"] p { color: var(--ink) !important; font-size: .9375rem; font-weight: 500; }
button[data-variant="segmented_control"]:hover { background: var(--surf-hi) !important; }
button[data-variant="segmented_control"][aria-checked="true"] { background: var(--bg) !important; }
button[data-variant="segmented_control"][aria-checked="true"] p { color: var(--blue) !important; font-weight: 600; }

/* radio as choice cards */
div[data-testid="stRadio"] div[role="radiogroup"] { gap: .5rem; }
div[data-testid="stRadio"] label[data-baseweb="radio"] { background: var(--bg); border-radius: .75rem; padding: .5rem 1rem; min-height: 44px; width: 100%; align-items: center; margin: 0; }
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { background: var(--blue-bg); }
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) { background: var(--blue-bg); color: var(--blue-ink); font-weight: 500; }

/* expander as link-more */
[data-testid="stExpander"] { border: 0 !important; background: transparent !important; }
[data-testid="stExpander"] details { border: 0 !important; background: transparent !important; }
[data-testid="stExpander"] summary { padding: .25rem 0; color: var(--blue); }
[data-testid="stExpander"] summary p { color: var(--blue); font-size: .8125rem; font-weight: 500; }
[data-testid="stForm"] { border: 0; padding: 0; }
[data-testid="stAlert"] { border-radius: .75rem; }
@media (max-width: 640px) { .block-container { padding: 1rem .5rem 2rem !important; } div[class*="st-key-tile_"] { padding: 1rem; } }

/* ---------- specificity overrides (Streamlit markdown styles) ---------- */
.stApp .headline-stack h1 { font-size: clamp(1.75rem, 1.35rem + 1.4vw, 2.35rem) !important; font-weight: 700 !important; line-height: 1.15 !important; margin: 0 !important; padding: 0 !important; }
.stApp .headline-stack .lede { font-size: clamp(1.05rem, 1rem + .25vw, 1.19rem) !important; color: var(--ink2) !important; margin: .6rem auto 0 !important; }
.stApp .eyebrow { font-size: .8125rem !important; }
.stApp .tile-title { font-size: clamp(1.25rem, 1.1rem + .5vw, 1.5rem) !important; font-weight: 700 !important; line-height: 1.25 !important; margin: 0 0 .25rem !important; padding: 0 !important; }
.stApp .tile-sub { font-size: .9375rem !important; color: var(--ink2) !important; margin: 0 0 .5rem !important; }
.stApp .field-hint { font-size: .75rem !important; color: var(--ink2) !important; margin: 0 !important; }
.stApp .sec-head h2 { font-size: 1.1rem !important; font-weight: 600 !important; line-height: 1.35 !important; margin: 0 0 .25rem !important; padding: 0 !important; }
.stApp .tile-head h3 { font-size: 1.05rem !important; font-weight: 600 !important; margin: 0 !important; padding: 0 !important; }
.stApp .feature h4 { font-size: 1rem !important; font-weight: 600 !important; margin: .25rem 0 .15rem !important; padding: 0 !important; }
.stApp .feature p { font-size: .85rem !important; color: var(--ink2) !important; margin: 0 !important; }
.stApp .quiz-label { font-size: .75rem !important; color: var(--ink2) !important; margin: 0 !important; }
.stApp .quiz-q { font-size: 1.1rem !important; font-weight: 600 !important; line-height: 1.45 !important; margin: 0 0 .25rem !important; }
.stApp .empty-center p { margin: .25rem 0 !important; }
.stApp .doc-item-title { font-size: .9375rem !important; }
.stApp .feedback-banner b, .stApp .feedback-banner span { font-size: .9375rem; }
.stApp .feedback-banner .cite { font-size: .75rem !important; }
.stApp .source-chunk-card { font-size: .8125rem !important; }
.feature-grid { grid-template-columns: repeat(2, 1fr) !important; }
@media (max-width: 640px) { .feature-grid { grid-template-columns: 1fr !important; } }

[data-testid="stButtonGroup"] { width: 100% !important; }
div[data-testid="stElementContainer"]:has(> [data-testid="stButtonGroup"]) { width: 100% !important; }
div:has(> [role="tablist"]) { border-bottom: 0 !important; box-shadow: none !important; }

/* inputs for Streamlit 1.5x+ DOM */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] > div:not([data-testid]) > div {
  border-radius: 9999px !important; background: var(--bg) !important; border: 1px solid var(--line) !important; min-height: 44px; box-shadow: none !important; }
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within, [data-testid="stSelectbox"] > div:not([data-testid]) > div:focus-within {
  border-color: var(--blue) !important; box-shadow: 0 0 0 3px var(--blue-bg) !important; }
[data-testid="stTextInputField"], [data-testid="stNumberInputField"] { background: transparent !important; }
[data-testid="stTextArea"] > div:not([data-testid]), [data-testid="stTextAreaRootElement"] { border-radius: .75rem !important; background: var(--bg) !important; border: 1px solid var(--line) !important; }
[data-testid="stTextArea"] textarea { background: transparent !important; }
[data-testid="stButtonGroup"] [role="radiogroup"] { width: 100% !important; display: flex !important; }
.stApp table.data-table, .stApp .data-table th, .stApp .data-table td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; background: transparent !important; }
.stApp .data-table th, .stApp .data-table td { border-bottom: 1px solid var(--line2) !important; }
.stApp .data-table tr:last-child td { border-bottom: 0 !important; }
.stApp .prompt-label { font-size: .8125rem !important; font-weight: 500; margin: .25rem 0 .25rem !important; }

/* radio as choice cards (Streamlit 1.5x+ DOM) */
[data-testid="stRadioGroup"] { gap: .5rem !important; }
label[data-testid="stRadioOption"] { background: var(--bg); border-radius: .75rem; padding: .5rem 1rem; min-height: 44px; width: 100%; align-items: center; margin: 0 !important; }
label[data-testid="stRadioOption"]:hover { background: var(--blue-bg); }
label[data-testid="stRadioOption"]:has(input:checked) { background: var(--blue-bg); }
label[data-testid="stRadioOption"]:has(input:checked) p { color: var(--blue-ink); font-weight: 500; }

[data-testid="stRadioGroup"] > div { width: 100% !important; }
label[data-testid="stRadioOption"] { display: flex !important; width: 100% !important; box-sizing: border-box; }

[data-testid="stRadio"], [data-testid="stRadioGroup"], div[data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) { width: 100% !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- client / errors
@st.cache_resource
def get_client():
    key = None
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    key = key or os.environ.get("GEMINI_API_KEY")
    if not key:
        st.error("ไม่พบ GEMINI_API_KEY (ใส่ใน .streamlit/secrets.toml หรือ environment variable)")
        st.stop()
    return genai.Client(api_key=key)


def explain_error(e: Exception) -> str:
    msg = str(e)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "⏳ ใช้โควตาฟรีเกินชั่วคราว รอประมาณ 1 นาทีแล้วลองใหม่อีกครั้ง"
    if "404" in msg or "NOT_FOUND" in msg:
        return "🔧 ไม่พบโมเดลนี้ ให้แก้ค่า LLM_MODEL หรือ EMBED_MODEL ที่บรรทัดบนสุดของ app.py"
    if any(s in msg for s in ("API key", "API_KEY", "401", "403", "PERMISSION_DENIED")):
        return "🔑 API key ไม่ถูกต้องหรือไม่มีสิทธิ์ ตรวจไฟล์ .streamlit/secrets.toml อีกครั้ง"
    return "❗ เกิดข้อผิดพลาด ลองอีกครั้ง ถ้ายังเป็นอยู่ให้แคปรายละเอียดด้านล่างส่งให้ผู้ช่วย"


@contextmanager
def guard():
    """Show friendly error instead of a red traceback."""
    try:
        yield
    except Exception as e:  # noqa: BLE001
        st.error(explain_error(e))
        with st.expander("รายละเอียดข้อผิดพลาด"):
            st.code(str(e)[:1500])


# ---------------------------------------------------------------- RAG pipeline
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


# ---------------------------------------------------------------- prompts
SYSTEM_RULES = (
    "ตอบเป็นภาษาไทย (ศัพท์เทคนิคคงเป็นภาษาอังกฤษได้) "
    "ใช้ข้อมูลจากเนื้อหาที่ให้เท่านั้น ห้ามเดาหรือเพิ่มข้อมูลนอกเอกสาร"
)

QUIZ_FORMAT = """ตอบเป็น JSON array เท่านั้น แต่ละข้อมีรูปแบบ:
{"type": "mcq" | "tf" | "short",
 "question": "...",
 "choices": ["...", "...", "...", "..."],   // เฉพาะ mcq (4 ตัวเลือก)
 "answer": "A|B|C|D" สำหรับ mcq, "true|false" สำหรับ tf, ข้อความเฉลยสำหรับ short,
 "explanation": "อธิบายเหตุผลสั้นๆ จากเนื้อหา",
 "page": เลขหน้าที่อ้างอิง}"""

FEW_SHOT = """ตัวอย่างข้อสอบที่ดี:
[{"type":"mcq","question":"ข้อใดคือหน้าที่หลักของ Activation Function?","choices":["เพิ่มความไม่เป็นเชิงเส้นให้โครงข่าย","ลดขนาดข้อมูล","เก็บน้ำหนักโมเดล","แบ่งข้อมูลเป็นชุด"],"answer":"A","explanation":"Activation ทำให้โครงข่ายเรียนรู้ความสัมพันธ์ไม่เชิงเส้นได้","page":3},
 {"type":"tf","question":"Overfitting คือโมเดลทำงานดีบน Train แต่แย่บนข้อมูลใหม่","answer":"true","explanation":"ตรงตามนิยามใน Slide","page":5}]"""

SUMMARY_MODES = {
    "📋 สรุปเป็นหัวข้อ": "สรุปเป็นหัวข้อหลัก-หัวข้อย่อยแบบ bullet ระบุหน้าอ้างอิงท้ายแต่ละหัวข้อ เช่น (หน้า 3)",
    "⚡ สรุปสั้น 5 บรรทัด": "สรุปใจความสำคัญไม่เกิน 5 บรรทัด",
    "🔑 ศัพท์สำคัญ + นิยาม": "ดึงศัพท์สำคัญพร้อมนิยามสั้นๆ จากเอกสารเป็นตาราง Markdown พร้อมหน้าอ้างอิง",
}


def build_quiz_prompt(style, context, n_mcq, n_tf, n_short, difficulty) -> str:
    task = (
        f"สร้างข้อสอบ: ปรนัย {n_mcq} ข้อ, ถูก/ผิด {n_tf} ข้อ, อัตนัยสั้น {n_short} ข้อ "
        f"ระดับความยาก: {difficulty}\n"
        "ข้อสอบต้องตอบได้จากเนื้อหาเท่านั้น ตัวเลือกลวงต้องสมเหตุสมผล และมีคำตอบถูกเพียงข้อเดียว"
    )
    body = f"{task}\n\n{QUIZ_FORMAT}\n\n=== เนื้อหา ===\n{context}"
    if style == "Zero-shot":
        return body
    if style == "Few-shot":
        return f"{task}\n\n{QUIZ_FORMAT}\n\n{FEW_SHOT}\n\n=== เนื้อหา ===\n{context}"
    role = (
        "คุณคืออาจารย์มหาวิทยาลัยผู้เชี่ยวชาญการออกข้อสอบ ที่ออกข้อสอบวัดความเข้าใจ "
        "ไม่ใช่แค่ความจำ และออกแบบตัวเลือกลวงจากความเข้าใจผิดที่พบบ่อยของนักศึกษา\n"
    )
    return role + SYSTEM_RULES + "\n\n" + body


# ---------------------------------------------------------------- quiz helpers
TYPE_LABEL = {"mcq": "ปรนัย", "tf": "ถูก/ผิด", "short": "อัตนัยสั้น"}


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "ถูก", "1", "yes")


def mcq_correct_text(item) -> str:
    letter = str(item.get("answer", "")).strip().upper()[:1]
    choices = item.get("choices", [])
    idx = "ABCD".find(letter)
    return f"{letter}. {choices[idx]}" if 0 <= idx < len(choices) else letter


def grade_item(item, ans):
    """Return (ok, correct_text). ok is None for short-answer (self-check)."""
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
    lines = ["# ข้อสอบ", ""]
    for i, it in enumerate(quiz, 1):
        lines.append(f"**{i}. ({TYPE_LABEL.get(it.get('type'), '')})** {it.get('question', '')}")
        if it.get("type") == "mcq":
            for j, c in enumerate(it.get("choices", [])[:4]):
                lines.append(f"   - {'ABCD'[j]}. {c}")
        lines.append("")
    if with_answers:
        lines += ["---", "# เฉลย", ""]
        for i, it in enumerate(quiz, 1):
            _, correct = grade_item(it, None)
            lines.append(f"{i}. {correct} — {it.get('explanation', '')} (หน้า {it.get('page', '-')})")
    return "\n".join(lines)


# ---------------------------------------------------------------- state helpers
def build_index(pages, chunk_size, overlap):
    chunks = chunk_pages(pages, chunk_size, overlap)
    if not chunks:
        raise ValueError("ไม่พบข้อความในเอกสาร (อาจเป็นไฟล์สแกนที่เป็นรูปภาพ)")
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


# ================================================================ UI helpers
CHUNK_OPTS = {300: "300 ตัวอักษร (ละเอียด)", 600: "600 ตัวอักษร (สมดุล)",
              1000: "1,000 ตัวอักษร (ค่าเริ่มต้น)", 1500: "1,500 ตัวอักษร (บริบทกว้าง)"}
OVERLAP_OPTS = {0: "0 ตัวอักษร", 100: "100 ตัวอักษร", 200: "200 ตัวอักษร (ค่าเริ่มต้น)"}
STYLES = ["Zero-shot", "Few-shot", "Role-based"]
SUGGESTIONS = [
    "สรุปประเด็นสำคัญของเอกสารนี้",
    "ศัพท์สำคัญในเอกสารมีอะไรบ้าง",
    "หัวข้อไหนควรทบทวนก่อนสอบ",
    "ยกตัวอย่างประกอบเนื้อหาสำคัญหน่อย",
]


def esc(s) -> str:
    """Escape + flatten whitespace so the text is safe inside an HTML block."""
    return html.escape(" ".join(str(s).split()))


def md(s: str):
    st.markdown(s, unsafe_allow_html=True)


def ask(q: str):
    st.session_state.pending_q = q


def ask_from_form():
    q = st.session_state.get("qa_text", "").strip()
    if q:
        st.session_state.pending_q = q


def process_upload(up) -> bool:
    ok = False
    with guard():
        with st.status("กำลังเตรียมชีทของคุณ...", expanded=True) as status:
            st.write("📖 อ่านไฟล์ PDF")
            pages = extract_pages(up)
            if not pages:
                raise ValueError("อ่านข้อความจาก PDF ไม่ได้ (อาจเป็นไฟล์สแกนที่เป็นรูปภาพ)")
            st.write(f"✂️ แบ่งเนื้อหา และ 🧠 สร้าง embedding ({len(pages)} หน้า)")
            build_index(pages, DEFAULT_CHUNK, DEFAULT_OVERLAP)
            status.update(label="พร้อมใช้งานแล้ว 🎉", state="complete")
        st.session_state.filename = up.name
        reset_outputs()
        st.session_state.just_loaded = True
        st.session_state.up_ver = st.session_state.get("up_ver", 0) + 1
        ok = True
    return ok


def header(loaded: bool):
    if loaded:
        name = esc(st.session_state.get("filename", "document.pdf"))
        chips = (f'<span class="chip">📄 {name}</span>'
                 f'<span class="chip neutral">{len(st.session_state.pages)} หน้า</span>'
                 f'<span class="chip neutral">{len(st.session_state.chunks)} chunks</span>')
    else:
        chips = '<span class="chip">📄 ยังไม่ได้เลือกเอกสาร</span>'
    md('<div class="headline-stack">'
       '<span class="eyebrow">Project 3: Generative AI • Interactive Prototype</span>'
       '<h1>AI Study Assistant &amp; Quiz Generator</h1>'
       '<p class="lede">ระบบผู้ช่วยทบทวนบทเรียนอัจฉริยะด้วย RAG และ LLM — สรุปเนื้อหา ถาม-ตอบพร้อมอ้างอิงเลขหน้า '
       'ออกแบบข้อสอบด้วยการทดลอง Prompt Engineering และตรวจคะแนนอัตโนมัติ</p>'
       f'<div class="doc-status-bar">{chips}'
       f'<span class="chip neutral mono">{esc(LLM_MODEL)} • {esc(EMBED_MODEL)}</span></div></div>')


# ================================================================ PAGE
loaded = "chunks" in st.session_state
header(loaded)

left, right = st.columns([1, 2.55], gap="medium")

# ---------------------------------------------------------------- LEFT: knowledge base + RAG settings
with left:
    with st.container(key="tile_kb"):
        md('<div class="sec-head"><h2>📚 คลังชีทเรียน (Knowledge Base)</h2></div>')
        up_key = f"uploader_{st.session_state.get('up_ver', 0)}"
        if loaded:
            md('<div class="doc-item"><div class="doc-item-title">'
               f'{esc(st.session_state.get("filename", "document.pdf"))}</div>'
               f'<div class="doc-item-meta">เอกสารที่เลือก • {len(st.session_state.pages)} หน้า • '
               f'{len(st.session_state.chunks)} chunks</div></div>')
            with st.expander("อัปโหลดไฟล์ใหม่ ›"):
                new_up = st.file_uploader("เลือกไฟล์ PDF", type=["pdf"], key=up_key, label_visibility="collapsed")
                go_new = st.button("✨ ประมวลผลชีทและสร้างดัชนี", type="primary", disabled=new_up is None, key="go_new")
            if go_new and new_up is not None and process_upload(new_up):
                st.rerun()
        else:
            md('<p class="field-hint">อัปโหลดชีทเรียน (PDF) ของคุณเพื่อเริ่มสร้างสรุป ถาม-ตอบ และข้อสอบ</p>')
            up = st.file_uploader("เลือกไฟล์ PDF", type=["pdf"], key=up_key, label_visibility="collapsed")
            md('<p class="field-hint">⚠️ อย่าอัปโหลดข้อมูลส่วนบุคคล และใช้เฉพาะไฟล์ที่คุณมีสิทธิ์ใช้งาน</p>')
            go = st.button("✨ ประมวลผลชีทและสร้างดัชนี", type="primary", disabled=up is None, key="go_first")
            if go and up is not None and process_upload(up):
                st.rerun()

    if loaded:
        with st.container(key="tile_rag"):
            md('<div class="sec-head"><h2>⚙️ ตั้งค่า RAG Pipeline</h2></div>')
            top_k = st.slider("Top-k chunks ที่ดึงมาตอบ", 2, 10, 5)
            cs = st.selectbox("Chunk size (ตัวอักษร)", list(CHUNK_OPTS), format_func=CHUNK_OPTS.get,
                              index=list(CHUNK_OPTS).index(st.session_state.cfg_chunk))
            ov = st.selectbox("Overlap (ตัวอักษรซ้อนทับ)", list(OVERLAP_OPTS), format_func=OVERLAP_OPTS.get,
                              index=list(OVERLAP_OPTS).index(st.session_state.cfg_overlap))
            redo = st.button("ประมวลผลใหม่ด้วยค่านี้", key="redo")
            with st.expander("ดูตัวอย่าง Chunks ที่แบ่งแล้ว ›"):
                for c in st.session_state.chunks[:6]:
                    md(f'<div class="source-chunk-card"><div class="source-chunk-head"><span>หน้า {c["page"]}</span>'
                       f'<span>{len(c["text"])} ตัวอักษร</span></div>{esc(c["text"][:180])}…</div>')
        if redo:
            redone = False
            with guard():
                with st.spinner("กำลังประมวลผลใหม่..."):
                    build_index(st.session_state.pages, cs, ov)
                redone = True
            if redone:
                st.toast("ประมวลผลใหม่เรียบร้อย", icon="✅")
                st.rerun()

    
with st.container(key="tile_rai"):
    md('<div class="sec-head"><h2>🛡️ Responsible AI</h2></div>')

    with st.expander("⚠️ ความเสี่ยงและข้อควรระวังในการใช้งาน AI", expanded=True):
        st.markdown("""
### 1. AI Hallucination
AI อาจสร้างคำตอบที่ไม่ถูกต้องหรือไม่มีอยู่ในเอกสาร

- ใช้ RAG เพื่อค้นหาข้อมูลจากเอกสาร
- แสดงแหล่งอ้างอิงและเลขหน้าเมื่อมีข้อมูลรองรับ
- ผู้ใช้ควรตรวจสอบคำตอบกับเอกสารต้นฉบับ

### 2. Data Privacy
ข้อมูลในเอกสารจะถูกส่งไปประมวลผลผ่าน Gemini API

- หลีกเลี่ยงการอัปโหลดข้อมูลส่วนบุคคลหรือข้อมูลลับ
- ใช้เอกสารที่ไม่มีข้อมูลอ่อนไหวในการทดลอง
- แจ้งผู้ใช้เกี่ยวกับการส่งข้อมูลไปยังบริการภายนอก

### 3. Security
ระบบใช้ API Key เพื่อเชื่อมต่อกับ Gemini API

- จัดเก็บ API Key ใน secrets.toml หรือ Environment Variables
- ไม่เผยแพร่ API Key ลงใน Source Code สาธารณะ
- จำกัดประเภทไฟล์และตรวจสอบข้อผิดพลาดจากการอัปโหลด

### 4. Copyright
เอกสารที่นำมาใช้อาจมีข้อจำกัดด้านลิขสิทธิ์

- ใช้เอกสารที่เป็นเจ้าของหรือได้รับอนุญาต
- อ้างอิงแหล่งที่มาของเอกสาร
- ไม่เผยแพร่เนื้อหาที่มีลิขสิทธิ์โดยไม่ได้รับอนุญาต
        """)

    with st.expander("ℹ️ ข้อจำกัดของระบบ"):
        st.markdown("""
- คุณภาพคำตอบขึ้นอยู่กับความถูกต้องของเอกสาร
- RAG อาจค้นหาข้อมูลที่เกี่ยวข้องได้ไม่ครบถ้วน
- AI อาจสร้างคำตอบหรือข้อสอบที่คลาดเคลื่อน
- เมื่อปิด RAG ระบบจะไม่ส่งเนื้อหาเอกสารให้ AI
- ระบบต้องเชื่อมต่ออินเทอร์เน็ตและ Gemini API

**คำแนะนำ:** ควรตรวจสอบคำตอบ เฉลย และข้อสอบ
กับเอกสารต้นฉบับก่อนนำไปใช้งาน
        """)

# ---------------------------------------------------------------- RIGHT: workspace
with right:
    if not loaded:
        with st.container(key="tile_welcome"):
            md('<h2 class="tile-title">เริ่มต้นใช้งาน</h2>'
               '<p class="tile-sub">อัปโหลดชีทเรียน (PDF) ที่ช่อง “คลังชีทเรียน” ด้านซ้าย แล้วกด '
               '“ประมวลผลชีทและสร้างดัชนี” ระบบจะพร้อมใช้งานภายในไม่กี่วินาที</p>'
               '<div class="feature-grid">'
               '<div class="feature"><div class="ico">📝</div><h4>สรุปชีทเรียน</h4><p>สรุปเป็นหัวข้อ ย่อ 5 บรรทัด หรือดึงศัพท์สำคัญ พร้อมเลขหน้าอ้างอิง</p></div>'
               '<div class="feature"><div class="ico">💬</div><h4>ถาม-ตอบ (RAG)</h4><p>ถามจากเนื้อหาในชีท เปิด/ปิด RAG เพื่อเปรียบเทียบคำตอบ</p></div>'
               '<div class="feature"><div class="ico">🧪</div><h4>ออกแบบข้อสอบ</h4><p>ปรนัย ถูก/ผิด อัตนัย พร้อมเฉลยและเปรียบเทียบ Prompt Engineering</p></div>'
               '<div class="feature"><div class="ico">✍️</div><h4>ทำข้อสอบ &amp; ตรวจ</h4><p>ตรวจคะแนนอัตโนมัติ พร้อมคำอธิบายและหน้าอ้างอิง</p></div>'
               '</div>')
    else:
        if st.session_state.pop("just_loaded", False):
            st.toast("พร้อมใช้งานแล้ว!", icon="🎉")

        tab_sum, tab_qa, tab_quiz, tab_take = st.tabs(
            ["สรุปชีทเรียน", "ถาม-ตอบ (RAG)", "ออกแบบข้อสอบ", "ทำข้อสอบ & ตรวจ"])

        # ------------------------------------------------ Tab 1: summary
        with tab_sum:
            with st.container(key="tile_sum"):
                md('<h2 class="tile-title">เลือกรูปแบบการสรุปเนื้อหา</h2>'
                   '<p class="tile-sub">สังเคราะห์เนื้อหาจากเอกสารทั้งฉบับพร้อมระบบอ้างอิงเลขหน้า</p>')
                options = list(SUMMARY_MODES)
                mode = st.segmented_control("รูปแบบสรุป", options, default=options[0],
                                            label_visibility="collapsed", key="sum_mode") or options[0]
                s = st.session_state.get("summary")
                with st.container(key="row_sum"):
                    gen_sum = st.button("สร้างสรุปจากชีท", type="primary", key="gen_sum")
                    st.download_button("ดาวน์โหลดสรุป (.md)", s["text"] if s else "", file_name="summary.md",
                                       disabled=not s, key="dl_sum")
            if gen_sum:
                with guard():
                    full = "\n\n".join(f"[หน้า {p['page']}]\n{p['text']}" for p in st.session_state.pages)[:MAX_SUMMARY_CHARS]
                    with st.spinner("กำลังสรุปเนื้อหา..."):
                        text = llm(f"{SYSTEM_RULES}\n\n{SUMMARY_MODES[mode]}\n\n=== เนื้อหา ===\n{full}")
                    st.session_state.summary = {"mode": mode, "text": text}
                    st.rerun()
            with st.container(key="tile_sum_out"):
                md('<div class="tile-head"><h3>ผลลัพธ์การสรุป</h3><span class="tile-meta">'
                   f'{esc(s["mode"]) if s else "ยังไม่ได้สร้าง"}</span></div>')
                with st.container(key="inset_sum"):
                    if s:
                        st.markdown(s["text"])
                    else:
                        md('<p class="field-hint" style="font-size:.9rem">เลือกรูปแบบที่ต้องการด้านบน แล้วกดปุ่ม '
                           '<b>“สร้างสรุปจากชีท”</b> เพื่อให้ระบบสกัดประเด็นสำคัญพร้อมเลขหน้าอ้างอิง</p>')

        # ------------------------------------------------ Tab 2: chat Q&A
        with tab_qa:
            with st.container(key="tile_qa_head"):
                md('<h2 class="tile-title">ถาม-ตอบจากชีทเรียน</h2>'
                   '<p class="tile-sub">ทดสอบเปิด/ปิด RAG เพื่อเปรียบเทียบคำตอบที่อ้างอิงเอกสารจริง '
                   'กับการให้ LLM ตอบจากความจำทั่วไป</p>')
                with st.container(key="pill_rag"):
                    use_rag = st.toggle("ใช้ RAG (อิงเนื้อหาชีท)", value=True, key="use_rag")
                md('<p class="field-hint" style="margin-top:.25rem">คำถามแนะนำ:</p>')
                with st.container(key="row_sugg"):
                    for i, sq in enumerate(SUGGESTIONS):
                        st.button(sq, key=f"sg{i}", on_click=ask, args=(sq,))

            with st.container(key="tile_chat"):
                chat = st.session_state.setdefault("chat", [])
                pending = st.session_state.pop("pending_q", None)
                if pending:
                    with guard():
                        with st.spinner("กำลังค้นหาและเรียบเรียงคำตอบ..."):
                            if use_rag:
                                hits = retrieve(pending, top_k)
                                prompt = (
                                    f"{SYSTEM_RULES}\nถ้าเนื้อหาไม่มีคำตอบ ให้ตอบว่า \"ไม่พบในเอกสาร\" "
                                    f"และระบุหน้าที่อ้างอิงท้ายคำตอบ\n\n=== เนื้อหา ===\n{format_context(hits)}\n\nคำถาม: {pending}"
                                )
                            else:
                                hits = []
                                prompt = f"ตอบเป็นภาษาไทยอย่างกระชับ\n\nคำถาม: {pending}"
                            ans = llm(prompt)
                        chat.append({"role": "user", "content": pending})
                        chat.append({"role": "assistant", "content": ans, "sources": hits, "rag": use_rag})

                if not chat:
                    md('<div class="feedback-banner info"><b>💡 เริ่มถาม-ตอบจากชีทเรียน</b>'
                       '<span>ลองกดคำถามแนะนำด้านบน หรือพิมพ์คำถามเอง แล้วสลับสวิตช์ “ใช้ RAG” '
                       'เพื่อดูความแตกต่างระหว่างคำตอบที่อ้างอิงเอกสารจริงกับแบบไม่ใช้ RAG</span></div>')
                for i, m in enumerate(chat):
                    if m["role"] == "user":
                        md(f'<div class="bubble-row"><div class="bubble user">{esc(m["content"])}</div></div>')
                    else:
                        with st.container(key=f"msg_ai_{i}"):
                            st.markdown(m["content"])
                            md('<span class="badge-rag">ใช้ RAG</span>' if m.get("rag")
                               else '<span class="badge-norag">ไม่ใช้ RAG (ไม่อิงชีท)</span>')
                            if m.get("sources"):
                                with st.expander(f"ดูแหล่งอ้างอิงจากชีท ({len(m['sources'])}) ›"):
                                    for h in m["sources"]:
                                        md(f'<div class="source-chunk-card"><div class="source-chunk-head">'
                                           f'<span>หน้า {h["page"]}</span><span>similarity {h["score"]:.3f}</span></div>'
                                           f'{esc(h["text"][:300])}…</div>')

                with st.form("qa_form", clear_on_submit=True, border=False):
                    c1, c2, c3 = st.columns([6, 1.7, 1.4], vertical_alignment="bottom")
                    c1.text_input("พิมพ์คำถามของคุณ", key="qa_text",
                                  placeholder="เช่น หัวข้อนี้มีหน้าที่อะไร หรือถามเรื่องนอกชีทเพื่อทดสอบ RAG")
                    c2.form_submit_button("ส่งคำถาม", type="primary", on_click=ask_from_form)
                    c3.form_submit_button("ล้างแชต", on_click=clear_chat)

        # ------------------------------------------------ Tab 3: quiz design
        with tab_quiz:
            with st.container(key="tile_qgen"):
                md('<h2 class="tile-title">ตั้งค่าและออกแบบข้อสอบ</h2>'
                   '<p class="tile-sub">กำหนดสัดส่วนข้อสอบ ระดับความยาก และรูปแบบ Prompt ที่ใช้สร้างข้อสอบ</p>')
                c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
                n_mcq = c1.number_input("ข้อปรนัย (0–15)", 0, 15, 5)
                n_tf = c2.number_input("ข้อถูก/ผิด (0–10)", 0, 10, 3)
                n_short = c3.number_input("ข้ออัตนัยสั้น (0–5)", 0, 5, 2)
                difficulty = c4.selectbox("ระดับความยาก", ["ง่าย", "ปานกลาง", "ยาก"], index=1)
                topic = st.text_input("หัวข้อเฉพาะที่ต้องการ (ไม่บังคับ — เว้นว่างเพื่อออกกระจายทั้งชีท)",
                                      placeholder="เช่น RAG, Prompt Engineering, Overfitting")
                md('<p class="prompt-label">รูปแบบ Prompt Engineering</p>')
                style = st.segmented_control("รูปแบบ Prompt", STYLES, default="Role-based",
                                             label_visibility="collapsed", key="prompt_style") or "Role-based"
                qz = st.session_state.get("quiz")
                with st.container(key="row_qgen"):
                    gen_quiz = st.button("สร้างข้อสอบชุดใหม่", type="primary", key="gen_quiz")
                    st.download_button("ข้อสอบ (.md)", quiz_to_markdown(qz, False) if qz else "",
                                       file_name="quiz.md", disabled=not qz, key="dl_q1")
                    st.download_button("ข้อสอบ + เฉลย (.md)", quiz_to_markdown(qz, True) if qz else "",
                                       file_name="quiz_with_answers.md", disabled=not qz, key="dl_q2")
            if gen_quiz:
                with guard():
                    if topic.strip():
                        ctx_chunks = retrieve(topic, max(top_k, 8))
                    else:
                        n = len(st.session_state.chunks)
                        idx = np.linspace(0, n - 1, min(12, n)).astype(int)
                        ctx_chunks = [st.session_state.chunks[i] for i in idx]
                    prompt = build_quiz_prompt(style, format_context(ctx_chunks), n_mcq, n_tf, n_short, difficulty)
                    with st.spinner("กำลังสร้างข้อสอบ..."):
                        raw = llm(prompt, json_mode=True, temperature=0.7)
                    quiz = parse_json(raw)
                    if isinstance(quiz, list) and quiz:
                        st.session_state.quiz = quiz
                        st.session_state.quiz_meta = {"style": style, "difficulty": difficulty}
                        st.session_state.graded = False
                        clear_quiz_widgets()
                        st.rerun()
                    else:
                        st.error("โมเดลตอบ JSON ไม่ถูกรูปแบบ ลองกดสร้างใหม่อีกครั้ง")
                        st.code(raw[:1500])

            if st.session_state.get("quiz"):
                meta = st.session_state.get("quiz_meta", {})
                md('<div class="feedback-banner ok"><b>✅ สร้างข้อสอบแล้ว '
                   f'{len(st.session_state.quiz)} ข้อ</b><span>Prompt: {esc(meta.get("style", "-"))} — '
                   'ไปที่แท็บ “ทำข้อสอบ &amp; ตรวจ” ได้เลย</span></div>')

        # ------------------------------------------------ Tab 4: take quiz
        with tab_take:
            quiz = st.session_state.get("quiz")
            graded = st.session_state.get("graded", False)
            meta = st.session_state.get("quiz_meta", {})
            results = {}
            with st.container(key="tile_take_head"):
                md('<h2 class="tile-title">โหมดทำข้อสอบและตรวจคำตอบอัตโนมัติ</h2>')
                if not quiz:
                    md('<p class="tile-sub">ยังไม่มีชุดข้อสอบ — ไปสร้างข้อสอบที่แท็บ “ออกแบบข้อสอบ” ก่อนเริ่มทำ</p>')
                else:
                    md(f'<p class="tile-sub">{esc(st.session_state.get("filename", ""))} • Prompt: '
                       f'{esc(meta.get("style", "-"))} • ระดับความยาก: {esc(meta.get("difficulty", "-"))}</p>')
                    if graded:
                        for i, item in enumerate(quiz):
                            results[i] = grade_item(item, st.session_state.get(f"q{i}"))
                        auto = [r for r in results.values() if r[0] is not None]
                        score = sum(1 for r in auto if r[0])
                        pct = 100 * score / len(auto) if auto else 0
                        n_short_q = len(results) - len(auto)
                        md('<div class="kpi-grid">'
                           f'<div class="figure"><div class="label">คะแนนที่ตรวจอัตโนมัติ</div><div class="value">{score}/{len(auto)}</div><div class="caption">ปรนัย + ถูก/ผิด</div></div>'
                           f'<div class="figure"><div class="label">ความแม่นยำ</div><div class="value">{pct:.0f}%</div><div class="caption">เฉพาะข้อที่ตรวจอัตโนมัติ</div></div>'
                           f'<div class="figure"><div class="label">ข้ออัตนัย</div><div class="value">{n_short_q}</div><div class="caption">เทียบเฉลยด้วยตัวเอง</div></div>'
                           '</div>')
                    else:
                        answered = sum(1 for i in range(len(quiz)) if st.session_state.get(f"q{i}") not in (None, ""))
                        p = 100 * answered / len(quiz)
                        md('<div class="progress-label"><span>ความคืบหน้าในการทำข้อสอบ</span>'
                           f'<b>ตอบแล้ว {answered}/{len(quiz)} ข้อ ({p:.0f}%)</b></div>'
                           f'<div class="progress-track"><div class="progress-fill" style="width:{p:.0f}%"></div></div>')

            if not quiz:
                with st.container(key="tile_take_empty"):
                    md('<div class="empty-center"><p>ยังไม่มีข้อสอบในระบบตอนนี้</p>'
                       '<p class="field-hint">สร้างข้อสอบที่แท็บ “ออกแบบข้อสอบ” แล้วกลับมาทำที่นี่</p></div>')
            else:
                for i, item in enumerate(quiz):
                    t, key = item.get("type"), f"q{i}"
                    with st.container(key=f"qcard_{i}"):
                        md(f'<p class="quiz-label">ข้อ {i + 1} • {TYPE_LABEL.get(t, "")}</p>'
                           f'<p class="quiz-q">{esc(item.get("question", ""))}</p>')
                        if t == "mcq":
                            labels = [f"{'ABCD'[j]}. {c}" for j, c in enumerate(item.get("choices", [])[:4])]
                            st.radio("เลือกคำตอบ", labels, index=None, key=key, disabled=graded, label_visibility="collapsed")
                        elif t == "tf":
                            st.radio("เลือกคำตอบ", ["ถูก", "ผิด"], index=None, key=key, disabled=graded, label_visibility="collapsed")
                        else:
                            st.text_area("คำตอบของคุณ", key=key, disabled=graded,
                                         placeholder="พิมพ์คำตอบสั้นๆ จากความเข้าใจของคุณ...")
                        if graded:
                            ok, correct = results[i]
                            expl = esc(item.get("explanation", ""))
                            cite = f'<span class="cite">📍 อ้างอิง: หน้า {esc(item.get("page", "-"))}</span>'
                            if ok is True:
                                md(f'<div class="feedback-banner ok"><b>✅ ถูกต้อง</b><span>{expl}</span>{cite}</div>')
                            elif ok is False:
                                md(f'<div class="feedback-banner bad"><b>❌ เฉลย: {esc(correct)}</b><span>{expl}</span>{cite}</div>')
                            else:
                                md(f'<div class="feedback-banner info"><b>📝 เฉลยแนะนำ: {esc(correct)}</b><span>{expl}</span>{cite}</div>')
                with st.container(key="row_take"):
                    if graded:
                        st.button("ทำใหม่อีกครั้ง", on_click=retake_quiz, key="retake")
                        md('<span class="field-hint">⚠️ เฉลยสร้างโดย AI อาจมีข้อผิดพลาด โปรดตรวจสอบกับชีทต้นฉบับ</span>')
                    else:
                        st.button("ส่งคำตอบและตรวจคะแนน", type="primary", on_click=submit_quiz, key="submit_quiz")

md('<div class="source-footer">ต้นแบบเชิงโต้ตอบสำหรับโครงงาน Project 3: Generative AI (PBL2) — '
   'AI Study Assistant &amp; Quiz Generator ใช้สถาปัตยกรรม RAG (Chunking → Embedding → Retrieval) '
   'ร่วมกับ Gemini API และเทคนิค Prompt Engineering</div>')