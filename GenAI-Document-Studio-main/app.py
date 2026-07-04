import os
from typing import List

import streamlit as st
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

from config import settings
from loaders import DocumentLoader
from chunking import ChunkingService
from retrieval import indexer
from tracing import setup_langsmith


# -----------------------------
# LangSmith setup
# -----------------------------
setup_langsmith()

# -----------------------------
# Streamlit page config
# -----------------------------
st.set_page_config(
    page_title="GenAI Document Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Modern premium CSS
# -----------------------------
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(59,130,246,0.12), transparent 30%),
            radial-gradient(circle at top right, rgba(168,85,247,0.10), transparent 28%),
            linear-gradient(180deg, #060b16 0%, #08101d 45%, #09111f 100%);
        color: #f8fafc;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #0e1526 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    .hero-card {
        background: rgba(13, 21, 38, 0.72);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 28px 30px;
        box-shadow: 0 18px 60px rgba(0,0,0,0.28);
        margin-bottom: 20px;
    }

    .hero-title {
        font-size: 2.55rem;
        line-height: 1.05;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.03em;
        margin-bottom: 10px;
    }

    .hero-subtitle {
        font-size: 1.02rem;
        line-height: 1.65;
        color: #aebcd1;
        max-width: 900px;
        margin-bottom: 16px;
    }

    .chip {
        display: inline-block;
        padding: 7px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-right: 8px;
        margin-bottom: 8px;
        border: 1px solid transparent;
    }

    .chip-green {
        background: rgba(34,197,94,0.12);
        color: #86efac;
        border-color: rgba(34,197,94,0.26);
    }

    .chip-blue {
        background: rgba(59,130,246,0.12);
        color: #93c5fd;
        border-color: rgba(59,130,246,0.24);
    }

    .chip-purple {
        background: rgba(168,85,247,0.12);
        color: #d8b4fe;
        border-color: rgba(168,85,247,0.24);
    }

    .section-card {
        background: rgba(12, 18, 31, 0.72);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 20px;
        padding: 18px;
        box-shadow: 0 10px 35px rgba(0,0,0,0.22);
        margin-bottom: 18px;
    }

    .mini-label {
        font-size: 0.78rem;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        color: #8ea0b8;
        margin-bottom: 10px;
        font-weight: 700;
    }

    .metric-card {
        background: rgba(12, 18, 31, 0.74);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 20px;
        padding: 22px 18px;
        text-align: center;
        box-shadow: 0 10px 35px rgba(0,0,0,0.20);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.03em;
    }

    .metric-label {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 4px;
    }

    .stButton > button {
        border-radius: 14px !important;
        padding: 0.6rem 1rem !important;
        font-weight: 700 !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        background: linear-gradient(180deg, rgba(24,34,58,0.95), rgba(18,26,44,0.95)) !important;
        color: #f8fafc !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    }

    .stButton > button:hover {
        border: 1px solid rgba(255,255,255,0.16) !important;
        background: linear-gradient(180deg, rgba(34,47,78,1), rgba(20,29,48,1)) !important;
        color: white !important;
    }

    .stChatMessage {
        background: rgba(13, 20, 34, 0.70) !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
        border-radius: 18px !important;
        padding: 10px !important;
    }

    div[data-testid="stExpander"] {
        border-radius: 16px !important;
        border: 1px solid rgba(255,255,255,0.07) !important;
        background: rgba(10, 16, 28, 0.7) !important;
        overflow: hidden;
    }

    div[data-testid="stFileUploader"] {
        border-radius: 18px !important;
    }

    .subtle-note {
        color: #6f829c;
        font-size: 0.82rem;
        margin-top: 8px;
    }

    .context-box {
        background: rgba(8,14,24,0.72);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 14px;
        padding: 10px 12px;
        margin-bottom: 12px;
    }

    .context-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #cbd5e1;
        margin-bottom: 4px;
    }

    .context-score {
        font-size: 0.72rem;
        color: #7dd3fc;
        margin-bottom: 8px;
    }

    .answer-card {
        background: linear-gradient(180deg, rgba(18,26,44,0.82), rgba(11,17,30,0.82));
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 18px;
        padding: 14px 16px;
        margin-top: 6px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Helpers
# -----------------------------
def get_llm_client():
    client = OpenAI(
        api_key=settings.OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1"
    )
    return wrap_openai(client)


@traceable(name="retrieve_context", run_type="retriever")
def retrieve_context(query: str, top_k: int = 5):
    return indexer.search(query, top_k=top_k)


@traceable(name="generate_answer", run_type="llm")
def generate_answer(query: str, retrieved_docs: List, chat_history: List[dict]) -> str:
    if not settings.llm_ready:
        return "LLM is not configured. Please set OPENROUTER_API_KEY in your .env file."

    context = "\n\n".join(
        [f"[Context {i+1}]\n{doc.page_content}" for i, doc in enumerate(retrieved_docs)]
    )

    history_text = ""
    if chat_history:
        trimmed_history = chat_history[-6:]
        lines = []
        for msg in trimmed_history:
            lines.append(f"{msg['role'].upper()}: {msg['content']}")
        history_text = "\n".join(lines)

    system_prompt = """
You are a reliable document question-answering assistant.

Rules:
1. Answer only from the provided retrieved context.
2. If the answer is not supported by the context, say:
   "I could not find that in the uploaded documents."
3. Keep answers concise, clear, and premium in tone.
4. Do not invent facts.
5. When listing projects or items, use clean bullet formatting.
"""

    user_prompt = f"""
Conversation History:
{history_text if history_text else "No prior history."}

Retrieved Context:
{context if context else "No context retrieved."}

User Question:
{query}

Answer only from the retrieved context.
"""

    client = get_llm_client()

    response = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


@traceable(name="process_documents", run_type="chain")
def process_documents_pipeline(uploaded_files, chunk_strategy, chunk_size, overlap):
    all_docs = []

    for uploaded_file in uploaded_files:
        save_path = os.path.join(settings.UPLOAD_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    for uploaded_file in uploaded_files:
        save_path = os.path.join(settings.UPLOAD_DIR, uploaded_file.name)
        docs = DocumentLoader.load_file(save_path)
        all_docs.extend(docs)

    chunks = ChunkingService.chunk_documents(
        documents=all_docs,
        strategy=chunk_strategy,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    indexer.build_index(chunks)

    return {
        "files_count": len(uploaded_files),
        "chunks_count": len(chunks),
    }


def clear_uploaded_files():
    if os.path.exists(settings.UPLOAD_DIR):
        for file_name in os.listdir(settings.UPLOAD_DIR):
            file_path = os.path.join(settings.UPLOAD_DIR, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)

    indexer.clear_index()


def render_context_cards(contexts: List[dict]):
    for i, ctx in enumerate(contexts, 1):
        preview = ctx["content"]
        if len(preview) > 380:
            preview = preview[:380] + " ..."
        st.markdown(
            f"""
            <div class="context-box">
                <div class="context-title">Context {i}</div>
                <div class="context-score">Score: {round(ctx['score'], 4)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(preview)


# -----------------------------
# Session State
# -----------------------------
if "processed" not in st.session_state:
    st.session_state.processed = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "files_count" not in st.session_state:
    st.session_state.files_count = 0

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("## ✦ Studio Settings")

    st.markdown("### System Status")
    if settings.llm_ready:
        st.success("✅ OpenRouter Connected")
    else:
        st.error("❌ OpenRouter Key Missing")

    if settings.tracing_ready:
        st.success(f"✅ LangSmith Enabled ({settings.LANGSMITH_PROJECT})")
    else:
        st.warning("⚠️ LangSmith Disabled")

    st.divider()

    st.markdown("### Processing Configuration")

    model_options = [
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
        "openai/gpt-4.1-mini",
    ]

    default_model_idx = 0
    if settings.OPENAI_MODEL in model_options:
        default_model_idx = model_options.index(settings.OPENAI_MODEL)

    selected_model = st.selectbox("Model", options=model_options, index=default_model_idx)
    settings.OPENAI_MODEL = selected_model

    chunk_strategy = st.selectbox(
        "Chunking Strategy",
        options=["recursive", "sentence", "paragraph", "fixed-size", "sliding-window"],
        index=0
    )

    strategy_help = {
        "recursive": "Best general choice. Splits using structure-aware separators.",
        "sentence": "Keeps chunk boundaries aligned with sentence endings.",
        "paragraph": "Keeps paragraph meaning together.",
        "fixed-size": "Simple character-based chunks.",
        "sliding-window": "Overlapping chunks for better context continuity.",
    }
    st.info(strategy_help[chunk_strategy])

    chunk_size = st.number_input("Chunk Size", min_value=100, max_value=2000, value=500, step=50)
    overlap = st.number_input("Overlap", min_value=0, max_value=500, value=50, step=10)

    st.divider()

    if st.button("Clear All Content"):
        clear_uploaded_files()
        st.session_state.processed = False
        st.session_state.chat_history = []
        st.session_state.files_count = 0
        st.session_state.chunks_count = 0
        st.rerun()


# -----------------------------
# Hero
# -----------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">GenAI Document Studio</div>
        <div class="hero-subtitle">
            A modern document intelligence workspace for chunking, retrieval, follow-up reasoning, and traceable AI responses.
        </div>
        <span class="chip chip-green">OpenRouter Ready</span>
        <span class="chip chip-blue">Tracing Active</span>
        <span class="chip chip-purple">Premium Workspace</span>
        <div class="subtle-note">
            Designed for recruiter demos, explainable retrieval, and production-style experimentation.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Upload + Metrics
# -----------------------------
left, right = st.columns([3, 1])

with left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="mini-label">Upload Documents</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if st.button("🚀 Process & Index Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.status("Processing uploaded documents...", expanded=True) as status:
                try:
                    result = process_documents_pipeline(
                        uploaded_files=uploaded_files,
                        chunk_strategy=chunk_strategy,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )

                    st.session_state.processed = True
                    st.session_state.files_count = result["files_count"]
                    st.session_state.chunks_count = result["chunks_count"]

                    status.update(label="✅ Documents processed and indexed!", state="complete")
                    st.success(
                        f"Indexed {result['files_count']} file(s) into {result['chunks_count']} chunk(s)."
                    )
                except Exception as e:
                    status.update(label="❌ Processing failed", state="error")
                    st.error(f"Processing failed: {str(e)}")

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.files_count}</div>
            <div class="metric-label">Uploaded Files</div>
        </div>
        <br>
        <div class="metric-card">
            <div class="metric-value">{st.session_state.chunks_count}</div>
            <div class="metric-label">Indexed Chunks</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

# -----------------------------
# Chat History
# -----------------------------
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            st.markdown(f'<div class="answer-card">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])

        if msg.get("retrieved_contexts"):
            with st.expander("View Retrieved Context"):
                render_context_cards(msg["retrieved_contexts"])

st.divider()

# -----------------------------
# Chat Input
# -----------------------------
prompt = st.chat_input("Ask a question about your uploaded documents...")

if prompt:
    if not st.session_state.processed:
        st.warning("Please process documents before asking questions.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                results = retrieve_context(prompt, top_k=5)

                retrieved_docs = [doc for doc, score in results]
                retrieved_contexts = [
                    {
                        "content": doc.page_content,
                        "score": score,
                        "metadata": doc.metadata,
                    }
                    for doc, score in results
                ]

                if not retrieved_docs:
                    answer = "I could not find that in the uploaded documents."
                else:
                    answer = generate_answer(
                        query=prompt,
                        retrieved_docs=retrieved_docs,
                        chat_history=st.session_state.chat_history[:-1],
                    )

                st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)

                if retrieved_contexts:
                    with st.expander("View Retrieved Context"):
                        render_context_cards(retrieved_contexts)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "retrieved_contexts": retrieved_contexts,
                    }
                )

            except Exception as e:
                error_message = f"Error during question answering: {str(e)}"
                st.error(error_message)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "retrieved_contexts": [],
                    }
                )

st.divider()

if st.session_state.processed:
    st.caption(
        f"Status: {st.session_state.files_count} document(s) loaded | {st.session_state.chunks_count} chunk(s) indexed."
    )
else:
    st.caption("Status: No documents indexed yet.")