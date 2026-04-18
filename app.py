"""
📚 Homework Helper Agent
Streamlit + LangChain + ChatGroq + FAISS RAG
"""

import os
import json
import tempfile
import streamlit as st
from dotenv import load_dotenv

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Homework Helper Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

if not groq_api_key or groq_api_key == "your_groq_api_key_here":
    st.error(
        "⚠️ No valid GROQ_API_KEY found. "
        "Add your key to the `.env` file and restart."
    )
    st.stop()

# ── Imports ───────────────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
import pdfplumber

# ── Constants ─────────────────────────────────────────────────────────────────
CHAT_HISTORY_FILE = "chat_history.json"
CHUNK_SIZE        = 1000
CHUNK_OVERLAP     = 200
SUMMARY_CHUNK_SZ  = 4000   # chars sent per summary sub-chunk

SYSTEM_PROMPT = (
    "You are a helpful Homework Helper AI. Provide clear, accurate, and "
    "actionable advice on various academic subjects. Always prioritize ethical "
    "study practices and encourage responsible decision-making. Keep responses "
    "concise and user-friendly."
)

# ── LLM & Embeddings (cached so they load only once) ─────────────────────────
@st.cache_resource
def get_llm():
    return ChatGroq(
        groq_api_key=groq_api_key,
        model="llama-3.3-70b-versatile",
        temperature=0.4,
    )

@st.cache_resource
def get_embeddings():
    return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

llm        = get_llm()
embeddings = get_embeddings()

# ── Chat History Persistence ──────────────────────────────────────────────────
def save_chat_history(messages: list):
    with open(CHAT_HISTORY_FILE, "w") as f:
        json.dump(messages, f)

def load_chat_history() -> list:
    if os.path.exists(CHAT_HISTORY_FILE):
        with open(CHAT_HISTORY_FILE, "r") as f:
            return json.load(f)
    return []

# ── PDF Processing ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract raw text from PDF bytes using pdfplumber."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    text = ""
    try:
        with pdfplumber.open(tmp_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    finally:
        os.unlink(tmp_path)
    return text.strip()

@st.cache_data(show_spinner=False)
def build_vectorstore(pdf_text: str):
    """Chunk text and build a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.create_documents([pdf_text])
    if not chunks:
        return None
    return FAISS.from_documents(chunks, embeddings)

# ── LLM Helpers ───────────────────────────────────────────────────────────────
def llm_call(system: str, user: str) -> str:
    """Single call to the LLM with a system + user message."""
    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user),
    ])
    return response.content.strip()

def summarize_text(text: str) -> str:
    """
    Summarize potentially long text by chunking it first, then combining.
    Handles PDFs up to 100+ pages.
    """
    # Split into sub-chunks that fit the context window comfortably
    sub_chunks = [
        text[i : i + SUMMARY_CHUNK_SZ]
        for i in range(0, len(text), SUMMARY_CHUNK_SZ)
    ]

    sub_summaries = []
    for i, chunk in enumerate(sub_chunks, 1):
        sub = llm_call(
            system=SYSTEM_PROMPT,
            user=(
                f"Summarize the following section (part {i} of {len(sub_chunks)}) "
                "of a document clearly and concisely. Use bullet points for key ideas:\n\n"
                f"{chunk}"
            ),
        )
        sub_summaries.append(sub)

    if len(sub_summaries) == 1:
        raw_summary = sub_summaries[0]
    else:
        # Combine partial summaries into one final structured summary
        combined = "\n\n---\n\n".join(sub_summaries)
        raw_summary = llm_call(
            system=SYSTEM_PROMPT,
            user=(
                "Below are summaries of different sections of a document. "
                "Combine them into ONE structured, comprehensive summary with:\n"
                "- A brief overview paragraph\n"
                "- Key Topics (with sub-bullets)\n"
                "- Important Takeaways\n\n"
                f"{combined}"
            ),
        )
    return raw_summary

def generate_quiz(text: str) -> str:
    """Generate 5–10 multiple-choice questions from the document content."""
    sample = text[:6000]  # Use a representative portion
    return llm_call(
        system=SYSTEM_PROMPT,
        user=(
            "Based on the document content below, create 8 multiple-choice quiz questions.\n"
            "Requirements:\n"
            "- Test conceptual understanding, not just memorization\n"
            "- Each question: 4 options (A, B, C, D)\n"
            "- Clearly mark the correct answer after each question\n"
            "- Format each question like:\n\n"
            "  Q1. [Question text]\n"
            "  A) ...\n  B) ...\n  C) ...\n  D) ...\n"
            "  ✅ Correct Answer: [Letter] — [brief explanation]\n\n"
            f"Document content:\n{sample}"
        ),
    )

def generate_flashcards(text: str) -> str:
    """Generate revision flashcards from the document."""
    sample = text[:6000]
    return llm_call(
        system=SYSTEM_PROMPT,
        user=(
            "Create 10 concise flashcards from the document below.\n"
            "Format each flashcard exactly like this:\n\n"
            "🃏 Flashcard [N]\n"
            "Front: [Question or concept]\n"
            "Back: [Answer or explanation — keep it to 1-2 sentences]\n\n"
            "Cover the most important concepts in the document.\n\n"
            f"Document content:\n{sample}"
        ),
    )

def chat_with_rag(question: str, vectorstore, history: list) -> str:
    """Answer a question using retrieved document context (RAG)."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs      = retriever.invoke(question)
    context   = "\n\n".join(d.page_content for d in docs)

    # Build a short history string (last 4 exchanges)
    recent = history[-8:]
    history_str = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent
    )

    return llm_call(
        system=SYSTEM_PROMPT,
        user=(
            "Use the document context below to answer the student's question.\n"
            "If the context doesn't contain enough information, say so honestly "
            "and provide your best general answer.\n\n"
            f"=== Document Context ===\n{context}\n\n"
            f"=== Conversation History ===\n{history_str}\n\n"
            f"=== Student Question ===\n{question}"
        ),
    )

def chat_general(question: str, history: list) -> str:
    """Answer a general question without document context."""
    recent = history[-8:]
    history_str = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent
    )
    return llm_call(
        system=SYSTEM_PROMPT,
        user=(
            f"Conversation so far:\n{history_str}\n\n"
            f"Student question: {question}"
        ),
    )

# ── Session State Init ────────────────────────────────────────────────────────
if "messages"    not in st.session_state:
    st.session_state.messages    = load_chat_history()
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_text"    not in st.session_state:
    st.session_state.pdf_text    = ""
if "pdf_name"    not in st.session_state:
    st.session_state.pdf_name    = ""
if "summary"     not in st.session_state:
    st.session_state.summary     = ""
if "quiz"        not in st.session_state:
    st.session_state.quiz        = ""
if "flashcards"  not in st.session_state:
    st.session_state.flashcards  = ""

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Homework Helper")
    st.markdown("---")

    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Supports up to 100+ pages",
    )

    if uploaded_file:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("Reading PDF…"):
                text = extract_text_from_pdf(uploaded_file.getvalue())
            if text:
                st.session_state.pdf_text    = text
                st.session_state.pdf_name    = uploaded_file.name
                st.session_state.vectorstore = None
                st.session_state.summary     = ""
                st.session_state.quiz        = ""
                st.session_state.flashcards  = ""
                with st.spinner("Building search index…"):
                    st.session_state.vectorstore = build_vectorstore(text)
                st.success(f"✅ **{uploaded_file.name}** loaded!")
                st.metric("Characters extracted", f"{len(text):,}")
            else:
                st.error("Could not extract text from this PDF.")

    if st.session_state.pdf_name:
        st.markdown(f"**Active file:** `{st.session_state.pdf_name}`")
        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📝 Summarize", use_container_width=True):
                with st.spinner("Summarizing…"):
                    st.session_state.summary = summarize_text(st.session_state.pdf_text)

        with col2:
            if st.button("❓ Quiz", use_container_width=True):
                with st.spinner("Generating quiz…"):
                    st.session_state.quiz = generate_quiz(st.session_state.pdf_text)

        if st.button("🃏 Flashcards", use_container_width=True):
            with st.spinner("Creating flashcards…"):
                st.session_state.flashcards = generate_flashcards(st.session_state.pdf_text)

    st.markdown("---")
    if st.button("🗑️ New Chat", use_container_width=True):
        st.session_state.messages = []
        save_chat_history([])
        st.rerun()

    st.markdown("---")
    st.caption("Powered by Groq · LangChain · FAISS")

# ── Main Area ─────────────────────────────────────────────────────────────────
st.title("📚 Homework Helper Agent")

if not st.session_state.pdf_name:
    st.info(
        "👈 Upload a PDF from the sidebar to unlock **Summarize**, "
        "**Quiz**, and **Flashcards**. Or just start chatting below!"
    )

# ── Summary Tab ───────────────────────────────────────────────────────────────
if st.session_state.summary:
    with st.expander("📝 Document Summary", expanded=True):
        st.markdown(st.session_state.summary)

# ── Quiz Tab ──────────────────────────────────────────────────────────────────
if st.session_state.quiz:
    with st.expander("❓ Quiz Questions", expanded=True):
        st.markdown(st.session_state.quiz)

# ── Flashcards Tab ────────────────────────────────────────────────────────────
if st.session_state.flashcards:
    with st.expander("🃏 Flashcards", expanded=True):
        # Render each flashcard as a styled block
        cards = st.session_state.flashcards.strip().split("🃏")
        for card in cards:
            card = card.strip()
            if not card:
                continue
            lines = card.split("\n")
            st.markdown(
                f"""
                <div style="
                    background: var(--background-color, #f8f9fa);
                    border-left: 4px solid #6c63ff;
                    border-radius: 8px;
                    padding: 12px 16px;
                    margin-bottom: 12px;
                    font-size: 0.95rem;
                ">
                {"<br>".join(lines)}
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── Stats Bar (when PDF loaded) ───────────────────────────────────────────────
if st.session_state.pdf_text:
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("📄 Characters", f"{len(st.session_state.pdf_text):,}")
    c2.metric("💬 Messages", len(st.session_state.messages))
    c3.metric(
        "🔍 RAG Index",
        "Ready" if st.session_state.vectorstore else "None",
    )
    st.markdown("---")

# ── Chat History Display ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat Input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input(
    "Ask anything — about the PDF or any homework topic…"
):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if st.session_state.vectorstore:
                    answer = chat_with_rag(
                        prompt,
                        st.session_state.vectorstore,
                        st.session_state.messages,
                    )
                else:
                    answer = chat_general(prompt, st.session_state.messages)
            except Exception as e:
                answer = f"⚠️ Error: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    save_chat_history(st.session_state.messages)
