import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag_engine import RAGEngine

# Load environment variables
load_dotenv()

ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")

# Page Config
st.set_page_config(
    page_title="RAG Analyzer Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    /* Main Container */
    .main {
        background-color: #0f1117;
        color: #e0e0e0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1a1c23;
        border-right: 1px solid #30363d;
    }

    /* Input styling */
    .stTextInput input {
        background-color: #2d333b !important;
        color: #c9d1d9 !important;
        border: 1px solid #444c56 !important;
    }

    /* Button styling */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background: linear-gradient(45deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.3);
    }

    /* Chat message styling */
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 1rem;
        padding: 1rem;
    }

    /* Source box */
    .source-box {
        background-color: #21262d;
        border-radius: 8px;
        padding: 10px;
        margin-top: 5px;
        font-size: 0.85rem;
        border-left: 3px solid #7c3aed;
    }
</style>
""", unsafe_allow_html=True)

def safe_markdown(text):
    """Disable images in text that came from a model or a document.

    A browser loads Markdown images by itself, so an image URL written by a prompt
    injection could send conversation content to another server.
    """
    return text.replace("![", "&#33;[")

def save_uploads(uploaded_files, directory):
    """Write uploads under generated names. The original name is chosen by the client
    and can contain "../" or an absolute path, so only its extension is used."""
    paths = []
    for number, uploaded_file in enumerate(uploaded_files):
        extension = os.path.splitext(uploaded_file.name)[1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            extension = ".unsupported"
        path = os.path.join(directory, f"{number}{extension}")
        with open(path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        paths.append(path)
    return paths

def render_sources(sources):
    with st.expander("Show Sources"):
        for i, source in enumerate(sources):
            metadata = source["metadata"]
            label = f"Source {i+1}: {metadata['source']}"
            if "page" in metadata:
                label += f", page {metadata['page']}"
            # Plain text: document content must not be rendered as Markdown.
            st.text(label)
            content = source["content"]
            st.text(content[:300] + ("..." if len(content) > 300 else ""))

def initialize_session_state():
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processed" not in st.session_state:
        st.session_state.processed = False
    if "failed" not in st.session_state:
        st.session_state.failed = {}

def render_sidebar():
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.markdown("---")

        api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
        if not api_key:
             api_key = os.getenv("OPENAI_API_KEY")

        st.markdown("### 📥 Document Upload")
        uploaded_files = st.file_uploader(
            "Push your documents here",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True
        )

        process_btn = st.button("🚀 Process & Index")

        if st.session_state.processed:
            st.success("✅ Documents Indexed")
        for name, reason in st.session_state.failed.items():
            st.text(f"⚠️ Skipped {name}: {reason}")

        st.markdown("---")
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            if st.session_state.rag_engine:
                st.session_state.rag_engine.clear_history()
            st.rerun()

    return api_key, uploaded_files, process_btn

def main():
    initialize_session_state()

    # Hero Section
    st.title("RAG Analyzer Pro 🧠")
    st.markdown("*Intelligent document analysis powered by RAG*")

    api_key, uploaded_files, process_btn = render_sidebar()

    # Processing Logic
    if process_btn:
        if not api_key:
            st.error("Please provide an OpenAI API Key.")
        elif not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            with st.spinner("🔍 Splitting and Indexing Documents..."):
                try:
                    engine = RAGEngine(api_key=api_key)
                    with tempfile.TemporaryDirectory() as temp_dir:
                        engine.process_files(
                            save_uploads(uploaded_files, temp_dir),
                            names=[f.name for f in uploaded_files],
                        )

                    st.session_state.rag_engine = engine
                    st.session_state.processed = True
                    st.session_state.failed = engine.failed
                    st.rerun()

                except Exception as e:
                    st.error(safe_markdown(f"Error during processing: {e}"))

    # Chat Interface
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(safe_markdown(msg["content"]))
                if msg.get("sources"):
                    render_sources(msg["sources"])

    # Input area
    if prompt := st.chat_input("Ask anything about the documents..."):
        if not st.session_state.rag_engine:
            st.warning("Please index documents first in the sidebar.")
        else:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(safe_markdown(prompt))

            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        result = st.session_state.rag_engine.ask(prompt)
                    except Exception as e:
                        st.error(safe_markdown(f"Could not get an answer: {e}"))
                        st.stop()
                    response = result["answer"]
                    sources = result["sources"]

                    st.markdown(safe_markdown(response))
                    if sources:
                        render_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources
                })

if __name__ == "__main__":
    main()

