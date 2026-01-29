import streamlit as st
import os
import tempfile
import time
from rag_engine import RAGEngine
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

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

def initialize_session_state():
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processed" not in st.session_state:
        st.session_state.processed = False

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
        
        st.markdown("---")
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    return api_key, uploaded_files, process_btn

def main():
    initialize_session_state()
    
    # Hero Section
    st.title("RAG Analyzer Pro 🧠")
    st.markdown("*Intelligent document analysis powered by Agentic RAG*")
    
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
                    temp_paths = []
                    temp_dir = tempfile.mkdtemp()
                    
                    for uploaded_file in uploaded_files:
                        path = os.path.join(temp_dir, uploaded_file.name)
                        with open(path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        temp_paths.append(path)
                    
                    engine = RAGEngine(api_key=api_key)
                    num_chunks = engine.process_files(temp_paths)
                    
                    st.session_state.rag_engine = engine
                    st.session_state.processed = True
                    st.toast(f"Successfully processed {len(uploaded_files)} files!", icon="✅")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error during processing: {str(e)}")

    # Chat Interface
    chat_container = st.container()
    
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Show Sources"):
                        for i, source in enumerate(msg["sources"]):
                            st.markdown(f"**Source {i+1}**")
                            st.info(source["content"][:300] + "...")

    # Input area
    if prompt := st.chat_input("Ask anything about the documents..."):
        if not st.session_state.rag_engine:
            st.warning("Please index documents first in the sidebar.")
        else:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = st.session_state.rag_engine.ask(prompt)
                    response = result["answer"]
                    sources = result["sources"]
                    
                    st.markdown(response)
                    if sources:
                        with st.expander("Show Sources"):
                            for i, source in enumerate(sources):
                                st.markdown(f"**Source {i+1}**")
                                st.info(source["content"][:300] + "...")
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response,
                    "sources": sources
                })

if __name__ == "__main__":
    main()

