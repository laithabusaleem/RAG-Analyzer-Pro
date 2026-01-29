# 🧠 RAG Analyzer Pro

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)

A premium, agentic Retrieval-Augmented Generation (RAG) tool designed for deep document analysis. Upload PDFs, Text, or Markdown files and query them with intelligent context retrieval.

## ✨ Key Features

- 🚀 **Lightning Fast Indexing**: Process multiple documents effortlessly using FAISS vector store.
- 🎨 **Premium UI**: Modern dark-themed interface with glassmorphism aesthetics.
- 📂 **Multi-Format Support**: Support for PDF, Markdown, and Text files.
- 🔍 **Source Tracking**: Every answer comes with clear references to the original document chunks.
- 💬 **Conversational Memory**: Remembers context across the entire conversation.
- 🛠️ **Configurable**: Easily switch between models (GPT-4o, GPT-3.5) via environment variables.

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **RAG Orchestration**: LangChain
- **Vector Database**: FAISS
- **Embeddings**: OpenAI (text-embedding-3-small)
- **LLM**: OpenAI (gpt-4o-mini / gpt-3.5-turbo)

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd RAG_Analyzer
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup Environment
Create a `.env` file from the example:
```bash
cp .env.example .env
```
Add your `OPENAI_API_KEY` to the `.env` file.

### 4. Run the App
```bash
streamlit run src/app.py
```

## 📂 Project Structure

```text
RAG_Analyzer/
├── src/
│   ├── app.py          # Streamlit UI & Application Logic
│   └── rag_engine.py   # Core RAG processing engine
├── data/               # Local document storage (optional)
├── tests/              # Unit tests
├── requirements.txt    # Project dependencies
└── .env.example        # Template for environment variables
```

## 📜 License
MIT License. See [LICENSE](LICENSE) for details.
