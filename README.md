# RAG Analyzer

A Streamlit app for asking questions about your own documents. It splits uploaded PDF,
text and Markdown files into chunks, finds the four most relevant ones for each question
with FAISS, and asks an OpenAI chat model to answer from them.

## Features

- PDF, `.txt` and `.md` uploads (text is read as UTF-8)
- Each answer lists the excerpts it was given, with file name and PDF page
- Follow-up questions: the last ten exchanges are kept as context
- Files that cannot be read are listed, not silently skipped
- Chat model, embedding model and API base URL are configurable

## Limits

- Scanned PDFs do not work: there is no OCR, only existing text is extracted.
- The index lives in memory for one browser session. Nothing is saved between sessions.
- The listed excerpts are what the model received, not proof that the answer follows from
  them. Check important answers against the document.

## Setup

Requires Python 3.10+ and an OpenAI API key. Indexing and questions are paid API calls;
a follow-up question makes one extra call to rewrite it.

```bash
git clone https://github.com/laithabusaleem/RAG-Analyzer-Pro.git
cd RAG-Analyzer-Pro
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # optional: you can also enter the key in the app

streamlit run src/app.py --server.address localhost
```

## Security notes

- Document text is sent to OpenAI, or to the server set in `OPENAI_API_BASE`.
- Without `--server.address localhost`, Streamlit accepts connections from your network.
  The app has no login, and if `OPENAI_API_KEY` is set on the server, **every visitor
  spends your credit**. Put it behind authentication before sharing it.
- Uploads are written to a temporary folder under generated names and deleted after
  indexing.
- Documents can contain prompt injections. Their text is sent as JSON data, separate from
  the instructions, which reduces the risk but does not remove it. Images in answers are
  disabled, because a browser would load them automatically and could leak data through
  the URL. Links in answers still work, so look before you click.

## Structure

- `src/app.py`: Streamlit interface
- `src/rag_engine.py`: reading files, retrieval and model calls
- `tests/`: offline tests with stubbed embeddings and model

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## License

MIT. See [LICENSE](LICENSE).
