# LlamaIndex Agentic RAG Project

This project uses LlamaIndex as both:

- an agent framework
- a RAG pipeline over PDF files

Put your PDF files inside the `document/` folder, build the index, and then chat with an agent that can use the RAG tool to answer questions from those files.

## Project Structure

- `document/` - add your PDF files here
- `storage/` - persisted vector index
- `src/rag_agent/` - source code

## Setup

1. Create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -e .
```

3. Create your environment file:

```powershell
Copy-Item .env.example .env
```

4. Add your Groq and LangSmith credentials to `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

## Add Documents

Place your PDF files into:

```text
document/
```

## Build the RAG Index

```powershell
python -m rag_agent.cli ingest
```

## Chat With the Agent

```powershell
python -m rag_agent.cli chat
```

Example questions:

- `Summarize the uploaded documents`
- `What does the document say about policy coverage?`
- `Compare the key points across all PDFs`

## Optional Environment Variables

- `GROQ_MODEL` default: `llama-3.3-70b-versatile`
- `EMBED_MODEL` default: `BAAI/bge-small-en-v1.5`
- `LANGSMITH_TRACING` default: `true`
- `LANGSMITH_ENDPOINT` default: `https://api.smith.langchain.com`
- `LANGSMITH_PROJECT` default: `RAG-TUTORIALS`
- `DOCUMENT_DIR` default: `document`
- `STORAGE_DIR` default: `storage`
- `TOP_K` default: `5`
- `CHUNK_SIZE` default: `1024`
- `CHUNK_OVERLAP` default: `100`

## Notes

- Re-run `python -m rag_agent.cli ingest` after adding or replacing PDFs.
- The first indexing run can take longer because embeddings are created and persisted.
- If no PDFs exist in `document/`, ingestion will stop with a clear error.
- LangSmith reads tracing configuration from environment variables in `.env`.
