# Multi-Agent RAG Chat

A document Q&A system where multiple specialized AI agents collaborate to answer questions. Upload PDFs or text files, ask questions, and watch the agents work together in real-time.

I built this to explore multi-agent architectures beyond simple single-LLM RAG pipelines. The idea is that splitting the retrieval-and-answer process into focused agents — each with a specific role — produces better, more trustworthy answers than a monolithic approach.

## How it works

```
User Query
     │
     ▼
┌─────────────────┐
│  Coordinator     │  Analyzes query, breaks it into sub-questions
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Retriever       │  Vector similarity search across all documents
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌──────────┐ ┌─────────────┐
│Summarizer│ │ Fact-Checker │  Draft answer + verify against sources
└────┬─────┘ └──────┬──────┘
     └───────┬──────┘
             ▼
      Final Answer
      + Citations
      + Confidence
```

**The agents:**

- **Coordinator** — Analyzes incoming queries and decomposes them into focused sub-queries when needed
- **Retriever** — Runs vector similarity search against the document store for each sub-query, deduplicates across results
- **Summarizer** — Takes retrieved passages and synthesizes a coherent answer with source citations
- **Fact-Checker** — Cross-references the draft answer against source material and flags unsupported claims

All agent activity streams to the UI in real-time via SSE, so you can see exactly what each agent is doing.

## Quick start

```bash
# clone
git clone https://github.com/YOUR_USERNAME/multi-agent-rag.git
cd multi-agent-rag

# set up environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# configure
cp .env.example .env
# edit .env and add your OpenAI API key

# run
uvicorn main:app --reload
```

Or just use the Makefile:

```bash
make setup   # creates venv, installs deps, copies .env
make run     # starts the server
```

Then open **http://localhost:8000**

## Usage

1. Upload one or more documents (PDF, TXT, or Markdown) via the left panel
2. Ask a question in the chat
3. Watch the agent activity panel on the right as each agent processes your query
4. Get an answer with inline citations and a fact-check confidence score

## Tech stack

| Component | Choice | Why |
|-----------|--------|-----|
| Backend | FastAPI | Async-friendly, good SSE support |
| LLM | OpenAI API (gpt-4o-mini default) | Good balance of cost/quality |
| Embeddings | text-embedding-3-small | Fast, cheap, good enough |
| Vector store | ChromaDB | Zero-config, local persistence |
| Frontend | Vanilla HTML/CSS/JS | No build step needed |
| Doc parsing | PyMuPDF | Reliable PDF text extraction |

## Configuration

Everything goes in `.env`:

| Variable | Default | Notes |
|----------|---------|-------|
| `OPENAI_API_KEY` | — | Required |
| `MODEL` | `gpt-4o-mini` | Any OpenAI chat model works |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |

Chunking and retrieval params are in `config.py` if you want to tune them.

## Project structure

```
├── main.py                  # FastAPI app, routes, SSE pipeline
├── config.py                # All settings in one place
├── agents/
│   ├── base.py              # BaseAgent + event system
│   ├── coordinator.py       # Query analysis & decomposition
│   ├── retriever.py         # Vector search
│   ├── summarizer.py        # Answer synthesis with citations
│   └── fact_checker.py      # Source verification
├── core/
│   ├── doc_processor.py     # PDF/text parsing, chunking
│   ├── embeddings.py        # OpenAI embedding wrapper
│   └── vectorstore.py       # ChromaDB operations
└── static/                  # Frontend (no build step)
    ├── index.html
    ├── styles.css
    └── app.js
```

## Known limitations

- No conversation memory — each query is independent (follow-ups don't work yet)
- Document tracking is in-memory, restarts lose the file list (ChromaDB data persists though)
- Chunking is word-level, not semantic — works fine for most docs but isn't optimal
- No auth or multi-user support
- The fact-checker depends on the same LLM, so it can have blind spots

## What I'd improve next

- [ ] Conversation memory so follow-up questions work naturally
- [ ] Token-by-token streaming for the final answer (currently agent events stream, but the answer arrives all at once)
- [ ] Semantic chunking that respects section boundaries
- [ ] Re-ranking step between retrieval and summarization
- [ ] Support for more file types (DOCX, HTML, EPUB)
- [ ] SQLite for document metadata persistence
- [ ] Docker setup for easier deployment

## License

MIT
