import os
import json
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from pydantic import BaseModel

import config
from core.doc_processor import process_document
from core import vectorstore
from agents.coordinator import CoordinatorAgent
from agents.retriever import RetrieverAgent
from agents.summarizer import SummarizerAgent
from agents.fact_checker import FactCheckerAgent


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not config.OPENAI_API_KEY:
        print("\n[!] OPENAI_API_KEY not set — add it to your .env file\n")
    chunks = vectorstore.get_doc_count()
    if chunks:
        print(f"[*] Loaded existing vector store with {chunks} chunks")
    yield


app = FastAPI(title="Multi-Agent RAG", lifespan=lifespan)

coordinator = CoordinatorAgent()
retriever = RetrieverAgent()
summarizer = SummarizerAgent()
fact_checker = FactCheckerAgent()

# in-memory doc tracking (sqlite would be better for prod)
_uploaded_docs: dict[str, dict] = {}


class ChatRequest(BaseModel):
    message: str


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in (".pdf", ".txt", ".md"):
        raise HTTPException(400, f"Unsupported format: {ext}. Use PDF, TXT, or MD.")

    doc_id = uuid.uuid4().hex[:8]
    safe_name = f"{doc_id}_{file.filename}"
    save_path = os.path.join(config.UPLOAD_DIR, safe_name)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    try:
        chunks = process_document(save_path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        vectorstore.add_chunks(chunks, doc_id)
    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        raise HTTPException(500, f"Processing failed: {e}")

    _uploaded_docs[doc_id] = {
        "id": doc_id,
        "filename": file.filename,
        "chunks": len(chunks),
        "path": save_path,
    }

    return {"id": doc_id, "filename": file.filename, "chunks": len(chunks)}


@app.get("/api/documents")
async def list_documents():
    return list(_uploaded_docs.values())


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if vectorstore.get_doc_count() == 0:
        return JSONResponse(
            {"error": "Upload at least one document before chatting."},
            status_code=400,
        )

    def event_stream():
        """Run the full agent pipeline, yielding SSE events as each step completes."""
        try:
            # 1) coordinator: analyze query
            plan = None
            for ev in coordinator.run(query=req.message):
                yield _sse(ev)
                if ev.event_type == "result" and ev.data:
                    plan = ev.data

            if plan is None:
                plan = {"sub_queries": [req.message], "query_type": "factual"}
            sub_queries = plan.get("sub_queries", [req.message])

            # 2) retriever: vector search
            passages = []
            for ev in retriever.run(sub_queries=sub_queries, top_k=config.TOP_K):
                yield _sse(ev)
                if ev.event_type == "result" and ev.data:
                    passages = ev.data

            # 3) summarizer: draft answer
            summary = None
            for ev in summarizer.run(query=req.message, passages=passages):
                yield _sse(ev)
                if ev.event_type == "result" and ev.data:
                    summary = ev.data

            if summary is None:
                summary = {"answer": "Failed to generate an answer.", "citations": []}

            # 4) fact checker: verify against sources
            fc_result = None
            for ev in fact_checker.run(draft_answer=summary["answer"], passages=passages):
                yield _sse(ev)
                if ev.event_type == "result" and ev.data:
                    fc_result = ev.data

            final = {
                "answer": summary["answer"],
                "citations": summary.get("citations", []),
                "fact_check": fc_result or {"verdict": "unknown", "confidence": 0},
            }
            yield f"data: {json.dumps({'type': 'answer', 'data': final})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.delete("/api/documents")
async def clear_documents():
    vectorstore.reset()
    for doc in _uploaded_docs.values():
        try:
            os.remove(doc["path"])
        except OSError:
            pass
    _uploaded_docs.clear()
    return {"status": "cleared"}


# static files + index
app.mount("/static", StaticFiles(directory=str(config.BASE_DIR / "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(str(config.BASE_DIR / "static" / "index.html"))


def _sse(ev) -> str:
    """Format an AgentEvent as a server-sent event line."""
    payload = {"agent": ev.agent, "type": ev.event_type, "message": ev.message}
    return f"data: {json.dumps(payload)}\n\n"
