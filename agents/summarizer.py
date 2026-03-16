from openai import OpenAI
import config
from agents.base import BaseAgent

_llm = OpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = """You are a summarization agent in a multi-agent RAG pipeline. Synthesize a clear answer from the retrieved passages.

Guidelines:
- ONLY use information present in the provided passages
- Cite your sources inline using [Source: filename, p.X] format
- If the passages don't have enough info to answer fully, say so
- Be concise but complete
- Use bullet points or short paragraphs for longer answers"""


class SummarizerAgent(BaseAgent):
    name = "summarizer"

    def run(self, query: str, passages: list[dict], **kwargs):
        yield self.emit("start", "Synthesizing answer from retrieved passages...")

        if not passages:
            result = {
                "answer": "I couldn't find relevant information in the uploaded documents to answer this question.",
                "citations": [],
            }
            yield self.emit("result", "No passages to work with", data=result)
            return

        ctx_parts = []
        for i, p in enumerate(passages):
            src = p["metadata"].get("source", "unknown")
            page = p["metadata"].get("page", "?")
            ctx_parts.append(f"[Passage {i+1} | {src}, page {page}]\n{p['text']}")

        context = "\n\n---\n\n".join(ctx_parts)
        yield self.emit("progress", f"Drafting answer from {len(passages)} passages...")

        resp = _llm.chat.completions.create(
            model=config.MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {query}\n\nRetrieved passages:\n\n{context}"},
            ],
            temperature=0.2,
            max_tokens=1200,
        )

        answer = resp.choices[0].message.content.strip()

        citations = []
        seen_srcs = set()
        for p in passages:
            src = p["metadata"].get("source", "unknown")
            page = p["metadata"].get("page")
            if src.lower() in answer.lower():
                key = (src, page)
                if key not in seen_srcs:
                    seen_srcs.add(key)
                    citations.append({"source": src, "page": page, "relevance": p.get("score", 0)})

        result = {"answer": answer, "citations": citations}
        yield self.emit(
            "result",
            f"Answer drafted — {len(answer)} chars, {len(citations)} source(s) cited",
            data=result,
        )
