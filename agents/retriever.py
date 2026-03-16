from agents.base import BaseAgent
from core import vectorstore


class RetrieverAgent(BaseAgent):
    name = "retriever"

    def run(self, sub_queries: list[str], top_k: int = None, **kwargs):
        total = vectorstore.get_doc_count()
        yield self.emit("start", f"Searching {total} indexed chunks...")

        seen = {}
        for i, sq in enumerate(sub_queries):
            if len(sub_queries) > 1:
                yield self.emit("progress", f"Sub-query {i+1}/{len(sub_queries)}: \"{sq[:55]}\"")

            hits = vectorstore.query(sq, top_k=top_k)
            for hit in hits:
                key = hit["text"][:120]
                if key not in seen or hit["score"] > seen[key]["score"]:
                    seen[key] = hit

        results = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        if top_k:
            results = results[:top_k]

        sources = {r["metadata"].get("source", "?") for r in results}
        yield self.emit(
            "result",
            f"Retrieved {len(results)} passages from {len(sources)} source(s)",
            data=results,
        )
