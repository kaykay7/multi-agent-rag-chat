import json
from openai import OpenAI
import config
from agents.base import BaseAgent

_llm = OpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = """You are a fact-checking agent. Verify whether a draft answer is actually supported by the source passages provided.

Return JSON only:
{
    "verdict": "supported|partially_supported|unsupported",
    "confidence": 0.0 to 1.0,
    "issues": ["list any claims not backed by the passages"],
    "suggestion": "optional improvement or empty string"
}

Be fair — minor rephrasing is fine, but flag anything that goes beyond what the sources say.
Return ONLY valid JSON."""


class FactCheckerAgent(BaseAgent):
    name = "fact_checker"

    def run(self, draft_answer: str, passages: list[dict], **kwargs):
        yield self.emit("start", "Cross-referencing answer against sources...")

        if not passages:
            result = {
                "verdict": "unsupported",
                "confidence": 0.0,
                "issues": ["No source passages to verify against"],
                "suggestion": "",
            }
            yield self.emit("result", "No sources available for verification", data=result)
            return

        # cap at 6 passages — enough for verification without blowing up context
        ctx_parts = []
        for i, p in enumerate(passages[:6]):
            src = p["metadata"].get("source", "unknown")
            page = p["metadata"].get("page", "?")
            ctx_parts.append(f"[Passage {i+1} | {src}, page {page}]\n{p['text']}")
        context = "\n\n---\n\n".join(ctx_parts)

        yield self.emit("progress", f"Checking against {len(ctx_parts)} passages...")

        try:
            resp = _llm.chat.completions.create(
                model=config.MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Draft answer to verify:\n{draft_answer}\n\nSource passages:\n\n{context}"},
                ],
                temperature=0.1,
                max_tokens=400,
            )

            raw = resp.choices[0].message.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            result = json.loads(raw)
            verdict = result.get("verdict", "unknown")
            confidence = result.get("confidence", 0)
            issues = result.get("issues", [])

            msg = f"Verdict: {verdict} ({confidence:.0%} confidence)"
            if issues:
                msg += f" — {len(issues)} issue(s) flagged"

            yield self.emit("result", msg, data=result)

        except Exception as e:
            result = {
                "verdict": "error",
                "confidence": 0,
                "issues": [f"Verification failed: {str(e)}"],
                "suggestion": "",
            }
            yield self.emit("result", f"Fact-check error: {str(e)[:60]}", data=result)
