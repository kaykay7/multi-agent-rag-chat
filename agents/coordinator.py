import json
from openai import OpenAI
import config
from agents.base import BaseAgent

_llm = OpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = """You are a query analysis agent. Analyze the user's question and break it into focused sub-queries for document retrieval.

Return JSON only:
{
    "analysis": "brief description of what the user needs",
    "sub_queries": ["query1", "query2"],
    "query_type": "factual|summary|comparison|exploratory"
}

Rules:
- Most questions need just 1 sub-query. Only split if there are clearly distinct parts.
- Keep sub_queries to 3 max.
- Return ONLY valid JSON."""


class CoordinatorAgent(BaseAgent):
    name = "coordinator"

    def run(self, query: str, **kwargs):
        label = f'"{query[:70]}..."' if len(query) > 70 else f'"{query}"'
        yield self.emit("start", f"Analyzing query: {label}")

        try:
            resp = _llm.chat.completions.create(
                model=config.MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,
                max_tokens=300,
            )

            raw = resp.choices[0].message.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            plan = json.loads(raw)
            sub_queries = plan.get("sub_queries", [query])
            qtype = plan.get("query_type", "factual")

            n = len(sub_queries)
            yield self.emit(
                "result",
                f"Type: {qtype} — decomposed into {n} sub-quer{'ies' if n != 1 else 'y'}",
                data=plan,
            )

        except (json.JSONDecodeError, Exception):
            plan = {
                "analysis": "direct query",
                "sub_queries": [query],
                "query_type": "factual",
            }
            yield self.emit("result", "Proceeding with original query", data=plan)
