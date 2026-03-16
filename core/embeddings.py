from openai import OpenAI
import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)


def embed_texts(texts: list[str], model: str = None) -> list[list[float]]:
    model = model or config.EMBEDDING_MODEL
    all_embeddings = []

    # batch in groups of 100 to stay under API limits
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = _client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([item.embedding for item in resp.data])

    return all_embeddings


def embed_query(text: str, model: str = None) -> list[float]:
    return embed_texts([text], model)[0]
