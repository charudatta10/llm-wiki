"""OpenAI embedding model wrapper. Client is created once per process."""

from __future__ import annotations
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env if present
import os

from llm_wiki.config import LOCAL_MODEL

MODEL_NAME = "local-words-v1" if LOCAL_MODEL else "text-embedding-3-small"
DIMENSION = 8192 if LOCAL_MODEL else 1536

_client = None


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
        if not key:
            from click import ClickException
            raise ClickException("Set OPENAI_API_KEY for embeddings.")
        _client = OpenAI(api_key=key)
    return _client


def embed(text: str) -> list[float]:
    """Embed text and return a normalized float vector."""
    if LOCAL_MODEL:
        from llm_wiki.local import vector
        return vector(text)
    response = get_client().embeddings.create(
        model=MODEL_NAME,
        input=text,
    )
    return response.data[0].embedding
