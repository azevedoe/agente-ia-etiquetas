"""Cliente LLM via OpenRouter (API compatível com OpenAI)."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_api_key() -> str | None:
    """Retorna a chave do OpenRouter a partir do ambiente."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return key or None


def create_chat_model(
    model: str = DEFAULT_MODEL,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Cria um ChatOpenAI apontando para o OpenRouter."""
    key = api_key or get_api_key()
    if not key:
        raise ValueError(
            "OPENROUTER_API_KEY não configurada. "
            "Defina no .env ou na barra lateral do app."
        )

    return ChatOpenAI(
        model=model,
        api_key=key,
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
        default_headers={
            "HTTP-Referer": "https://github.com/utfpr/agente-ia-etiquetas",
            "X-Title": "Agente IA Etiquetas",
        },
    )
