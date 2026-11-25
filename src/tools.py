"""Ferramentas web para enriquecimento do cadastro."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlparse

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Preferidos no ranking (não exclusivos)
PREFERRED_DOMAINS = [
    "cosmos.bluesoft.com.br",
    "data.wireshape.com",
    "carrefour.com.br",
]

# Bloqueados: o engine Wikipedia do ddgs usa {lang}.wikipedia.org e pode
# gerar DNSError (ex.: wt.wikipedia.org).
BLOCKED_DOMAINS = [
    "wikipedia.org",
    "wikidata.org",
    "wikimedia.org",
]

# Nunca usar "auto": inclui o engine Wikipedia.
# Consultamos um por vez — se um falhar, os outros ainda rodam.
DDGS_BACKENDS = ("bing", "duckduckgo", "brave")


class ProductSearchInput(BaseModel):
    """Entrada da busca de produtos."""

    query: str = Field(
        description=(
            "Consulta de busca. Prefira EAN/código de barras; "
            "senão marca + nome/referência."
        )
    )


def _hostname(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return ""


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _is_blocked(url: str) -> bool:
    host = _hostname(url)
    if not host:
        return True
    return any(_host_matches(host, d) for d in BLOCKED_DOMAINS)


def _is_preferred(url: str) -> bool:
    host = _hostname(url)
    return any(_host_matches(host, d) for d in PREFERRED_DOMAINS)


def _normalize_hit(item: dict[str, Any]) -> dict[str, Any]:
    link = item.get("href") or item.get("link") or item.get("url") or ""
    return {
        "title": item.get("title"),
        "snippet": item.get("body") or item.get("snippet"),
        "link": link,
    }


def _ddgs_text(query: str, max_results: int) -> list[dict[str, Any]]:
    """Busca texto via ddgs, sem Wikipedia (backends explícitos, um a um)."""
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover
        from duckduckgo_search import DDGS  # type: ignore

    collected: list[dict[str, Any]] = []
    for backend in DDGS_BACKENDS:
        try:
            with DDGS() as client:
                hits = (
                    list(
                        client.text(
                            query,
                            max_results=max_results,
                            backend=backend,
                            region="br-pt",
                        )
                    )
                    or []
                )
            collected.extend(hits)
            if len(collected) >= max_results:
                break
        except Exception as exc:  # noqa: BLE001
            logger.warning("DDGS/%s falhou para %r: %s", backend, query, exc)
            continue
    return collected


def _score_hit(hit: dict[str, Any], query: str) -> int:
    """Prioriza fichas com EAN e domínios preferidos de varejo/BR."""
    link = str(hit.get("link") or "").lower()
    title = str(hit.get("title") or "").lower()
    snippet = str(hit.get("snippet") or "").lower()
    q = query.lower().strip()
    digits = "".join(ch for ch in q if ch.isdigit())

    score = 0
    if _is_preferred(link):
        score += 30
    if digits and len(digits) >= 8 and digits in link:
        score += 40
    if digits and digits in title + snippet:
        score += 15
    if "/produtos/" in link or "/p/" in link or "/produto" in link:
        score += 10
    return score


def _web_search(query: str, *, max_results: int = 8) -> str:
    """Busca ampla na web, excluindo Wikipedia. Nunca levanta exceção."""
    try:
        query = (query or "").strip()
        raw = _ddgs_text(query, max_results=max_results * 2)

        # Se a query parece EAN, tenta também nos sites preferidos
        digits = "".join(ch for ch in query if ch.isdigit())
        extra_queries: list[str] = []
        if len(digits) >= 8:
            for domain in PREFERRED_DOMAINS:
                extra_queries.append(f"{digits} {domain}")

        for q in extra_queries:
            raw.extend(_ddgs_text(q, max_results=max_results))

        collected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw:
            hit = _normalize_hit(item)
            link = str(hit.get("link") or "")
            if not link or link in seen or _is_blocked(link):
                continue
            seen.add(link)
            collected.append(hit)

        ranked = sorted(
            collected,
            key=lambda h: _score_hit(h, query),
            reverse=True,
        )[:max_results]

        payload: dict[str, Any] = {
            "query": query,
            "blocked_domains": BLOCKED_DOMAINS,
            "preferred_domains": PREFERRED_DOMAINS,
            "results": ranked,
        }
        if not ranked:
            payload["message"] = (
                "Nenhum resultado útil encontrado. "
                "Mantenha o cadastro só com dados da etiqueta."
            )
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Busca web falhou")
        return json.dumps(
            {
                "query": query,
                "results": [],
                "message": (
                    "Busca indisponível no momento; "
                    "use apenas os dados da etiqueta."
                ),
                "error": f"{type(exc).__name__}: {exc}",
            },
            ensure_ascii=False,
        )


def create_search_tool(max_results: int = 8) -> StructuredTool:
    """Cria ferramenta de busca web ampla (sem Wikipedia)."""
    preferred = ", ".join(PREFERRED_DOMAINS)
    description = (
        "Busca na web informações de produtos de varejo. "
        "Prefira EAN/código de barras; senão marca + nome/referência. "
        f"Priorize resultados de: {preferred}. "
        "NÃO use Wikipedia. A entrada é uma consulta em texto."
    )

    def _run(query: str) -> str:
        try:
            return _web_search(query, max_results=max_results)
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "results": [],
                    "message": "Falha interna na busca; mantenha dados da etiqueta.",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            )

    return StructuredTool.from_function(
        name="busca_produto_web",
        description=description,
        func=_run,
        args_schema=ProductSearchInput,
        handle_tool_error=True,
    )
