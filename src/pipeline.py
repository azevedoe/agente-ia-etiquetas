"""Pipeline de duas etapas: extração visual + enriquecimento agêntico."""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from typing import BinaryIO

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import HumanMessage, SystemMessage
from PIL import Image

from src.llm import DEFAULT_MODEL, create_chat_model
from src.prompts import (
    ENRICHMENT_SYSTEM,
    EXTRACTION_SYSTEM,
    EXTRACTION_USER,
    build_enrichment_user_message,
)
from src.schema import FieldOrigin, LabelExtraction, ProductRecord
from src.tools import create_search_tool

logger = logging.getLogger(__name__)

MAX_IMAGE_SIDE = 1600
JPEG_QUALITY = 85


@dataclass
class PipelineResult:
    """Resultado do processamento de uma imagem."""

    filename: str
    label: LabelExtraction | None
    product: ProductRecord | None
    error: str | None = None


def _resize_to_jpeg(image_bytes: bytes) -> tuple[bytes, str]:
    """Redimensiona a imagem (lado maior <= 1600px) e retorna JPEG + mime."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        width, height = img.size
        longest = max(width, height)
        if longest > MAX_IMAGE_SIDE:
            scale = MAX_IMAGE_SIDE / longest
            new_size = (int(width * scale), int(height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return buffer.getvalue(), "image/jpeg"


def _to_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _looks_like_sku_or_abbrev(name: str | None) -> bool:
    """Detecta nomes que são só SKU ou abreviação interna (ex.: M SL SJ T)."""
    if not name or not name.strip():
        return True
    text = name.strip()
    tokens = text.replace("/", " ").replace("-", " ").split()
    if not tokens:
        return True
    # Quase só dígitos/pontos (ex.: 044.57.01023, IH1375-451)
    alnum = "".join(ch for ch in text if ch.isalnum())
    if alnum and sum(ch.isdigit() for ch in alnum) / len(alnum) >= 0.5:
        return True
    # Vários tokens curtíssimos (1–2 letras), típico de código interno
    short = sum(1 for t in tokens if len(t) <= 2)
    if len(tokens) >= 2 and short / len(tokens) >= 0.6:
        return True
    # Um único token estilo SKU alfanumérico (JF1091, SPTCAS sozinho é duvidoso)
    if len(tokens) == 1:
        token = tokens[0]
        if any(c.isdigit() for c in token) and len(token) <= 16:
            return True
        # sigla toda maiúscula sem vogais suficientes (SPTCAS)
        vowels = sum(1 for c in token.lower() if c in "aeiou")
        if token.isupper() and len(token) <= 8 and vowels <= 1:
            return True
    return False


def _compose_product_name(
    label: LabelExtraction,
    *,
    base_name: str | None = None,
) -> str | None:
    """Monta um nome cadastrável a partir de qualquer campo útil disponível."""
    parts: list[str] = []

    # Mantém base já legível (ex.: "Nike Unisex") e só completa com ref/cor/etc.
    if base_name and base_name.strip() and not _looks_like_sku_or_abbrev(base_name):
        parts.append(base_name.strip())
    elif label.marca:
        parts.append(label.marca.strip())

    tipo = (label.categoria_sugerida or "").strip() or None
    # Evita poluir com categorias genéricas demais se já há base
    if tipo and tipo.lower() not in _GENERIC_NAME_TOKENS:
        joined = " ".join(parts).lower()
        if tipo.lower() not in joined:
            parts.append(tipo)

    if label.cor:
        cor = label.cor.strip()
        joined = " ".join(parts).lower()
        if cor.lower() not in joined:
            parts.append(cor)

    if label.tamanho:
        tam = label.tamanho.strip()
        joined = " ".join(parts).lower()
        if parts and tam.lower() not in joined and f"tam. {tam.lower()}" not in joined:
            parts.append(f"tam. {tam}")

    if label.referencia:
        ref = label.referencia.strip()
        joined = " ".join(parts).lower()
        if ref.lower() not in joined:
            if parts:
                parts.append(ref)
            else:
                parts.append(f"Produto {ref}")

    if not parts and label.codigo_barras:
        parts.append(f"Produto EAN {label.codigo_barras.strip()}")

    if not parts and label.descricao_curta:
        snippet = " ".join(label.descricao_curta.strip().split()[:8])
        if snippet:
            parts.append(snippet)

    return " ".join(parts) if parts else None


_GENERIC_NAME_TOKENS = {
    "unisex",
    "masculino",
    "feminino",
    "adulto",
    "infantil",
    "vestuario",
    "vestuário",
    "roupa",
    "apparel",
    "produto",
}


def _name_needs_enrichment(label: LabelExtraction) -> bool:
    """True se o nome está vazio, é SKU/abreviação ou excessivamente genérico."""
    if _looks_like_sku_or_abbrev(label.nome):
        return True
    assert label.nome is not None
    tokens = {
        t
        for t in label.nome.lower().replace("-", " ").replace("/", " ").split()
        if t
    }
    if label.marca:
        tokens.discard(label.marca.strip().lower())
    # só marca, ou marca + token genérico (ex.: "Nike Unisex")
    if not tokens or tokens <= _GENERIC_NAME_TOKENS:
        return True
    return False


def _ensure_usable_name(label: LabelExtraction) -> LabelExtraction:
    """Garante um nome cadastrável; monta/enriquece a partir dos outros campos."""
    if not _name_needs_enrichment(label):
        return label

    base = None
    if label.nome and not _looks_like_sku_or_abbrev(label.nome):
        base = label.nome

    composed = _compose_product_name(label, base_name=base)
    if not composed:
        return label
    if label.nome and composed.strip().lower() == label.nome.strip().lower():
        return label

    old = label.nome
    critique = label.critica_nome or ""
    extra = (
        f"Nome montado automaticamente a partir dos campos disponíveis: '{composed}'."
    )
    if old:
        extra = (
            f"Nome original '{old}' era ausente/SKU/genérico demais. " + extra
        )
    label.nome = composed
    label.critica_nome = f"{critique} {extra}".strip()
    return label


def extract_from_image(
    image_bytes: bytes,
    *,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> LabelExtraction:
    """Etapa 1: lê a etiqueta com visão e devolve LabelExtraction."""
    jpeg_bytes, mime = _resize_to_jpeg(image_bytes)
    data_url = _to_data_url(jpeg_bytes, mime)

    llm = create_chat_model(model=model_name, api_key=api_key)
    structured = llm.with_structured_output(
        LabelExtraction,
        method="function_calling",
    )

    message = HumanMessage(
        content=[
            {"type": "text", "text": EXTRACTION_USER},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    )

    result = structured.invoke(
        [
            SystemMessage(content=EXTRACTION_SYSTEM),
            message,
        ]
    )

    if isinstance(result, LabelExtraction):
        label = result
    else:
        label = LabelExtraction.model_validate(result)
    return _ensure_usable_name(label)


def _label_to_product_fallback(
    label: LabelExtraction,
    *,
    observacao: str | None = None,
) -> ProductRecord:
    """Monta um ProductRecord só com dados da etiqueta (fallback)."""
    fields = [
        "nome",
        "marca",
        "fabricante",
        "referencia",
        "codigo_barras",
        "conteudo_valor",
        "conteudo_unidade",
        "cor",
        "tamanho",
        "categoria_sugerida",
        "descricao_curta",
        "pais_origem",
        "preco_impresso",
    ]
    origins: list[FieldOrigin] = []
    payload: dict = {}
    for field in fields:
        value = getattr(label, field)
        payload[field] = value
        if value is not None and value != "":
            origins.append(FieldOrigin(campo=field, origem="etiqueta"))

    filled = sum(1 for o in origins if o.origem == "etiqueta")
    confianca = "media" if filled >= 5 else "baixa"

    obs_parts = []
    if label.critica_nome:
        obs_parts.append(f"Autocrítica do nome: {label.critica_nome}")
    if label.trechos_ilegíveis:
        obs_parts.append(
            "Trechos ilegíveis: " + "; ".join(label.trechos_ilegíveis)
        )
    if observacao:
        obs_parts.append(observacao)

    return ProductRecord(
        **payload,
        origem_campos=origins,
        fontes=[],
        observacoes=" ".join(obs_parts) or None,
        confianca=confianca,  # type: ignore[arg-type]
    )


def enrich_product(
    label: LabelExtraction,
    *,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> ProductRecord:
    """Etapa 2: agente com busca em domínios permitidos completa lacunas."""
    try:
        llm = create_chat_model(model=model_name, api_key=api_key)
        search_tool = create_search_tool()

        agent = create_agent(
            model=llm,
            tools=[search_tool],
            response_format=ToolStrategy(ProductRecord),
            system_prompt=ENRICHMENT_SYSTEM,
        )

        label_json = label.model_dump_json(indent=2)
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": build_enrichment_user_message(label_json),
                    }
                ]
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agente de enriquecimento falhou")
        return _label_to_product_fallback(
            label,
            observacao=(
                "Enriquecimento web indisponível "
                f"({type(exc).__name__}); cadastro só com a etiqueta."
            ),
        )

    structured = result.get("structured_response")
    if structured is None:
        logger.warning("Agente não retornou structured_response; usando fallback.")
        return _label_to_product_fallback(
            label,
            observacao="Agente não devolveu cadastro estruturado; usando só a etiqueta.",
        )

    if isinstance(structured, ProductRecord):
        return structured
    return ProductRecord.model_validate(structured)


def process_image(
    image_bytes: bytes,
    filename: str,
    *,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
    enrich: bool = True,
) -> PipelineResult:
    """Processa uma imagem: extração (+ enriquecimento opcional)."""
    try:
        label = extract_from_image(
            image_bytes,
            model_name=model_name,
            api_key=api_key,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha na extração de %s", filename)
        return PipelineResult(
            filename=filename,
            label=None,
            product=None,
            error=f"Falha na extração visual: {exc}",
        )

    if not enrich:
        return PipelineResult(
            filename=filename,
            label=label,
            product=_label_to_product_fallback(
                label,
                observacao="Somente leitura da etiqueta (busca web desativada).",
            ),
            error=None,
        )

    try:
        product = enrich_product(
            label,
            model_name=model_name,
            api_key=api_key,
        )
        return PipelineResult(
            filename=filename,
            label=label,
            product=product,
            error=None,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha no enriquecimento de %s", filename)
        return PipelineResult(
            filename=filename,
            label=label,
            product=_label_to_product_fallback(
                label,
                observacao="Enriquecimento web indisponível ou falhou.",
            ),
            error=f"Enriquecimento falhou (cadastro parcial da etiqueta): {exc}",
        )


def process_batch(
    files: list[tuple[str, bytes | BinaryIO]],
    *,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
    enrich: bool = True,
    on_progress=None,
) -> list[PipelineResult]:
    """Processa várias imagens; falha em uma não interrompe o lote."""
    results: list[PipelineResult] = []
    total = len(files)

    for index, (filename, payload) in enumerate(files):
        if hasattr(payload, "read"):
            image_bytes = payload.read()
        else:
            image_bytes = payload

        result = process_image(
            image_bytes,
            filename,
            model_name=model_name,
            api_key=api_key,
            enrich=enrich,
        )
        results.append(result)

        if on_progress is not None:
            on_progress(index + 1, total, result)

    return results
