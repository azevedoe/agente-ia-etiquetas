"""Modelos Pydantic do cadastro de produtos a partir de etiquetas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _none_like(value: Any) -> Any:
    """Converte strings 'None'/'null'/vazias em None (comum em LLMs)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {
        "",
        "none",
        "null",
        "n/a",
        "na",
        "-",
    }:
        return None
    return value


def _coerce_optional_float(value: Any) -> Any:
    value = _none_like(value)
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return value


class LabelExtraction(BaseModel):
    """Dados lidos diretamente da imagem da etiqueta."""

    nome: str | None = Field(
        default=None,
        description=(
            "Nome para cadastro. Preferir texto legível da etiqueta; se não houver, "
            "MONTAR com marca + tipo/categoria (+ cor se útil), "
            "ex.: 'adidas T-Shirt'. NÃO usar só SKU/abreviação ('M SL SJ T', 'JF1091')."
        ),
    )
    marca: str | None = Field(
        default=None,
        description="Marca impressa na etiqueta (ex.: adidas, Nike).",
    )
    fabricante: str | None = Field(
        default=None,
        description="Fabricante ou razão social impressa na etiqueta.",
    )
    referencia: str | None = Field(
        default=None,
        description=(
            "Código de estilo/referência/SKU impresso (ex.: JF1091, 044.57.01023). "
            "Não confundir com o nome do produto."
        ),
    )
    codigo_barras: str | None = Field(
        default=None,
        description="Código de barras (EAN/UPC) com dígitos contíguos, sem espaços.",
    )
    conteudo_valor: float | None = Field(
        default=None,
        description="Valor numérico do conteúdo líquido (ex.: 500, 1, 12).",
    )
    conteudo_unidade: str | None = Field(
        default=None,
        description="Unidade do conteúdo (ex.: ml, L, g, kg, un).",
    )
    cor: str | None = Field(
        default=None,
        description="Cor impressa na etiqueta, se houver (ex.: AZUL SPEED, MGREYH/BLACK).",
    )
    tamanho: str | None = Field(
        default=None,
        description="Tamanho impresso (ex.: P, M, G, S), se houver.",
    )
    categoria_sugerida: str | None = Field(
        default=None,
        description="Categoria de varejo sugerida com base no produto visível.",
    )
    descricao_curta: str | None = Field(
        default=None,
        description="Descrição curta do que se vê na etiqueta (até 1 frase).",
    )
    pais_origem: str | None = Field(
        default=None,
        description="País de origem se estiver impresso.",
    )
    preco_impresso: str | None = Field(
        default=None,
        description="Preço impresso na etiqueta, se houver.",
    )
    critica_nome: str | None = Field(
        default=None,
        description=(
            "Autocrítica breve: candidatos vistos; se o nome foi lido ou MONTADO "
            "(marca+tipo/cor); o que descartou e por quê."
        ),
    )
    trechos_ilegíveis: list[str] = Field(
        default_factory=list,
        description="Trechos visíveis mas ilegíveis ou incompletos.",
    )
    consultas_sugeridas: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Até 3 consultas web úteis para completar o cadastro.",
    )

    @field_validator(
        "nome",
        "marca",
        "fabricante",
        "referencia",
        "codigo_barras",
        "conteudo_unidade",
        "cor",
        "tamanho",
        "categoria_sugerida",
        "descricao_curta",
        "pais_origem",
        "preco_impresso",
        "critica_nome",
        mode="before",
    )
    @classmethod
    def _coerce_str_none(cls, value: Any) -> Any:
        return _none_like(value)

    @field_validator("conteudo_valor", mode="before")
    @classmethod
    def _coerce_float_none(cls, value: Any) -> Any:
        return _coerce_optional_float(value)


class FieldOrigin(BaseModel):
    """Origem de um campo preenchido no cadastro final."""

    campo: str = Field(description="Nome do campo do cadastro.")
    origem: Literal["etiqueta", "web"] = Field(
        description="Se o valor veio da etiqueta ou da web."
    )


class ProductRecord(BaseModel):
    """Cadastro de produto enriquecido (etiqueta + web)."""

    nome: str | None = Field(
        default=None,
        description=(
            "Nome para cadastro: lido da etiqueta ou montado "
            "(marca + tipo/categoria + cor). Não usar só SKU/abreviação."
        ),
    )
    marca: str | None = Field(default=None, description="Marca do produto.")
    fabricante: str | None = Field(
        default=None, description="Fabricante ou razão social."
    )
    referencia: str | None = Field(
        default=None, description="Código de estilo/referência/SKU."
    )
    codigo_barras: str | None = Field(
        default=None, description="Código de barras EAN/UPC."
    )
    conteudo_valor: float | None = Field(
        default=None, description="Valor numérico do conteúdo líquido."
    )
    conteudo_unidade: str | None = Field(
        default=None, description="Unidade do conteúdo (ml, L, g, kg, un)."
    )
    cor: str | None = Field(default=None, description="Cor do produto, se houver.")
    tamanho: str | None = Field(default=None, description="Tamanho, se houver.")
    categoria_sugerida: str | None = Field(
        default=None, description="Categoria de varejo."
    )
    descricao_curta: str | None = Field(
        default=None, description="Descrição curta do produto."
    )
    pais_origem: str | None = Field(default=None, description="País de origem.")
    preco_impresso: str | None = Field(
        default=None, description="Preço impresso na etiqueta, se houver."
    )
    origem_campos: list[FieldOrigin] = Field(
        default_factory=list,
        description="Origem (etiqueta ou web) de cada campo preenchido.",
    )
    fontes: list[str] = Field(
        default_factory=list,
        description="URLs usadas para enriquecer campos via web.",
    )
    observacoes: str | None = Field(
        default=None,
        description="Observações sobre incertezas ou lacunas restantes.",
    )
    confianca: Literal["alta", "media", "baixa"] = Field(
        default="baixa",
        description="Confiança geral no cadastro montado.",
    )

    @field_validator(
        "nome",
        "marca",
        "fabricante",
        "referencia",
        "codigo_barras",
        "conteudo_unidade",
        "cor",
        "tamanho",
        "categoria_sugerida",
        "descricao_curta",
        "pais_origem",
        "preco_impresso",
        "observacoes",
        mode="before",
    )
    @classmethod
    def _coerce_str_none(cls, value: Any) -> Any:
        return _none_like(value)

    @field_validator("conteudo_valor", mode="before")
    @classmethod
    def _coerce_float_none(cls, value: Any) -> Any:
        return _coerce_optional_float(value)
