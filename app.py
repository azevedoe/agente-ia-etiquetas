"""App Streamlit — cadastro de produtos a partir de fotos de etiquetas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm import DEFAULT_MODEL, get_api_key
from src.pipeline import PipelineResult, process_batch

load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="Agente IA — Etiquetas",
    page_icon="🏷️",
    layout="wide",
)

SUGGESTED_MODELS = [
    # Free (visão) — limites ~50 req/dia no OpenRouter
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "inclusionai/ling-3.2-flash:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
    # Pagos (melhor qualidade / estabilidade)
    "google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "anthropic/claude-3.5-sonnet",
]


def _resolve_api_key(sidebar_key: str) -> str | None:
    key = (sidebar_key or "").strip()
    if key:
        return key
    return get_api_key()


def _result_to_dict(result: PipelineResult) -> dict:
    return {
        "filename": result.filename,
        "error": result.error,
        "label": result.label.model_dump() if result.label else None,
        "product": result.product.model_dump() if result.product else None,
    }


def _render_field_table(data: dict, title: str) -> None:
    st.markdown(f"**{title}**")
    skip = {"origem_campos", "fontes", "trechos_ilegíveis", "consultas_sugeridas"}
    priority = ["nome", "critica_nome", "marca", "referencia"]
    ordered_keys = [k for k in priority if k in data] + [
        k for k in data if k not in priority and k not in skip
    ]
    rows = [
        {
            "campo": key,
            "valor": "—" if data[key] is None or data[key] == "" else str(data[key]),
        }
        for key in ordered_keys
    ]
    if not rows:
        st.caption("Sem campos")
        return
    # pandas + colunas string evita tabela vazia no Streamlit recente
    st.dataframe(
        pd.DataFrame(rows, dtype=str),
        hide_index=True,
        width="stretch",
    )


def _render_result(result: PipelineResult, image_bytes: bytes | None) -> None:
    with st.container(border=True):
        cols = st.columns([1, 2])
        with cols[0]:
            st.caption(result.filename)
            if image_bytes:
                st.image(image_bytes, width="stretch")
            if result.error:
                st.warning(result.error)

        with cols[1]:
            if result.label:
                with st.expander("Leitura da etiqueta", expanded=True):
                    _render_field_table(result.label.model_dump(), "Campos extraídos")
                    if result.label.trechos_ilegíveis:
                        st.caption(
                            "Trechos ilegíveis: "
                            + "; ".join(result.label.trechos_ilegíveis)
                        )
                    if result.label.consultas_sugeridas:
                        st.caption(
                            "Consultas sugeridas: "
                            + " | ".join(result.label.consultas_sugeridas)
                        )

            if result.product:
                with st.expander("Cadastro enriquecido", expanded=True):
                    product = result.product
                    st.markdown(
                        f"Confiança: `{product.confianca}`"
                        + (
                            f" — {product.observacoes}"
                            if product.observacoes
                            else ""
                        )
                    )
                    _render_field_table(product.model_dump(), "Campos do cadastro")

                    if product.origem_campos:
                        st.markdown("**Origem dos campos**")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {"campo": o.campo, "origem": o.origem}
                                    for o in product.origem_campos
                                ],
                                dtype=str,
                            ),
                            hide_index=True,
                            width="stretch",
                        )

                    if product.fontes:
                        st.markdown("**Fontes web**")
                        for url in product.fontes:
                            st.markdown(f"- {url}")


def main() -> None:
    st.title("Agente IA — Cadastro por etiqueta")
    st.markdown(
        "Envie fotos de etiquetas de produtos. O sistema lê os dados visíveis "
        "e usa busca na web para completar o cadastro."
    )

    with st.sidebar:
        st.header("Configuração")
        env_key = get_api_key()
        api_key_input = st.text_input(
            "OpenRouter API Key",
            type="password",
            value="",
            help="Se vazio, usa OPENROUTER_API_KEY do ambiente/.env.",
            placeholder="sk-or-..." if not env_key else "(usando .env)",
        )
        model = st.selectbox(
            "Modelo (visão + ferramentas)",
            options=SUGGESTED_MODELS,
            index=SUGGESTED_MODELS.index(DEFAULT_MODEL)
            if DEFAULT_MODEL in SUGGESTED_MODELS
            else 0,
        )
        custom_model = st.text_input(
            "Ou informe outro modelo OpenRouter",
            value="",
            placeholder="provedor/modelo",
        )
        if custom_model.strip():
            model = custom_model.strip()

        enrich = st.checkbox(
            "Enriquecer com busca web (DuckDuckGo)",
            value=True,
            help="Desmarque para só extrair o que está na etiqueta.",
        )

        st.divider()
        st.caption(
            "Obtenha uma chave em "
            "[openrouter.ai/keys](https://openrouter.ai/keys)."
        )
        st.caption(
            "Busca web ampla (sem Wikipedia). Preferidos: "
            "cosmos.bluesoft.com.br, data.wireshape.com, carrefour.com.br."
        )

    api_key = _resolve_api_key(api_key_input)
    if not api_key:
        st.info(
            "Configure `OPENROUTER_API_KEY` no arquivo `.env` "
            "(veja `.env.example`) ou cole a chave na barra lateral."
        )

    uploaded = st.file_uploader(
        "Fotos das etiquetas",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        help="Uma foto por produto.",
    )

    run = st.button(
        "Processar etiquetas",
        type="primary",
        disabled=not uploaded or not api_key,
    )

    if run and uploaded and api_key:
        image_map: dict[str, bytes] = {}
        files: list[tuple[str, bytes]] = []
        for f in uploaded:
            data = f.getvalue()
            image_map[f.name] = data
            files.append((f.name, data))

        progress = st.progress(0.0, text="Iniciando…")
        status = st.empty()

        def on_progress(done: int, total: int, result: PipelineResult) -> None:
            progress.progress(
                done / total,
                text=f"Processando {done}/{total}: {result.filename}",
            )
            if result.error:
                status.warning(f"{result.filename}: {result.error}")
            else:
                status.caption(f"Concluído: {result.filename}")

        with st.spinner("Extraindo e enriquecendo cadastros…"):
            results = process_batch(
                files,
                model_name=model,
                api_key=api_key,
                enrich=enrich,
                on_progress=on_progress,
            )

        progress.progress(1.0, text="Concluído")
        st.session_state["last_results"] = results
        st.session_state["last_images"] = image_map

    results: list[PipelineResult] | None = st.session_state.get("last_results")
    images: dict[str, bytes] = st.session_state.get("last_images") or {}

    if results:
        st.subheader("Resultados")
        ok = sum(1 for r in results if r.product is not None)
        st.caption(f"{ok}/{len(results)} produto(s) com cadastro gerado.")

        export = [_result_to_dict(r) for r in results]
        st.download_button(
            "Baixar lote em JSON",
            data=json.dumps(export, ensure_ascii=False, indent=2),
            file_name="cadastros_etiquetas.json",
            mime="application/json",
        )

        for result in results:
            _render_result(result, images.get(result.filename))


if __name__ == "__main__":
    main()
