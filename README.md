# Agente IA — Cadastro de produtos por etiqueta

Pipeline agêntico em Python que recebe fotos de etiquetas de produtos de varejo, extrai os dados visíveis com um modelo de visão (via [OpenRouter](https://openrouter.ai)) e completa o cadastro com busca na web (DuckDuckGo), devolvendo um JSON estruturado.

Interface de entrega: **Streamlit**.

## Fluxo

1. **Extração visual** — o modelo lê a etiqueta e preenche um schema Pydantic (`LabelExtraction`). Campos ilegíveis ficam `null`.
2. **Enriquecimento agêntico** — um agente LangChain busca na web (sem Wikipedia; prioriza `cosmos.bluesoft.com.br`, `data.wireshape.com`, `carrefour.com.br`) para preencher lacunas e devolve `ProductRecord` (com origem por campo e URLs usadas).

## Requisitos

- Python 3.11+
- Conta e chave em [openrouter.ai/keys](https://openrouter.ai/keys)

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edite .env e coloque sua OPENROUTER_API_KEY
```

## Executar

```bash
streamlit run app.py
```

No app:

1. Confirme o modelo na barra lateral (padrão free: `nvidia/nemotron-3.5-super-vl:free`; também há opções pagas como Gemini Flash).
2. Envie uma ou mais fotos (`png`, `jpg`, `jpeg`, `webp`) — uma por produto.
3. Clique em **Processar etiquetas**.
4. Veja a leitura da etiqueta, o cadastro enriquecido e baixe o lote em JSON.

A chave também pode ser colada na barra lateral (sem gravar no disco).

## Estrutura

```
app.py                 # Interface Streamlit
src/
  schema.py            # LabelExtraction e ProductRecord (Pydantic)
  prompts.py           # Prompts de extração e enriquecimento
  llm.py               # ChatOpenAI → OpenRouter
  tools.py             # DuckDuckGoSearchResults
  pipeline.py          # Pipeline de duas etapas
requirements.txt
.env.example
```

## Observações

- Valores lidos na etiqueta **não** são substituídos por dados da web.
- Sem evidência confiável na busca, o campo permanece `null`.
- Uma falha em uma foto não interrompe o lote.
