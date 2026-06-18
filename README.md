# PDF Summarizer

A RAG (Retrieval-Augmented Generation) app for asking questions about PDF study material. Upload a PDF, it gets chunked and embedded into a Chroma vector store, and you can ask questions answered using Mistral via LangChain.

## Features

- PDF ingestion and chunking (`langchain_text_splitters`)
- Local embeddings via HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
- Vector storage with Chroma
- Question answering with Mistral (`ChatMistralAI`)
- Streamlit UI (`app.py`) and CLI entrypoint (`main.py`)

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your API keys:

```
MISTRAL_API_KEY=your_key_here
HUGGINGFACEHUB_API_TOKEN=your_key_here
OLLAMA_API_KEY=your_key_here
```

## Usage

### CLI

```bash
python main.py
```

### Streamlit UI

```bash
streamlit run app.py
```

## Configuration

Settings such as chunk size, embedding model, retriever type, and LLM model are in [config.yaml](config.yaml).
