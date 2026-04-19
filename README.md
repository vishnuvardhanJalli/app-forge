# App Forge

Turn a plain-English prompt into a small web app: **plan → architect → code**, with files written under `generated_project/`.

## Stack

- Python 3.14+
- [LangGraph](https://github.com/langchain-ai/langgraph) + LangChain
- [Groq](https://console.groq.com) and/or [Ollama](https://ollama.com) for LLMs
- FastAPI + SSE for the optional web UI

## Setup

```bash
cd App-forge
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install .
```

Copy env template:

```bash
cp .env.example .env
# Edit .env — set GROQ_API_KEY and/or Ollama settings
```

## Run (CLI)

```bash
python main.py
```

## Run (web UI)

```bash
python server.py
```

Open [http://localhost:8000](http://localhost:8000).

## Output

Generated files appear in `generated_project/` (created on first write).

## License

MIT (or your choice — update this line when you publish).
