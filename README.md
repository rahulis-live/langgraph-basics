## learnlanggraph

AI search-and-summarize apps built with LangGraph + LangChain, using Google Gemini and Tavily. The project showcases production-style agentic workflows, lightweight memory, and Streamlit UIs.

## What this demonstrates
- **Agentic orchestration**: Clear graph of steps (search → fetch → summarize → aggregate) via LangGraph.
- **LLM tool use**: Tavily web search + Trafilatura extraction + Gemini summarization.
- **Memory patterns**:
  - `stmainproj.py`: baseline pipeline.
  - `statebmmainproj.py`: session memory and context-aware answers.
  - `checkpmmainproj.py`: checkpointed memory via LangGraph `MemorySaver`.
- **Developer ergonomics**: `.env`-driven config, `uv` for fast, reproducible environments.

## Why it matters
- Converts noisy web pages into concise, explainable summaries.
- Shows how to structure LLM apps beyond single prompts: state, tools, and memory.
- Ready to extend into RAG, evaluators, or multi-agent systems.

## Tech stack
- Python 3.13+, Streamlit
- LangGraph, LangChain
- Google Gemini (via `langchain-google-genai`)
- Tavily Search
- Trafilatura (content extraction)
- `uv` for dependency management

## Repo layout
- `searchproj/stmainproj.py`: baseline Streamlit app.
- `searchproj/statebmmainproj.py`: adds session memory + “Ask with Memory”.
- `searchproj/checkpmmainproj.py`: graph compiled with `MemorySaver`.
- `main.py`: minimal entrypoint.
- Notebooks in `basicChatbot`, `Multiagent`, `Debugging`, and `searchproj`.

## Quick start (Windows / uv)
1) Create `.env` at repo root:
```
GOOGLE_API_KEY=your_google_key
TAVILY_API_KEY=your_tavily_key
```
2) Install and run:
```
uv sync
uv run streamlit run searchproj/stmainproj.py
```
Other variants:
```
uv run streamlit run searchproj/statebmmainproj.py
uv run streamlit run searchproj/checkpmmainproj.py
```

## How it works
- Search recent links with Tavily.
- Fetch HTML and extract clean text with Trafilatura.
- Summarize each article with Gemini, then produce an aggregated summary.
- Memory variants:
  - Session memory with `st.session_state` for contextual Q&A.
  - Persistent-like behavior via LangGraph checkpointer and `thread_id`.

## Extensibility ideas
- Plug in RAG over a local corpus.
- Add evaluation with LangSmith.
- Swap LLM/provider or add tools (e.g., news APIs, PDFs).
- Caching and retries for more robust fetching.

## Contact
If you’d like a deeper walkthrough of the architecture or trade-offs, I’m happy to demo and discuss how this pattern scales in production.
```
