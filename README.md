# Research Assistant Agent (LangGraph)

A research agent that takes a topic, plans search queries, uses two tools, checks whether the evidence is enough, and answers with sources. It remembers the conversation across turns and across restarts.

## How it works
Graph nodes: **planner** -> **researcher** -> **evaluator** -> **responder**.
- Conditional edge 1 (after planner): a follow-up that can be answered from chat history skips research.
- Conditional edge 2 (after evaluator): if evidence is weak, go back to the researcher (max 2 rounds), otherwise respond.
- Tools: `web_search` (DuckDuckGo) and `search_docs` (keyword search over `docs/*.txt`).
- Memory: SQLite checkpointer (`agent_memory.db`), one conversation per `thread_id`.
- Error handling: if a tool fails or finds nothing, the agent records the error, keeps going with the other tool, and tells the user in the answer.

## Setup
1. Install Python 3.11 or newer.
2. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. Install packages: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add one free key: a Groq key (https://console.groq.com/keys) or a Google AI Studio key.
5. Run: `python main.py --thread demo` (use the same thread name to continue an old conversation).

## Example session
1. `What is LangGraph and why use checkpointers?` (plans, searches, cites sources)
2. `Summarize that in one sentence.` (uses saved state, no new search)
3. `How does this relate to ERP or MES systems?` (researches again)
4. Quit, restart with the same `--thread`, then ask `What did we discuss earlier?` (state persisted)

## Tests and diagram
- Offline tests with a fake model (no key or internet needed): `python -m tests.test_graph`
- Architecture diagram: `python make_diagram.py`, then paste the output into https://mermaid.live

## Project layout
`main.py` (command-line chat), `agent/graph.py` (nodes and edges), `agent/state.py`, `agent/tools.py`, `agent/llm.py`, `docs/` (local documents), `tests/`.