# Research Assistant Agent: Write-up

## 1. Architecture

The agent is a LangGraph state graph with four nodes and two conditional edges. A SQLite checkpointer saves the state after every step, so each conversation (a `thread_id`) can continue across turns and across restarts.

```mermaid
flowchart TD
    S([start]) --> P[planner]
    P -->|research needed| R[researcher]
    P -->|answer from chat history| A[responder]
    R --> E[evaluator]
    E -->|more evidence, max 2 rounds| R
    E -->|enough| A
    A --> X([end])
```

- **planner**: reads the question and chat history, decides whether research is needed, and writes up to three search queries.
- **researcher**: runs two tools, `web_search` (DuckDuckGo) and `search_docs` (keyword search over local files in `docs/`). Every result carries its source (URL or file name).
- **evaluator**: asks the model whether the evidence is enough. If not, it proposes a better query and the graph loops back to the researcher.
- **responder**: writes the answer, cites sources as `[1]`, `[2]`, appends the source list, and reports any tool errors honestly.

State (`agent/state.py`) holds the message history, plan, collected sources, loop counter, evaluator decision and tool errors. Messages use LangGraph's `add_messages` reducer, so history accumulates across turns.

## 2. Design decisions and trade-offs

**Two conditional edges.** After the planner, a follow-up such as "summarize that" skips research and goes straight to the responder. After the evaluator, weak evidence sends the graph back to the researcher. The loop is capped at two rounds so cost and time stay bounded; the trade-off is that a hard question may get a thinner answer.

**Simple tool mechanism.** Tools are plain Python functions wrapped with `@tool` and called through a small registry (`call_tool`). Both tools run for every query. This is easy to read and test, but the model does not choose tools itself through native function calling, and running both tools costs a little extra time.

**Errors do not stop the run.** If a tool raises an error or finds nothing, the researcher records the message and carries on with the other tool. The final answer then includes a note about what failed. During testing, web search sometimes returned "no results" for a query, and the agent still answered from the remaining sources.

**SQLite checkpointer.** Memory survives a restart, which in-memory storage would not. The trade-off is one database file per project, which is excluded from Git.

**Model by environment variable.** `agent/llm.py` uses Groq (`openai/gpt-oss-120b`) when a Groq key is set, and Google Gemini otherwise, so the model can be swapped without touching the graph.

**Prompted JSON instead of structured output.** The planner and evaluator ask the model for JSON and parse it, with safe fallbacks if the output is malformed. This works with any model but is less strict than schema-enforced output.

**Testing.** An offline test (`python -m tests.test_graph`) uses a fake model and a failing web tool. It checks the research loop, the fallback after a tool failure, source citation, and memory across two turns, with no API key or internet needed.

## 3. What I would improve with more time

- Use native tool calling so the model decides which tool to use, instead of always running both.
- Replace keyword matching in `search_docs` with embeddings and a vector store, and add a reranking step.
- Use schema-enforced structured output for the planner and evaluator.
- Check that cited claims actually appear in the cited source, and filter out advertisement links from search results.
- Add streaming of the final answer, and automated tests against a real model.
- Add a short-term summary of old turns so long conversations do not grow the prompt.

## 4. One challenge and how I solved it

**The planner skipped research on the very first question.** The planner prompt let the model set `needs_research` to false when it thought the answer was already known. On the first question of a new conversation the model chose false, so no tools ran and the agent answered that it had no evidence. I fixed it in two ways: the planner prompt now defaults to research and allows skipping only for rephrasing or summarizing requests, and the code forces research whenever the conversation has no earlier answer to reuse. After the change, the first question triggered the full plan, search and evaluate flow, while "Summarize that" correctly skipped research.
