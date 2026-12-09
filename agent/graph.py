"""The LangGraph workflow: planner -> researcher -> evaluator -> responder.

Conditional edges:
  1. After the planner: research is needed? yes -> researcher, no -> responder.
  2. After the evaluator: evidence enough (or loop limit reached)? yes -> responder, no -> researcher.
"""
import json
import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agent.llm import get_llm, text_of
from agent.state import AgentState
from agent.tools import call_tool

MAX_LOOPS = 2  # maximum research rounds per question


def _history(state: AgentState, limit: int = 6) -> str:
    """Last few chat messages as plain text, so the model understands follow-up questions."""
    lines = []
    for m in state.get("messages", [])[-limit:]:
        role = "User" if m.type == "human" else "Assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    """Pull the first JSON object out of the model's reply. Returns {} if it cannot."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def build_graph(llm=None, checkpointer=None):
    llm = llm or get_llm()

    # ---------- Node 1: planner ----------
    def planner(state: AgentState) -> dict:
        """Reads the question and chat history, decides if research is needed, and plans sub-questions."""
        question = state["messages"][-1].content
        prompt = (
            "You plan research. Given the chat history and the latest question, reply with JSON only:\n"
            '{"needs_research": true/false, "sub_questions": ["...", "..."]}\n'
            "Default to needs_research=true. Use false only when the user just asks to rephrase, "
            "summarize or explain the earlier answer. Sub-questions must be search queries about the topic, never questions to the user. Use at most 3.\n\n"
            f"Chat history:\n{_history(state)}\n\nLatest question: {question}"
        )
        data = _parse_json(text_of(llm.invoke(prompt)))
        plan = data.get("sub_questions") or [question]  # fallback if the model gave bad JSON
        return {
            "question": question,
            # the first question of a conversation always needs research (nothing to reuse yet)
            "needs_research": bool(data.get("needs_research", True)) or len(state["messages"]) < 3,
            "plan": plan[:3],
            "sources": [],  # fresh evidence for each new question
            "errors": [],
            "loops": 0,
            "extra_query": "",
        }

    # ---------- Node 2: researcher ----------
    def researcher(state: AgentState) -> dict:
        """Runs both tools for each query. If web search fails, records the error and keeps going."""
        queries = list(state["plan"]) if state["loops"] == 0 else [state["extra_query"]]
        sources, errors = list(state.get("sources", [])), list(state.get("errors", []))
        seen = {s["source"] + s["snippet"] for s in sources}

        for q in queries:
            for tool_name in ("web_search", "search_docs"):
                try:
                    results = call_tool(tool_name, q)
                except Exception as exc:  # error case handled gracefully
                    errors.append(f"{tool_name} failed for '{q}': {exc}")
                    continue
                for r in results:
                    key = r["source"] + r["snippet"]
                    if key not in seen:
                        seen.add(key)
                        sources.append({**r, "id": len(sources) + 1, "tool": tool_name})
        return {"sources": sources, "errors": errors, "loops": state["loops"] + 1}

    # ---------- Node 3: evaluator ----------
    def evaluator(state: AgentState) -> dict:
        """Decides if the evidence is enough to answer. This drives the conditional edge."""
        if not state["sources"]:
            return {"decision": "more", "extra_query": state["question"] + " overview"}
        evidence = "\n".join(f"[{s['id']}] {s['snippet'][:200]}" for s in state["sources"])
        prompt = (
            "Is this evidence enough to answer the question? Reply with JSON only:\n"
            '{"decision": "enough" or "more", "extra_query": "a better search query if more"}\n\n'
            f"Question: {state['question']}\nEvidence:\n{evidence}"
        )
        data = _parse_json(text_of(llm.invoke(prompt)))
        decision = data.get("decision", "enough")
        return {"decision": decision, "extra_query": data.get("extra_query") or state["question"]}

    # ---------- Node 4: responder ----------
    def responder(state: AgentState) -> dict:
        """Writes the final answer, cites sources, and mentions any tool errors honestly."""
        sources = state.get("sources", [])
        evidence = "\n".join(f"[{s['id']}] ({s['source']}) {s['snippet']}" for s in sources)
        prompt = (
            "Answer the question clearly in a short paragraph or two. Use only the evidence below "
            "and the chat history. Cite evidence with [number] only if evidence is listed; if there is none, answer from the chat history without [number] citations. If the evidence is thin, say so.\n\n"
            f"Chat history:\n{_history(state)}\n\nQuestion: {state['question']}\n\nEvidence:\n{evidence or '(none)'}"
        )
        answer = text_of(llm.invoke(prompt)).strip()
        if sources:
            answer += "\n\nSources:\n" + "\n".join(f"[{s['id']}] {s['title']} - {s['source']}" for s in sources)
        if state.get("errors"):
            answer += "\n\nNote: some tools had problems, so results may be limited:\n- " + "\n- ".join(state["errors"])
        return {"messages": [AIMessage(content=answer)]}

    # ---------- Conditional edge functions ----------
    def after_planner(state: AgentState) -> str:
        return "researcher" if state["needs_research"] else "responder"

    def after_evaluator(state: AgentState) -> str:
        if state["decision"] == "more" and state["loops"] < MAX_LOOPS:
            return "researcher"
        return "responder"

    # ---------- Wire the graph ----------
    g = StateGraph(AgentState)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("evaluator", evaluator)
    g.add_node("responder", responder)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", after_planner, ["researcher", "responder"])
    g.add_edge("researcher", "evaluator")
    g.add_conditional_edges("evaluator", after_evaluator, ["researcher", "responder"])
    g.add_edge("responder", END)

    if checkpointer is None:  # SQLite file keeps state even after the program restarts
        checkpointer = SqliteSaver(sqlite3.connect("agent_memory.db", check_same_thread=False))
    return g.compile(checkpointer=checkpointer)