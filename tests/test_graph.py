"""Offline tests: fake model, no API key or internet needed.  Run: python -m tests.test_graph"""
import json
from types import SimpleNamespace

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

import agent.tools as tools
from agent.graph import build_graph


class FakeLLM:
    """Returns canned answers depending on which node is asking."""
    def __init__(self):
        self.eval_calls = 0

    def invoke(self, prompt):
        if prompt.startswith("You plan research"):
            if "Latest question: summarize that" in prompt:
                return SimpleNamespace(content=json.dumps({"needs_research": False, "sub_questions": []}))
            return SimpleNamespace(content=json.dumps({"needs_research": True, "sub_questions": ["what is langgraph"]}))
        if prompt.startswith("Is this evidence"):
            self.eval_calls += 1
            return SimpleNamespace(content=json.dumps({"decision": "more" if self.eval_calls == 1 else "enough", "extra_query": "langgraph state"}))
        return SimpleNamespace(content="LangGraph builds agent graphs [1]." if "Evidence:\n(none)" not in prompt else "From earlier: LangGraph builds graphs.")


def fake_web_search(query):
    raise RuntimeError("network down")  # simulates the error case


def run():
    tools.TOOLS["web_search"] = SimpleNamespace(invoke=lambda a: fake_web_search(a["query"]))
    app = build_graph(llm=FakeLLM(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}

    out = app.invoke({"messages": [HumanMessage(content="What is LangGraph?")]}, cfg)
    print(out["messages"][-1].content, "\n")
    assert "docs/langgraph_overview.txt" in out["messages"][-1].content   # fallback worked + source cited
    assert "web_search failed" in out["messages"][-1].content             # error reported honestly
    assert out["loops"] == 2                                               # conditional loop happened

    out = app.invoke({"messages": [HumanMessage(content="summarize that")]}, cfg)
    assert len(out["messages"]) == 4                                       # state kept across turns
    assert out["needs_research"] is False                                  # skipped research path
    print(out["messages"][-1].content, "\nAll tests passed.")


if __name__ == "__main__":
    run()
