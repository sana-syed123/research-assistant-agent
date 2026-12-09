"""Prints the graph as a Mermaid diagram. Paste the output into https://mermaid.live to get an image for your write-up."""
from langgraph.checkpoint.memory import MemorySaver
from agent.graph import build_graph

class _Dummy:  # no API key needed just to draw the graph
    def invoke(self, p): ...

print(build_graph(llm=_Dummy(), checkpointer=MemorySaver()).get_graph().draw_mermaid())
