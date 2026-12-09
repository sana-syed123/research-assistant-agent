"""Command-line chat with the research agent.

Run:  python main.py              (new conversation)
      python main.py --thread abc (continue conversation 'abc', even after restarting)
"""
import argparse

from langchain_core.messages import HumanMessage

from agent.graph import build_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="demo", help="conversation id; same id = same memory")
    args = parser.parse_args()

    app = build_graph()
    config = {"configurable": {"thread_id": args.thread}}
    print(f"Research assistant ready (thread: {args.thread}). Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        # stream_mode="updates" lets us print which node just ran (useful in the demo video)
        for update in app.stream({"messages": [HumanMessage(content=question)]}, config, stream_mode="updates"):
            for node, out in update.items():
                if node == "planner":
                    print(f"  [planner] research needed: {out['needs_research']}, plan: {out['plan']}")
                elif node == "researcher":
                    print(f"  [researcher] sources collected: {len(out['sources'])}, errors: {len(out['errors'])}")
                elif node == "evaluator":
                    print(f"  [evaluator] decision: {out['decision']}")
                elif node == "responder":
                    print(f"\nAssistant: {out['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
