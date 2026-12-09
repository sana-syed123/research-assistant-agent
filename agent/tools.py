"""Two simple tools. Each returns a list of results with a source attached."""
import re
from pathlib import Path

from langchain_core.tools import tool

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


@tool
def web_search(query: str) -> list[dict]:
    """Search the web (DuckDuckGo) and return titles, URLs and snippets."""
    from ddgs import DDGS  # imported here so the rest of the app works even if it is missing

    results = DDGS().text(query, max_results=8)
    # keep only results with a real web address, then take the first 3
    results = [r for r in (results or []) if str(r.get("href", "")).startswith("http") and "aclick" not in str(r.get("href", ""))][:3]
    if not results:
        raise RuntimeError("web search returned no results")
    return [
        {"title": r.get("title", ""), "source": r.get("href", ""), "snippet": r.get("body", "")[:300]}
        for r in results
    ]


@tool
def search_docs(query: str) -> list[dict]:
    """Keyword search over the local text files in the docs/ folder."""
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    scored = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            score = len(words & set(re.findall(r"[a-z0-9]+", line.lower())))
            if score:
                scored.append((score, {"title": path.name, "source": f"docs/{path.name}", "snippet": line.strip()}))
    scored.sort(key=lambda x: -x[0])
    return [item for _, item in scored[:2]]


# Simple tool registry: the researcher node calls tools by name.
TOOLS = {"web_search": web_search, "search_docs": search_docs}


def call_tool(name: str, query: str) -> list[dict]:
    """Call a tool by name. Raises on failure, so the caller can handle the error."""
    return TOOLS[name].invoke({"query": query}) or []  # never return None