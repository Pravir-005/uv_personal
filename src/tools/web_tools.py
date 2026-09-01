from ddgs import DDGS
from src.tools.registry import register_tool

@register_tool("web_search", risk="safe")
def web_search(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"

    if not results:
        return f"No results found for: {query}"

    lines = []
    for i, r in enumerate(results):
        title = r.get("title", "")
        body = r.get("body", "")
        lines.append(f"{i+1}. {title} — {body}")

    return "\n".join(lines)
