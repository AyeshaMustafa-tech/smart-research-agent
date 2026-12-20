import ast
import json
import operator
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import wikipedia
from langchain_core.tools import tool
from tavily import TavilyClient

NOTES_FILE = "notes.json"

# 1. Tavily Search (Real-time info with source links)
@tool
def tavily_search(query: str) -> str:
    """Search the web for real-time news and return summaries with source URLs."""
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    res = client.search(query=query, max_results=3)
    output = []
    for r in res.get("results", []):
        output.append(f"- {r['title']}\n  URL: {r['url']}\n  Summary: {r['content'][:250]}")
    return "\n\n".join(output) if output else "No results found."


# 2. Wikipedia (Background knowledge)
@tool
def wikipedia_lookup(topic: str) -> str:
    """Get background knowledge and summary of a concept from Wikipedia."""
    try:
        return wikipedia.summary(topic, sentences=4, auto_suggest=True)
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Topic is ambiguous. Options: {', '.join(e.options[:5])}"
    except Exception as e:
        return f"Wikipedia lookup error: {e}"


# 3. Safe Calculator (NO unrestricted eval())
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}

def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported mathematical expression.")

@tool
def calculator(expression: str) -> str:
    """Safely evaluate multi-step arithmetic expressions (e.g., '(31 - 20) * 2 + 5')."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree.body))
    except Exception as e:
        return f"Calculation error: {e}"


# 4. Date and Time (Any timezone)
@tool
def get_datetime(timezone: str = "Asia/Karachi") -> str:
    """Return the current date, time, and day of the week for any IANA timezone (e.g., 'Asia/Karachi', 'UTC', 'America/New_York')."""
    try:
        now = datetime.now(ZoneInfo(timezone))
        return now.strftime("%A, %Y-%m-%d %H:%M:%S %Z")
    except Exception as e:
        return f"Invalid timezone '{timezone}': {e}"


# 5. Notes Manager (Save, List, Search, Delete)
def _load_notes() -> list:
    if not os.path.exists(NOTES_FILE):
        return []
    with open(NOTES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_notes(notes: list) -> None:
    with open(NOTES_FILE, "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=2)

@tool
def notes_manager(action: str, title: str = "", content: str = "", query: str = "") -> str:
    """Manage notes. action must be one of: 'save', 'list', 'search', 'delete'."""
    notes = _load_notes()
    action = action.lower().strip()

    if action == "save":
        if not title or not content:
            return "Error: 'title' and 'content' are required to save a note."
        notes.append({"title": title, "content": content, "timestamp": datetime.now().isoformat()})
        _save_notes(notes)
        return f"Saved note: '{title}'"

    if action == "list":
        if not notes:
            return "No notes found."
        return "\n".join([f"- {n['title']}: {n['content'][:100]}..." for n in notes])

    if action == "search":
        matches = [n for n in notes if query.lower() in n["title"].lower() or query.lower() in n["content"].lower()]
        if not matches:
            return f"No notes matching '{query}'."
        return "\n".join([f"- {n['title']}: {n['content']}" for n in matches])

    if action == "delete":
        new_notes = [n for n in notes if n["title"].lower() != title.lower()]
        if len(new_notes) == len(notes):
            return f"No note found with title '{title}'."
        _save_notes(new_notes)
        return f"Deleted note: '{title}'"

    return "Invalid action. Use 'save', 'list', 'search', or 'delete'."


# 6. Custom Domain Tool (Study Domain: Study Session Planner)
@tool
def study_pomodoro_planner(topic: str, total_minutes: int = 120) -> str:
    """Create a structured Pomodoro study schedule for a given topic and total minutes."""
    sessions = total_minutes // 30  # 25 min study + 5 min break
    if sessions < 1:
        return "Please enter at least 30 minutes to generate a Pomodoro plan."
    return (
        f"Study Plan for '{topic}' ({total_minutes} mins):\n"
        f"- {sessions} Pomodoro blocks of 25 mins focused study + 5 mins break each\n"
        f"- Final review: spend the last 10 mins writing a summary in your notes."
    )


ALL_TOOLS = [
    tavily_search,
    wikipedia_lookup,
    calculator,
    get_datetime,
    notes_manager,
    study_pomodoro_planner,
]