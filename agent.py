import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from tools import ALL_TOOLS

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(ALL_TOOLS)
tools_by_name = {t.name: t for t in ALL_TOOLS}


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def llm_node(state: AgentState):
    system = SystemMessage(
        content=(
            "You are a Smart Research and Task Agent for the Study & AI/ML domain. "
            "Use your tools carefully to search real-time news with links, look up concepts on Wikipedia, "
            "perform safe calculations, check the current date/time, manage notes, and create study plans."
        )
    )
    response = llm_with_tools.invoke([system] + state["messages"])
    return {"messages": [response]}


def tool_node(state: AgentState):
    results = []
    last_msg = state["messages"][-1]
    for call in last_msg.tool_calls:
        tool = tools_by_name[call["name"]]
        output = tool.invoke(call["args"])
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: AgentState):
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tools"
    return END


# Build LangGraph workflow
builder = StateGraph(AgentState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "llm")
agent = builder.compile()

if __name__ == "__main__":
    print("Smart Research & Task Agent ready! Type 'exit' to quit.\n")
    history = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        history.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": history})
        history = result["messages"]
        print(f"\nAgent: {history[-1].content}\n")
