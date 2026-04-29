import asyncio
import operator
from typing import Annotated, TypedDict
from langchain.messages import SystemMessage, AnyMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages  # 🔥 FIX: Sahi reducer import kiya!
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from app.core.config import settings
from tavily import TavilyClient
from ddgs import DDGS
import wikipedia
from langchain.tools import tool

llm = init_chat_model(
    model="gpt-4o", model_provider="openai", api_key=settings.OPENAI_API_KEY
)


class ResearchState(TypedDict):
    user_query: str
    niches: list[str]
    app_ideas: Annotated[list, operator.add]
    messages: Annotated[list, add_messages]


class WorkerState(TypedDict):
    niches_query: str


class ReactWorkerState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# ------------------------
# tools
# ------------------------
tavily_client = TavilyClient(api_key=settings.TAVILY_API_KEY)


@tool
def search_tavily(query: str) -> str:
    """Use this tool to perform advanced web searches for highly accurate, recent, and deep internet research."""
    print(f"🔍 Searching Tavily: {query}")
    response = tavily_client.search(query=query, search_depth="advanced", max_results=5)
    return "\n\n".join([res["content"] for res in response["results"]])


@tool
def search_duckduckgo(query: str) -> str:
    """Use this tool for general, broad web searches or when you need alternative search results from the internet."""
    print(f"🦆 Searching DuckDuckGo: {query}")
    with DDGS() as ddgs:
        results = [r["body"] for r in ddgs.text(query, max_results=5)]
    return "\n\n".join(results)


@tool
def search_wikipedia(query: str) -> str:
    """Use this tool strictly to find encyclopedic facts, historical data, or objective summaries of well-known entities, people, or concepts."""
    print(f"📚 Searching Wikipedia: {query}")
    try:
        summary = wikipedia.summary(query, sentences=3)
        return f"Wikipedia Summary: {summary}"
    except wikipedia.exceptions.PageError:
        return "Wikipedia: No specific page found for this query."
    except wikipedia.exceptions.DisambiguationError:
        return "Wikipedia: Multiple pages found, could not pick one."
    except Exception as e:
        return f"Wikipedia: Search failed due to {str(e)}."


research_tools = [search_tavily, search_duckduckgo, search_wikipedia]

worker_llm_with_tools = llm.bind_tools(research_tools)


def reasoning_node(state: ReactWorkerState):
    response = worker_llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


react_builder = StateGraph(ReactWorkerState)
react_builder.add_node("reason", reasoning_node)
react_builder.add_node("tools", ToolNode(research_tools))

react_builder.add_edge(START, "reason")
react_builder.add_conditional_edges("reason", tools_condition)
react_builder.add_edge("tools", "reason")

manual_react_worker = react_builder.compile()


# ------------------------
# graph nodes
# ------------------------
def manager(state: ResearchState):
    print("\n--- Manager: Breaking query into topics ---")

    prompt = f"The user wants app ideas for: '{state['user_query']}'. Suggest 3 distinct niches/topics to research. Return as a comma-separated list. No preamble."
    response = llm.invoke(prompt)
    niches = [n.strip() for n in response.content.split(",")]

    return {"niches": niches}


def router(state: ResearchState):
    niches = state["niches"]
    user_query = state["user_query"]
    tasks = []

    for niche in niches:
        tasks.append(
            Send(
                node="worker",
                arg=WorkerState(niches_query=f"""{user_query} in {niche}."""),
            )
        )

    return tasks


async def worker_node(
    state: WorkerState,
) -> dict:  # 🔥 FIX: Async kar diya for safe parallel execution
    query = state["niches_query"]
    print(f"\n🤖 --- Smart Worker Deployed for: {query} ---")

    prompt = (
        f"You are an App Idea Researcher. Research the niche: '{query}'. "
        "Use your tools to find current pain points, trends, or facts. "
        "You can use Wikipedia for concepts, and Tavily/DuckDuckGo for recent news. "
        "Once you have enough data, generate 1 high-quality, innovative app idea. "
        "Return ONLY the app idea. Do not include your internal thoughts in the final response."
    )

    initial_sub_state = {
        "messages": [SystemMessage(content=prompt), HumanMessage(content=query)]
    }

    # 🔥 FIX: ainvoke use kiya taaki parallel tasks overlap na hon
    final_sub_state = await manual_react_worker.ainvoke(initial_sub_state)

    final_idea = final_sub_state["messages"][-1].content
    print(f"✅ --- Worker finished research for: {query} ---")

    return {"app_ideas": [final_idea]}


def finalizer(state: ResearchState):
    print("\n--- Finalizer: Formatting final output ---")
    all_ideas = "\n\n".join(state["app_ideas"])
    prompt = f"Format the following researched app ideas into a professional, polished list for the user:\n\n{all_ideas}"
    response = llm.invoke(prompt)
    return {"messages": [AIMessage(content=response.content)]}


# ------------------------
# graph
# ------------------------
graph = StateGraph(ResearchState)
graph.add_node("manager", manager)
graph.add_node("worker", worker_node)
graph.add_node("finalizer", finalizer)

graph.add_edge(START, "manager")
graph.add_conditional_edges("manager", router)
graph.add_edge("worker", "finalizer")
workflow = graph.compile()


async def run_workflow():
    initial_state: ResearchState = {
        "user_query": "What are the best app ideas?",
        "niches": [],
        "app_ideas": [],
        "messages": [HumanMessage(content="What are the best app ideas?")],
    }
    # 🔥 FIX: ainvoke for async compatibility
    final_state = await workflow.ainvoke(initial_state)
    print("\n\n" + "=" * 50)
    print("🔥 FINAL RESULT 🔥")
    print("=" * 50)
    print(final_state["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(run_workflow())
