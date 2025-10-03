import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.tools import load_config
from app.pydantic_models import State, RAGDecision
from app.rag import search_langchain_docs
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


async def should_use_rag(state: State) -> str:
    config = load_config()
    llm = ChatOpenAI(
        model=config["llm"]["model"],
        temperature=0
    )

    structured_llm = llm.with_structured_output(RAGDecision)

    last_message = state["messages"][-1]

    decision_prompt = f"""Determine if the following question is about LangChain framework, libraries, or concepts.

Question: {last_message.content}"""

    decision: RAGDecision = await structured_llm.ainvoke([HumanMessage(content=decision_prompt)])

    logger.info(f"RAG decision: use_rag={decision.use_rag}, reasoning={decision.reasoning}")

    if decision.use_rag:
        return "use_rag"
    else:
        return "direct_answer"


async def call_rag_tool(state: State) -> State:
    state["use_rag"] = True
    return state


async def call_model(state: State) -> State:
    config = load_config()

    llm = ChatOpenAI(
        model=config["llm"]["model"],
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"]
    )

    if state.get("use_rag", False):
        last_message = state["messages"][-1]
        logger.info(f"Using RAG for query: {last_message.content}")
        rag_context = await search_langchain_docs.ainvoke({"query": last_message.content})

        enhanced_messages = state["messages"][:-1] + [
            HumanMessage(content=f"{last_message.content}\n\nContext from documentation:\n{rag_context}")
        ]

        response = await llm.ainvoke(enhanced_messages)
    else:
        logger.info("Answering directly without RAG")
        response = await llm.ainvoke(state["messages"])

    return {"messages": [response], "use_rag": state.get("use_rag", False)}


def create_graph():
    workflow = StateGraph(State)

    workflow.add_node("decide", lambda s: s)
    workflow.add_node("rag_retrieval", call_rag_tool)
    workflow.add_node("agent", call_model)

    workflow.set_entry_point("decide")

    workflow.add_conditional_edges(
        "decide",
        should_use_rag,
        {
            "use_rag": "rag_retrieval",
            "direct_answer": "agent"
        }
    )

    workflow.add_edge("rag_retrieval", "agent")
    workflow.add_edge("agent", END)

    memory = MemorySaver()

    app = workflow.compile(checkpointer=memory)

    return app
