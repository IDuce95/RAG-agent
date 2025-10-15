import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.tools import load_config
from app.pydantic_models import State, RAGDecision
from app.rag import search_langchain_docs
from app.redis_cache import SemanticCache
from app.kafka_producer import get_kafka_producer
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Initialize cache lazily to avoid connection issues at import time
_semantic_cache = None


def get_semantic_cache() -> SemanticCache:
    global _semantic_cache
    if _semantic_cache is None:
        _semantic_cache = SemanticCache(similarity_threshold=0.85)
    return _semantic_cache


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
    last_message = state["messages"][-1]
    user_prompt = last_message.content

    semantic_cache = get_semantic_cache()

    logger.info(f"Checking semantic cache for: '{user_prompt[:50]}...'")
    cached_response = await semantic_cache.get(user_prompt)

    if cached_response:
        logger.info("✓ Using cached response (semantic match found)")
        response = AIMessage(content=cached_response)
        return {"messages": [response], "use_rag": state.get("use_rag", False)}

    logger.info("✗ Cache miss - generating new response via LLM")

    llm = ChatOpenAI(
        model=config["llm"]["model"],
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"]
    )

    if state.get("use_rag", False):
        logger.info(f"Using RAG for query: {user_prompt}")
        rag_context = await search_langchain_docs.ainvoke({"query": user_prompt})

        # Extract document count from RAG context
        docs_found = 0
        if "Found" in rag_context and "relevant documents" in rag_context:
            try:
                docs_found = int(rag_context.split("Found ")[1].split(" relevant")[0])
            except (ValueError, IndexError):
                docs_found = 0

        # Publish RAG query event to Kafka
        try:
            kafka_producer = await get_kafka_producer()
            await kafka_producer.publish_rag_query(
                thread_id="default",  # Can be extracted from config if available
                query=user_prompt,
                documents_found=docs_found
            )
        except Exception as e:
            logger.error(f"Failed to publish RAG query event: {e}")

        enhanced_messages = state["messages"][:-1] + [
            HumanMessage(content=f"{user_prompt}\n\nContext from documentation:\n{rag_context}")
        ]

        response = await llm.ainvoke(enhanced_messages)
    else:
        logger.info("Answering directly without RAG")
        response = await llm.ainvoke(state["messages"])

    await semantic_cache.set(user_prompt, response.content)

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
