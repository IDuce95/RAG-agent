import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, AIMessage
from app.graph import create_graph
from app.pydantic_models import MessageRequest, MessageResponse, ChatRequest, ChatResponse
from app.kafka_producer import get_kafka_producer, shutdown_kafka_producer
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    # Startup: Initialize Kafka producer
    logger.info("Starting up API service...")
    try:
        await get_kafka_producer()
        logger.info("✓ Kafka producer initialized")
    except Exception as e:
        logger.error(f"Failed to initialize Kafka producer: {e}")

    yield

    # Shutdown: Close Kafka producer
    logger.info("Shutting down API service...")
    await shutdown_kafka_producer()
    logger.info("✓ Kafka producer closed")


app = FastAPI(
    title="RAG Agent API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

graph = create_graph()


@app.get("/")
async def root():
    return {"message": "RAG Agent API", "status": "running"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    try:
        logger.info(f"Processing message for thread: {request.thread_id}")

        # Publish user message to Kafka
        kafka_producer = await get_kafka_producer()
        await kafka_producer.publish_chat_message(
            thread_id=request.thread_id,
            user_message=request.content
        )

        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=request.content)], "use_rag": False},
            config={"configurable": {"thread_id": request.thread_id}}
        )

        response_message = result["messages"][-1]
        use_rag = result.get("use_rag", False)

        logger.info(f"Response generated. RAG used: {use_rag}")

        # Publish response to Kafka
        await kafka_producer.publish_chat_response(
            thread_id=request.thread_id,
            user_message=request.content,
            ai_response=response_message.content,
            use_rag=use_rag
        )

        return MessageResponse(
            content=response_message.content,
            use_rag=use_rag
        )
    except Exception as e:
        logger.error(f"Error processing message: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/conversation", response_model=ChatResponse)
async def chat_conversation(request: ChatRequest):
    try:
        logger.info(f"Processing conversation for thread: {request.thread_id}")

        # Get the last user message for Kafka publishing
        last_user_msg = None
        for msg in reversed(request.messages):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break

        # Publish user message to Kafka
        if last_user_msg:
            kafka_producer = await get_kafka_producer()
            await kafka_producer.publish_chat_message(
                thread_id=request.thread_id,
                user_message=last_user_msg,
                metadata={"conversation_mode": True}
            )

        messages = []
        for msg in request.messages:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        result = await graph.ainvoke(
            {"messages": messages, "use_rag": False},
            config={"configurable": {"thread_id": request.thread_id}}
        )

        response_message = result["messages"][-1]
        use_rag = result.get("use_rag", False)

        logger.info(f"Conversation response generated. RAG used: {use_rag}")

        # Publish response to Kafka
        if last_user_msg:
            await kafka_producer.publish_chat_response(
                thread_id=request.thread_id,
                user_message=last_user_msg,
                ai_response=response_message.content,
                use_rag=use_rag,
                metadata={"conversation_mode": True}
            )

        return ChatResponse(
            response=response_message.content,
            use_rag=use_rag
        )
    except Exception as e:
        logger.error(f"Error processing conversation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
