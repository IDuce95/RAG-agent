import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, AIMessage
from app.graph import create_graph
from app.pydantic_models import MessageRequest, MessageResponse, ChatRequest, ChatResponse
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Agent API", version="1.0.0")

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

        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=request.content)], "use_rag": False},
            config={"configurable": {"thread_id": request.thread_id}}
        )

        response_message = result["messages"][-1]
        use_rag = result.get("use_rag", False)

        logger.info(f"Response generated. RAG used: {use_rag}")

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
