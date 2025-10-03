from typing import Annotated, List
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from pydantic import BaseModel, Field


class State(TypedDict):
    messages: Annotated[list, add_messages]
    use_rag: bool


class RAGDecision(BaseModel):
    use_rag: bool = Field(
        description="True if the question is about LangChain framework, libraries, or concepts. False otherwise."
    )
    reasoning: str = Field(
        description="Brief explanation of why RAG should or should not be used."
    )


class MessageRequest(BaseModel):
    content: str
    thread_id: str = "default"


class MessageResponse(BaseModel):
    content: str
    use_rag: bool


class ChatRequest(BaseModel):
    messages: List[dict]
    thread_id: str = "default"


class ChatResponse(BaseModel):
    response: str
    use_rag: bool
