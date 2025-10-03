import logging
from langchain_core.tools import tool
from app.tools import load_config
from app.vector_dbs.faiss import get_faiss_retriever
from app.vector_dbs.qdrant import get_qdrant_retriever

logger = logging.getLogger(__name__)


@tool
async def search_langchain_docs(query: str) -> str:
    """Search LangChain documentation using RAG.

    This tool searches through the LangChain documentation using a vector database
    retriever to find relevant information based on the user's query.

    Args:
        query: The search query to find relevant LangChain documentation.

    Returns:
        A formatted string containing the number of documents found and their content.
    """
    config = load_config()

    vector_db_type = config["vector_db"]["type"]

    logger.info(f"Searching LangChain docs with vector_db type: {vector_db_type}")

    if vector_db_type == "faiss":
        retriever = get_faiss_retriever()
    elif vector_db_type == "qdrant":
        retriever = get_qdrant_retriever()
    else:
        logger.error(f"Unknown vector_db type: {vector_db_type}")
        raise ValueError(f"Unknown vector_db type: {vector_db_type}")

    docs = await retriever.ainvoke(query)

    logger.info(f"Found {len(docs)} relevant documents for query: {query}")

    context = "\n\n".join([doc.page_content for doc in docs])

    return f"Found {len(docs)} relevant documents:\n\n{context}"
