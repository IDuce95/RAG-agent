import logging
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.tools import load_config

logger = logging.getLogger(__name__)


def create_faiss_vectorstore():
    config = load_config()

    embeddings = OpenAIEmbeddings(
        model=config["embeddings"]["model"]
    )

    index_path = config["vector_db"]["faiss"]["index_path"]

    if Path(index_path).exists():
        logger.info(f"Loading existing FAISS index from: {index_path}")
        vectorstore = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info("FAISS index loaded successfully")
        return vectorstore

    logger.warning(f"FAISS index not found at {index_path}. Creating new index...")
    logger.warning("This will take 10-30 minutes and may cost money (OpenAI embeddings)!")

    docs_path = config["documents"]["docs_path"]
    logger.info(f"Loading documents from: {docs_path}")
    loader = DirectoryLoader(
        docs_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    documents = loader.load()
    logger.info(f"Loaded {len(documents)} documents")

    logger.info("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["documents"]["chunk_size"],
        chunk_overlap=config["documents"]["chunk_overlap"],
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    splits = text_splitter.split_documents(documents)
    logger.info(f"Created {len(splits)} chunks")

    logger.info("Creating embeddings and FAISS index (this may take a while)...")
    vectorstore = FAISS.from_documents(splits, embeddings)

    logger.info(f"Saving FAISS index to: {index_path}")
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(index_path)
    logger.info("FAISS index saved successfully")

    return vectorstore


def get_faiss_retriever():
    config = load_config()
    vectorstore = create_faiss_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": config["retrieval"]["top_k"],
            "score_threshold": config["retrieval"]["score_threshold"]
        }
    )

    return retriever
