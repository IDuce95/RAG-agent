import logging
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from app.tools import load_config

logger = logging.getLogger(__name__)


def create_qdrant_vectorstore():
    config = load_config()

    embeddings = OpenAIEmbeddings(
        model=config["embeddings"]["model"]
    )

    client = QdrantClient(
        host=config["vector_db"]["qdrant"]["host"],
        port=config["vector_db"]["qdrant"]["port"]
    )

    collection_name = config["vector_db"]["qdrant"]["collection_name"]

    collections = client.get_collections().collections
    collection_exists = any(c.name == collection_name for c in collections)

    if collection_exists:
        logger.info(f"Loading existing Qdrant collection: {collection_name}")
        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings
        )
        logger.info("Qdrant collection loaded successfully")
        return vectorstore

    logger.warning(f"Qdrant collection '{collection_name}' not found. Creating new collection...")
    logger.warning("This will take 2-5 minutes and may cost money (OpenAI embeddings)!")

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

    logger.info("Creating embeddings and Qdrant collection (this may take a while)...")
    vectorstore = QdrantVectorStore.from_documents(
        splits,
        embeddings,
        url=f"http://{config['vector_db']['qdrant']['host']}:{config['vector_db']['qdrant']['port']}",
        collection_name=collection_name,
        force_recreate=True
    )
    logger.info("Qdrant collection created successfully")

    return vectorstore


def get_qdrant_retriever():
    config = load_config()
    vectorstore = create_qdrant_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": config["retrieval"]["top_k"]
        }
    )

    return retriever
