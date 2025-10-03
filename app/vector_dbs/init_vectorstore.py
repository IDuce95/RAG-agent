import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.tools import load_config
from app.vector_dbs.faiss import create_faiss_vectorstore
from app.vector_dbs.qdrant import create_qdrant_vectorstore
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def init_faiss():
    logger.info("=" * 60)
    logger.info("Initializing FAISS vector store...")
    logger.info("=" * 60)
    try:
        _ = create_faiss_vectorstore()
        logger.info("✅ FAISS vector store initialized successfully!")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to initialize FAISS: {e}")
        return False


def init_qdrant():
    logger.info("=" * 60)
    logger.info("Initializing Qdrant vector store...")
    logger.info("=" * 60)
    try:
        _ = create_qdrant_vectorstore()
        logger.info("✅ Qdrant vector store initialized successfully!")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to initialize Qdrant: {e}")
        return False


def main():
    config = load_config()
    vector_db_type = config["vector_db"]["type"]

    logger.info(f"Configured vector DB type: {vector_db_type}")

    if len(sys.argv) > 1:
        db_type = sys.argv[1].lower()
    else:
        db_type = vector_db_type

    if db_type == "faiss":
        success = init_faiss()
    elif db_type == "qdrant":
        success = init_qdrant()
    elif db_type == "all":
        logger.info("Initializing both FAISS and Qdrant...")
        faiss_success = init_faiss()
        qdrant_success = init_qdrant()
        success = faiss_success and qdrant_success
    else:
        logger.error(f"Unknown vector DB type: {db_type}")
        logger.info("Usage: python app/vector_dbs/init_vectorstore.py [faiss|qdrant|all]")
        sys.exit(1)

    if success:
        logger.info("=" * 60)
        logger.info("✅ Vector store initialization completed!")
        logger.info("=" * 60)
        sys.exit(0)
    else:
        logger.error("=" * 60)
        logger.error("❌ Vector store initialization failed!")
        logger.error("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
