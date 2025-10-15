import logging
import json
from datetime import datetime
from typing import Optional, Any
from aiokafka import AIOKafkaProducer
from app.tools import load_config

logger = logging.getLogger(__name__)


class KafkaEventProducer:
    """
    Kafka producer for publishing chat events to various topics.

    Events published:
    - chat-messages: User messages
    - chat-responses: AI responses
    - rag-queries: RAG-specific queries
    """

    def __init__(self):
        config = load_config()
        self.bootstrap_servers = config["kafka"]["bootstrap_servers"]
        self.topics = config["kafka"]["topics"]
        self.producer: Optional[AIOKafkaProducer] = None
        logger.info(f"Kafka producer initialized with servers: {self.bootstrap_servers}")

    async def start(self):
        """Start the Kafka producer."""
        if self.producer is None:
            try:
                self.producer = AIOKafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                    compression_type='gzip'
                )
                await self.producer.start()
                logger.info("✓ Kafka producer started successfully")
            except Exception as e:
                logger.error(f"Failed to start Kafka producer: {str(e)}")
                raise

    async def stop(self):
        """Stop the Kafka producer."""
        if self.producer:
            await self.producer.stop()
            logger.info("Kafka producer stopped")

    async def publish_message(self, topic: str, message: dict[str, Any]) -> bool:
        """
        Publish a message to a Kafka topic.

        Args:
            topic: The Kafka topic name
            message: The message data to publish

        Returns:
            True if successful, False otherwise
        """
        if not self.producer:
            logger.error("Producer not started. Call start() first.")
            return False

        try:
            message_with_timestamp = {
                **message,
                "timestamp": datetime.utcnow().isoformat(),
                "event_type": topic
            }

            await self.producer.send_and_wait(topic, message_with_timestamp)
            logger.info(f"✓ Published message to topic '{topic}'")
            return True
        except Exception as e:
            logger.error(f"Failed to publish message to topic '{topic}': {str(e)}")
            return False

    async def publish_chat_message(
        self,
        thread_id: str,
        user_message: str,
        metadata: Optional[dict] = None
    ) -> bool:
        """Publish a user chat message event."""
        message = {
            "thread_id": thread_id,
            "user_message": user_message,
            "metadata": metadata or {}
        }
        return await self.publish_message(self.topics["chat_messages"], message)

    async def publish_chat_response(
        self,
        thread_id: str,
        user_message: str,
        ai_response: str,
        use_rag: bool,
        metadata: Optional[dict] = None
    ) -> bool:
        """Publish an AI response event."""
        message = {
            "thread_id": thread_id,
            "user_message": user_message,
            "ai_response": ai_response,
            "use_rag": use_rag,
            "metadata": metadata or {}
        }
        return await self.publish_message(self.topics["chat_responses"], message)

    async def publish_rag_query(
        self,
        thread_id: str,
        query: str,
        documents_found: int,
        metadata: Optional[dict] = None
    ) -> bool:
        """Publish a RAG query event."""
        message = {
            "thread_id": thread_id,
            "query": query,
            "documents_found": documents_found,
            "metadata": metadata or {}
        }
        return await self.publish_message(self.topics["rag_queries"], message)


# Global producer instance
_kafka_producer: Optional[KafkaEventProducer] = None


async def get_kafka_producer() -> KafkaEventProducer:
    """Get or create the global Kafka producer instance."""
    global _kafka_producer
    if _kafka_producer is None:
        _kafka_producer = KafkaEventProducer()
        await _kafka_producer.start()
    return _kafka_producer


async def shutdown_kafka_producer():
    """Shutdown the global Kafka producer instance."""
    global _kafka_producer
    if _kafka_producer:
        await _kafka_producer.stop()
        _kafka_producer = None
