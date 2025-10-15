import logging
import json
import asyncio
from typing import Optional
from aiokafka import AIOKafkaConsumer
from app.tools import load_config

logger = logging.getLogger(__name__)


class KafkaEventConsumer:
    """
    Kafka consumer for processing chat events.

    This can be extended to:
    - Log events to a database
    - Trigger analytics pipelines
    - Send notifications
    - Feed machine learning models
    """

    def __init__(self):
        config = load_config()
        self.bootstrap_servers = config["kafka"]["bootstrap_servers"]
        self.topics = list(config["kafka"]["topics"].values())
        self.consumer_group = config["kafka"]["consumer_group"]
        self.auto_offset_reset = config["kafka"]["auto_offset_reset"]
        self.consumer: Optional[AIOKafkaConsumer] = None
        self.running = False
        logger.info(f"Kafka consumer initialized for topics: {self.topics}")

    async def start(self):
        """Start the Kafka consumer."""
        try:
            self.consumer = AIOKafkaConsumer(
                *self.topics,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.consumer_group,
                auto_offset_reset=self.auto_offset_reset,
                value_deserializer=lambda m: json.loads(m.decode('utf-8'))
            )
            await self.consumer.start()
            self.running = True
            logger.info(f"✓ Kafka consumer started for group '{self.consumer_group}'")
        except Exception as e:
            logger.error(f"Failed to start Kafka consumer: {str(e)}")
            raise

    async def stop(self):
        """Stop the Kafka consumer."""
        self.running = False
        if self.consumer:
            await self.consumer.stop()
            logger.info("Kafka consumer stopped")

    async def process_message(self, topic: str, message: dict):
        """
        Process a message from Kafka.

        Args:
            topic: The topic the message came from
            message: The message data
        """
        try:
            event_type = message.get("event_type", topic)

            if "chat-messages" in topic:
                await self._process_chat_message(message)
            elif "chat-responses" in topic:
                await self._process_chat_response(message)
            elif "rag-queries" in topic:
                await self._process_rag_query(message)
            else:
                logger.warning(f"Unknown topic: {topic}")
        except Exception as e:
            logger.error(f"Error processing message from topic '{topic}': {str(e)}")

    async def _process_chat_message(self, message: dict):
        """Process a chat message event."""
        logger.info(
            f"📨 Chat Message | Thread: {message.get('thread_id')} | "
            f"Message: {message.get('user_message', '')[:50]}..."
        )
        # Add your custom processing logic here
        # Examples: save to database, trigger analytics, etc.

    async def _process_chat_response(self, message: dict):
        """Process a chat response event."""
        logger.info(
            f"🤖 Chat Response | Thread: {message.get('thread_id')} | "
            f"RAG Used: {message.get('use_rag')} | "
            f"Response: {message.get('ai_response', '')[:50]}..."
        )
        # Add your custom processing logic here

    async def _process_rag_query(self, message: dict):
        """Process a RAG query event."""
        logger.info(
            f"🔍 RAG Query | Thread: {message.get('thread_id')} | "
            f"Query: {message.get('query', '')[:50]}... | "
            f"Docs Found: {message.get('documents_found')}"
        )
        # Add your custom processing logic here

    async def consume(self):
        """
        Main consumer loop.
        Continuously consume and process messages from Kafka.
        """
        if not self.consumer:
            logger.error("Consumer not started. Call start() first.")
            return

        logger.info("Starting to consume messages...")
        try:
            async for msg in self.consumer:
                if not self.running:
                    break

                topic = msg.topic
                value = msg.value

                await self.process_message(topic, value)
        except asyncio.CancelledError:
            logger.info("Consumer loop cancelled")
        except Exception as e:
            logger.error(f"Error in consumer loop: {str(e)}")
        finally:
            await self.stop()


async def start_consumer_service():
    """
    Start the Kafka consumer service.
    This can be run as a separate service or background task.
    """
    consumer = KafkaEventConsumer()
    await consumer.start()
    await consumer.consume()


if __name__ == "__main__":
    # Run the consumer as a standalone service
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    asyncio.run(start_consumer_service())
