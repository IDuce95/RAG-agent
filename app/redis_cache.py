import logging
import json
import hashlib
from typing import Optional, Tuple
import redis
import numpy as np
from langchain_openai import OpenAIEmbeddings
from app.tools import load_config

logger = logging.getLogger(__name__)


class SemanticCache:
    def __init__(self, similarity_threshold: float = 0.85):
        config = load_config()
        redis_host = config["redis"]["host"]
        redis_port = config["redis"]["port"]

        self.client = redis.Redis(
            host=redis_host,
            port=redis_port,
            decode_responses=True
        )

        self.embeddings = OpenAIEmbeddings(
            model=config["embeddings"]["model"]
        )
        self.similarity_threshold = similarity_threshold
        self.cache_prefix = "semantic_cache:"

        logger.info(f"Semantic cache initialized with threshold: {similarity_threshold}")

    async def _compute_embedding(self, text: str) -> list[float]:
        return await self.embeddings.aembed_query(text)

    def _cosine_similarity(self, vec1: list[float], vec2: list[float]) -> float:
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)

        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    def _generate_key(self, prompt: str) -> str:
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        return f"{self.cache_prefix}{prompt_hash}"

    async def get(self, prompt: str) -> Optional[str]:
        try:
            current_embedding = await self._compute_embedding(prompt)

            cache_keys = self.client.keys(f"{self.cache_prefix}*")

            if not cache_keys:
                logger.info("Cache is empty")
                return None

            best_similarity = 0.0
            best_match = None

            for key in cache_keys:
                cached_data = self.client.get(key)
                if not cached_data:
                    continue

                data = json.loads(cached_data)
                cached_embedding = data.get("embedding")

                if not cached_embedding:
                    continue

                similarity = self._cosine_similarity(current_embedding, cached_embedding)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = data

                    logger.debug(
                        f"Found similar prompt with similarity {similarity:.3f}: "
                        f"'{data['prompt']}' vs '{prompt}'"
                    )

            if best_match and best_similarity >= self.similarity_threshold:
                logger.info(
                    f"Cache HIT! Similarity: {best_similarity:.3f} | "
                    f"Original: '{best_match['prompt']}' | "
                    f"Current: '{prompt}'"
                )
                return best_match["response"]

            logger.info(
                f"Cache MISS. Best similarity: {best_similarity:.3f} "
                f"(threshold: {self.similarity_threshold})"
            )
            return None

        except Exception as e:
            logger.error(f"Error retrieving from cache: {str(e)}")
            return None

    async def set(self, prompt: str, response: str) -> None:
        try:
            embedding = await self._compute_embedding(prompt)

            cache_entry = {
                "prompt": prompt,
                "response": response,
                "embedding": embedding
            }

            key = self._generate_key(prompt)
            self.client.set(key, json.dumps(cache_entry))

            logger.info(f"Cached new response for prompt: '{prompt[:50]}...'")

        except Exception as e:
            logger.error(f"Error storing in cache: {str(e)}")

    async def check_and_get(self, prompt: str) -> Tuple[Optional[str], bool]:
        cached_response = await self.get(prompt)
        return cached_response, cached_response is not None

    def clear(self) -> None:
        keys = self.client.keys(f"{self.cache_prefix}*")
        if keys:
            self.client.delete(*keys)
            logger.info(f"Cleared {len(keys)} cache entries")

    def get_stats(self) -> dict:
        keys = self.client.keys(f"{self.cache_prefix}*")
        return {
            "total_entries": len(keys),
            "similarity_threshold": self.similarity_threshold
        }
