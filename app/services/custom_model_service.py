import asyncio
import torch
import numpy as np
from typing import List, Union, Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger
from config.settings import settings
from pathlib import Path
import json
import time

# Import our custom trainers
from app.models.custom_embedding_trainer import CustomEmbeddingTrainer
from app.models.custom_llm_trainer import CustomLLMTrainer


class CustomModelService:
    def __init__(self):
        self.embedding_model_path = Path(settings.CUSTOM_EMBEDDING_MODEL_PATH)
        self.llm_model_path = Path(settings.CUSTOM_LLM_MODEL_PATH)

        self.embedding_trainer = None
        self.llm_trainer = None

        self.embedding_model_loaded = False
        self.llm_model_loaded = False

        # Model metadata
        self.embedding_dimension = None
        self.model_info = {}

        logger.info("Initializing Custom Model Service")

    async def initialize_models(self):
        """Initialize both embedding and LLM models"""
        await asyncio.gather(
            self._load_embedding_model(),
            self._load_llm_model()
        )

    async def _load_embedding_model(self):
        """Load the custom embedding model"""
        try:
            logger.info("Loading custom embedding model...")

            if not self.embedding_model_path.exists():
                logger.warning(f"Custom embedding model not found at {self.embedding_model_path}")
                logger.info("Falling back to base model for embeddings")

                # Use base model as fallback
                self.embedding_trainer = CustomEmbeddingTrainer(
                    base_model=settings.CUSTOM_EMBEDDING_BASE_MODEL,
                    output_dir=str(self.embedding_model_path)
                )
                self.embedding_trainer.load_base_model()
            else:
                # Load trained model
                self.embedding_trainer = CustomEmbeddingTrainer(
                    output_dir=str(self.embedding_model_path)
                )
                self.embedding_trainer.load_trained_model()

                # Load metadata
                metadata_path = self.embedding_model_path / 'training_metadata.json'
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        embedding_metadata = json.load(f)
                        self.model_info['embedding'] = embedding_metadata
                        self.embedding_dimension = embedding_metadata.get('embedding_dimension', 384)

            self.embedding_model_loaded = True
            logger.info("✅ Custom embedding model loaded successfully")

        except Exception as e:
            logger.error(f"❌ Failed to load custom embedding model: {e}")
            raise

    async def _load_llm_model(self):
        """Load the custom LLM model"""
        try:
            logger.info("Loading custom LLM model...")

            if not self.llm_model_path.exists():
                logger.warning(f"Custom LLM model not found at {self.llm_model_path}")
                logger.info("Falling back to base model for text generation")

                # Use base model as fallback
                self.llm_trainer = CustomLLMTrainer(
                    model_name=settings.CUSTOM_LLM_BASE_MODEL,
                    output_dir=str(self.llm_model_path)
                )
                self.llm_trainer.load_model_and_tokenizer()
            else:
                # Load trained model
                self.llm_trainer = CustomLLMTrainer(
                    output_dir=str(self.llm_model_path)
                )

                # Load metadata to get original model name
                metadata_path = self.llm_model_path / 'training_metadata.json'
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        llm_metadata = json.load(f)
                        self.model_info['llm'] = llm_metadata
                        self.llm_trainer.model_name = llm_metadata.get('base_model', 'google/flan-t5-base')
                        self.llm_trainer.is_seq2seq = llm_metadata.get('is_seq2seq', True)

                self.llm_trainer.load_trained_model()

            self.llm_model_loaded = True
            logger.info("✅ Custom LLM model loaded successfully")

        except Exception as e:
            logger.error(f"❌ Failed to load custom LLM model: {e}")
            raise

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings using custom model"""
        try:
            if not self.embedding_model_loaded:
                await self._load_embedding_model()

            if isinstance(texts, str):
                texts = [texts]

            logger.debug(f"Generating embeddings for {len(texts)} texts")
            start_time = time.time()

            # Generate embeddings using our custom model
            embeddings = self.embedding_trainer.generate_embeddings(texts)

            # Convert to list of lists
            embeddings_list = [emb.tolist() for emb in embeddings]

            processing_time = time.time() - start_time
            logger.info(f"Generated embeddings for {len(texts)} texts in {processing_time:.2f}s")

            return embeddings_list

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_answer(self, query: str, context_chunks: List[str]) -> tuple[str, int]:
        """Generate answer using custom LLM"""
        try:
            if not self.llm_model_loaded:
                await self._load_llm_model()

            # Combine context chunks
            context = "\n\n".join([f"CHUNK {i + 1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])

            # Limit context length to avoid token limits
            max_context_length = 2000  # Adjust based on your model's capacity
            if len(context) > max_context_length:
                context = context[:max_context_length] + "..."

            logger.debug(f"Generating answer for query: {query[:100]}...")
            start_time = time.time()

            # Generate answer using our custom model
            answer = self.llm_trainer.generate_answer(
                question=query,
                context=context,
                max_length=settings.CUSTOM_LLM_MAX_LENGTH,
                temperature=settings.CUSTOM_LLM_TEMPERATURE
            )

            processing_time = time.time() - start_time

            # Estimate token usage (rough approximation)
            estimated_tokens = len(query.split()) + len(context.split()) + len(answer.split())

            logger.info(f"Generated answer in {processing_time:.2f}s, estimated tokens: {estimated_tokens}")

            return answer, estimated_tokens

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise

    async def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        if not self.embedding_model_loaded:
            await self._load_embedding_model()

        if self.embedding_dimension is None:
            # Get dimension from model
            self.embedding_dimension = self.embedding_trainer.model.get_sentence_embedding_dimension()

        return self.embedding_dimension

    async def health_check(self) -> dict:
        """Check if custom models are accessible and working"""
        try:
            # Test embedding generation
            test_embedding = await self.generate_embeddings("test")
            embedding_healthy = len(test_embedding[0]) > 0

            # Test answer generation
            test_answer, tokens = await self.generate_answer(
                "What is a test?",
                ["This is a test context for checking model health."]
            )
            llm_healthy = len(test_answer.strip()) > 0

            return {
                "status": "healthy" if (embedding_healthy and llm_healthy) else "unhealthy",
                "service_type": "Custom Models",
                "embedding_model": {
                    "status": "healthy" if embedding_healthy else "unhealthy",
                    "path": str(self.embedding_model_path),
                    "dimension": await self.get_embedding_dimension(),
                    "metadata": self.model_info.get('embedding', {})
                },
                "llm_model": {
                    "status": "healthy" if llm_healthy else "unhealthy",
                    "path": str(self.llm_model_path),
                    "metadata": self.model_info.get('llm', {})
                }
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "service_type": "Custom Models",
                "error": str(e)
            }

    async def train_embedding_model(self, documents: List[Dict[str, str]], **kwargs):
        """Train the embedding model on new documents"""
        try:
            logger.info("Starting custom embedding model training...")

            # Initialize trainer if not already done
            if self.embedding_trainer is None:
                self.embedding_trainer = CustomEmbeddingTrainer(
                    base_model=settings.CUSTOM_EMBEDDING_BASE_MODEL,
                    output_dir=str(self.embedding_model_path)
                )

            # Run training in a separate thread to avoid blocking
            await asyncio.get_event_loop().run_in_executor(
                None,
                self._train_embedding_sync,
                documents,
                kwargs
            )

            # Reload the trained model
            await self._load_embedding_model()

            logger.info("✅ Custom embedding model training completed")
            return True

        except Exception as e:
            logger.error(f"❌ Error training embedding model: {e}")
            return False

    def _train_embedding_sync(self, documents: List[Dict[str, str]], kwargs: dict):
        """Synchronous training wrapper for embedding model"""
        self.embedding_trainer.train_model(documents, **kwargs)

    async def train_llm_model(self, documents: List[Dict[str, str]], **kwargs):
        """Train the LLM model on new documents"""
        try:
            logger.info("Starting custom LLM model training...")

            # Initialize trainer if not already done
            if self.llm_trainer is None:
                self.llm_trainer = CustomLLMTrainer(
                    model_name=settings.CUSTOM_LLM_BASE_MODEL,
                    output_dir=str(self.llm_model_path)
                )

            # Run training in a separate thread to avoid blocking
            await asyncio.get_event_loop().run_in_executor(
                None,
                self._train_llm_sync,
                documents,
                kwargs
            )

            # Reload the trained model
            await self._load_llm_model()

            logger.info("✅ Custom LLM model training completed")
            return True

        except Exception as e:
            logger.error(f"❌ Error training LLM model: {e}")
            return False

    def _train_llm_sync(self, documents: List[Dict[str, str]], kwargs: dict):
        """Synchronous training wrapper for LLM model"""
        self.llm_trainer.train_model(documents, **kwargs)

    async def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about the custom models"""
        stats = {
            "embedding_model": {
                "loaded": self.embedding_model_loaded,
                "path": str(self.embedding_model_path),
                "exists": self.embedding_model_path.exists(),
                "dimension": await self.get_embedding_dimension() if self.embedding_model_loaded else None
            },
            "llm_model": {
                "loaded": self.llm_model_loaded,
                "path": str(self.llm_model_path),
                "exists": self.llm_model_path.exists()
            },
            "training_info": self.model_info,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_memory": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
        }

        return stats


# Global instance
custom_model_service = CustomModelService()