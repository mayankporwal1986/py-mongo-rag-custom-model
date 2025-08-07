from typing import List, Union, Dict, Any
from loguru import logger
from sympy.integrals.prde import is_log_deriv_k_t_radical

from config.settings import settings

# Import all AI services
# from app.services.openai_service import openai_service
from app.services.custom_model_service import custom_model_service


class AIServiceRouter:
    """
    Unified router that selects the appropriate AI service based on configuration
    """

    def __init__(self):
        self.current_service = None
        self.service_type = None
        self._initialize_service()

    def _initialize_service(self):
        """Initialize the appropriate AI service based on settings"""
        self.current_service = custom_model_service
        self.service_type = "custom_models"
        logger.info("🤖 Using Custom Trained Models")

    async def initialize(self):
        """Initialize the selected service"""
        try:
            if self.service_type == "custom_models":
                await self.current_service.initialize_models()

            logger.info(f"✅ {self.service_type} service initialized successfully")

        except Exception as e:
            logger.error(f"❌ Failed to initialize {self.service_type} service: {e}")
            raise

    async def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings using the selected service"""
        return await self.current_service.generate_embeddings(texts)

    async def generate_answer(self, query: str, context_chunks: List[str]) -> tuple[str, int]:
        """Generate answer using the selected service"""
        return await self.current_service.generate_answer(query, context_chunks)

    async def get_embedding_dimension(self) -> int:
        """Get embedding dimension from the selected service"""
        return await self.current_service.get_embedding_dimension()

    async def health_check(self) -> Dict[str, Any]:
        """Health check for the selected service"""
        health_result = await self.current_service.health_check()
        health_result["router_service_type"] = self.service_type
        return health_result

    def get_service_info(self) -> Dict[str, Any]:
        """Get information about the currently selected service"""
        return {
            "service_type": self.service_type,
            "service_name": self.current_service.__class__.__name__,
            "custom_models_enabled": settings.USE_CUSTOM_MODELS,
            "azure_openai_enabled": settings.USE_AZURE_OPENAI,
            "local_openai_enabled": settings.USE_LOCAL_OPENAI,
            "training_enabled": settings.TRAINING_ENABLED if self.service_type == "custom_models" else False
        }

    async def train_models_if_custom(self, documents: List[Dict[str, str]]) -> Dict[str, bool]:
            """Train models if using custom models service"""
            if self.service_type != "custom_models":
                logger.info(f"Training not available for {self.service_type} service")
                return {"embedding_trained": False, "llm_trained": False, "reason": "Not using custom models"}

            if not settings.TRAINING_ENABLED:
                logger.info("Training is disabled in settings")
                return {"embedding_trained": False, "llm_trained": False, "reason": "Training disabled"}

            if len(documents) < settings.MIN_DOCS_FOR_TRAINING:
                logger.info(
                    f"Not enough documents for training. Need at least {settings.MIN_DOCS_FOR_TRAINING}, got {len(documents)}")
                return {
                    "embedding_trained": False,
                    "llm_trained": False,
                    "reason": f"Not enough documents (need {settings.MIN_DOCS_FOR_TRAINING})"
                }

            logger.info(f"Starting training with {len(documents)} documents")

            # Train both models
            embedding_success = await self.current_service.train_embedding_model(
                documents,
                epochs=settings.TRAINING_EPOCHS_EMBEDDING,
                batch_size=settings.TRAINING_BATCH_SIZE,
                learning_rate=settings.TRAINING_LEARNING_RATE
            )

            llm_success = await self.current_service.train_llm_model(
                documents,
                epochs=settings.TRAINING_EPOCHS_LLM,
                batch_size=settings.TRAINING_BATCH_SIZE,
                learning_rate=settings.TRAINING_LEARNING_RATE
            )

            return {
                "embedding_trained": embedding_success,
                "llm_trained": llm_success,
                "reason": "Training completed"
                }

# Create global instance
ai_service_router = AIServiceRouter()