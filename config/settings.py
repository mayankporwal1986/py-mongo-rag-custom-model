import os
from typing import Optional, List

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    # MongoDB Configuration
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "document_processor")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "DocumentEmbedding")

    # File Upload Configuration
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", "52428800"))  # 50MB
    ALLOWED_EXTENSIONS: list = [".pdf", ".doc", ".docx", ".txt"]

    # Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Vector Search Configuration
    VECTOR_INDEX_NAME: str = os.getenv("VECTOR_INDEX_NAME", "vector_index")
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))

    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = os.getenv("PORT", "8000")
    DEBUG: bool = os.getenv("DEBUG", False)

    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: Optional[str] = os.getenv("LOG_FILE", "app.log")

    # Custom Models Configuration
    CUSTOM_EMBEDDING_MODEL_PATH: str = "./models/custom_embedding_model"
    CUSTOM_LLM_MODEL_PATH: str = "./models/custom_qa_model"
    CUSTOM_EMBEDDING_BASE_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CUSTOM_LLM_BASE_MODEL: str = "google/flan-t5-base"
    CUSTOM_LLM_MAX_LENGTH: int = 200
    CUSTOM_LLM_TEMPERATURE: float = 0.7

    USE_CUSTOM_MODELS : bool = os.getenv("USE_CUSTOM_MODELS", False)
    # Training Configuration
    TRAINING_ENABLED: bool = True
    TRAINING_EPOCHS_EMBEDDING: int = 3
    TRAINING_EPOCHS_LLM: int = 3
    TRAINING_BATCH_SIZE: int = 8
    TRAINING_LEARNING_RATE: float = 5e-4
    AUTO_RETRAIN_ON_NEW_DOCS: bool = False  # Automatically retrain when new docs are added
    MIN_DOCS_FOR_TRAINING: int = 10  # Minimum documents required for training

    cors_origins: List[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=".env",
        extra='allow'  # Changed from 'forbid' to 'allow'
    )


settings = Settings()