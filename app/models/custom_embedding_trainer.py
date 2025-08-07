import os
import json
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger
import random
from pathlib import Path


class CustomEmbeddingTrainer:
    def __init__(
            self,
            base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
            output_dir: str = "./models/custom_embedding_model",
            max_seq_length: int = 512
    ):
        self.base_model = base_model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_seq_length = max_seq_length
        self.model = None

    def load_base_model(self):
        """Load the base sentence transformer model"""
        logger.info(f"Loading base model: {self.base_model}")
        self.model = SentenceTransformer(self.base_model)
        self.model.max_seq_length = self.max_seq_length
        return self.model

    def prepare_training_data_from_documents(
            self,
            documents: List[Dict[str, str]],
            num_negatives: int = 3
    ) -> List[InputExample]:
        """
        Prepare training data from document chunks
        Creates positive pairs (similar chunks) and negative pairs (dissimilar chunks)
        """
        training_examples = []

        logger.info(f"Preparing training data from {len(documents)} documents")

        # Group documents by source/type for better positive pairs
        doc_groups = {}
        for doc in documents:
            source = doc.get('fileName', 'unknown')
            if source not in doc_groups:
                doc_groups[source] = []
            doc_groups[source].append(doc)

        # Create positive pairs (chunks from same document)
        for source, docs in doc_groups.items():
            for i, doc1 in enumerate(docs):
                for j, doc2 in enumerate(docs[i + 1:i + 6], i + 1):  # Limit to nearby chunks
                    if j < len(docs):
                        # Positive pair - high similarity
                        training_examples.append(InputExample(
                            texts=[doc1['content'], doc2['content']],
                            label=0.8 + random.uniform(0.0, 0.2)  # High similarity
                        ))

        # Create negative pairs (chunks from different documents)
        all_docs = [doc for docs in doc_groups.values() for doc in docs]
        sources = list(doc_groups.keys())

        for _ in range(len(training_examples) * num_negatives):
            # Pick random documents from different sources
            source1, source2 = random.sample(sources, 2)
            doc1 = random.choice(doc_groups[source1])
            doc2 = random.choice(doc_groups[source2])

            # Negative pair - low similarity
            training_examples.append(InputExample(
                texts=[doc1['content'], doc2['content']],
                label=random.uniform(0.0, 0.3)  # Low similarity
            ))

        logger.info(f"Created {len(training_examples)} training examples")
        return training_examples

    def create_synthetic_queries(self, documents: List[Dict[str, str]]) -> List[InputExample]:
        """
        Create synthetic query-document pairs for better retrieval training
        """
        synthetic_examples = []

        # Simple query generation patterns
        query_patterns = [
            "What is {}?",
            "Tell me about {}",
            "Explain {}",
            "How does {} work?",
            "What are the benefits of {}?",
            "What are the types of {}?"
        ]

        for doc in documents:
            content = doc['content']

            # Extract potential topics (simple keyword extraction)
            words = content.split()
            topics = []

            # Look for noun phrases (simple heuristic)
            for i, word in enumerate(words):
                if word.lower() in ['insurance', 'coverage', 'policy', 'benefit', 'protection']:
                    if i > 0:
                        topics.append(f"{words[i - 1]} {word}")
                    topics.append(word)

            # Generate queries for each topic
            for topic in topics[:3]:  # Limit to 3 topics per document
                query = random.choice(query_patterns).format(topic.lower())
                synthetic_examples.append(InputExample(
                    texts=[query, content],
                    label=0.9  # High similarity for query-document pairs
                ))

        logger.info(f"Created {len(synthetic_examples)} synthetic query examples")
        return synthetic_examples

    def train_model(
            self,
            documents: List[Dict[str, str]],
            epochs: int = 3,
            batch_size: int = 16,
            learning_rate: float = 2e-5,
            warmup_steps: int = 100,
            use_synthetic_queries: bool = True
    ):
        """Train the custom embedding model"""

        if self.model is None:
            self.load_base_model()

        # Prepare training data
        training_examples = self.prepare_training_data_from_documents(documents)

        if use_synthetic_queries:
            synthetic_examples = self.create_synthetic_queries(documents)
            training_examples.extend(synthetic_examples)

        # Split data
        random.shuffle(training_examples)
        split_idx = int(0.9 * len(training_examples))
        train_examples = training_examples[:split_idx]
        eval_examples = training_examples[split_idx:]

        # Create data loaders
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

        # Define loss function
        train_loss = losses.CosineSimilarityLoss(self.model)

        # Create evaluator
        evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
            eval_examples, name='eval'
        )

        # Training arguments
        logger.info(f"Starting training with {len(train_examples)} examples")
        logger.info(f"Training for {epochs} epochs with batch size {batch_size}")

        # Train the model
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            evaluator=evaluator,
            epochs=epochs,
            evaluation_steps=len(train_dataloader) // 2,
            warmup_steps=warmup_steps,
            output_path=str(self.output_dir),
            optimizer_params={'lr': learning_rate},
            use_amp=True,  # Use automatic mixed precision
            show_progress_bar=True
        )

        logger.info(f"Training completed. Model saved to {self.output_dir}")

        # Save metadata
        metadata = {
            'base_model': self.base_model,
            'training_examples': len(train_examples),
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'embedding_dimension': self.model.get_sentence_embedding_dimension()
        }

        with open(self.output_dir / 'training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

    def evaluate_model(self, test_documents: List[Dict[str, str]]) -> Dict[str, float]:
        """Evaluate the trained model"""
        if self.model is None:
            self.model = SentenceTransformer(str(self.output_dir))

        # Create test examples
        test_examples = self.prepare_training_data_from_documents(test_documents, num_negatives=1)

        # Evaluate
        evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
            test_examples, name='test'
        )

        score = evaluator(self.model, output_path=str(self.output_dir))

        logger.info(f"Evaluation score: {score}")
        return {'spearman_correlation': score}

    def load_trained_model(self) -> SentenceTransformer:
        """Load the trained model"""
        if not self.output_dir.exists():
            raise FileNotFoundError(f"No trained model found at {self.output_dir}")

        self.model = SentenceTransformer(str(self.output_dir))
        logger.info(f"Loaded trained model from {self.output_dir}")
        return self.model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using the trained model"""
        if self.model is None:
            self.load_trained_model()

        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings


# Utility functions for data preparation
def prepare_documents_from_database(db_collection) -> List[Dict[str, str]]:
    """Extract documents from database for training"""
    documents = []
    cursor = db_collection.find({})

    for doc in cursor:
        documents.append({
            'content': doc.get('content', ''),
            'fileName': doc.get('fileName', ''),
            'documentId': doc.get('documentId', ''),
            'metadata': doc.get('metadata', {})
        })

    return documents


async def prepare_documents_from_database_async(db_collection) -> List[Dict[str, str]]:
    """Async version for motor database"""
    documents = []
    cursor = db_collection.find({})

    async for doc in cursor:
        documents.append({
            'content': doc.get('content', ''),
            'fileName': doc.get('fileName', ''),
            'documentId': doc.get('documentId', ''),
            'metadata': doc.get('metadata', {})
        })

    return documents


# Example usage
if __name__ == "__main__":
    # Initialize trainer
    trainer = CustomEmbeddingTrainer(
        base_model="sentence-transformers/all-MiniLM-L6-v2",
        output_dir="./models/cyber_insurance_embeddings"
    )

    # Load sample documents (replace with your data loading logic)
    sample_documents = [
        {
            'content': 'Cyber insurance provides protection against digital threats...',
            'fileName': 'cyber_insurance_guide.pdf',
            'documentId': 'doc1'
        },
        # Add more documents here
    ]

    # Train the model
    trainer.train_model(
        documents=sample_documents,
        epochs=5,
        batch_size=16,
        use_synthetic_queries=True
    )

    # Evaluate
    evaluation_results = trainer.evaluate_model(sample_documents)
    print(f"Evaluation results: {evaluation_results}")