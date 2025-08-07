import os
import json
import torch
from typing import List, Dict, Optional, Tuple
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np
from loguru import logger
from pathlib import Path
import random
import re


class CustomLLMTrainer:
    def __init__(
            self,
            model_name: str = "google/flan-t5-base",  # or "microsoft/DialoGPT-medium"
            output_dir: str = "./models/custom_qa_model",
            use_lora: bool = True,
            max_length: int = 512
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_lora = use_lora
        self.max_length = max_length

        self.tokenizer = None
        self.model = None
        self.is_seq2seq = 't5' in model_name.lower() or 'bart' in model_name.lower()

    def load_model_and_tokenizer(self):
        """Load the base model and tokenizer"""
        logger.info(f"Loading model: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if self.is_seq2seq:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Apply LoRA for parameter-efficient fine-tuning
        if self.use_lora:
            self.model = self._apply_lora()

        return self.model, self.tokenizer

    def _apply_lora(self):
        """Apply LoRA (Low-Rank Adaptation) for efficient fine-tuning"""
        logger.info("Applying LoRA configuration...")

        if self.is_seq2seq:
            task_type = TaskType.SEQ_2_SEQ_LM
            target_modules = ["q", "v", "k", "o", "wi", "wo"]
        else:
            task_type = TaskType.CAUSAL_LM
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=16,  # Rank
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=target_modules,
        )

        model = get_peft_model(self.model, lora_config)
        model.print_trainable_parameters()
        return model

    def generate_qa_pairs_from_documents(
            self,
            documents: List[Dict[str, str]],
            num_questions_per_doc: int = 3
    ) -> List[Dict[str, str]]:
        """
        Generate question-answer pairs from documents using rule-based approach
        In production, you might want to use a more sophisticated method
        """
        qa_pairs = []

        question_templates = [
            "What is {topic}?",
            "How does {topic} work?",
            "What are the benefits of {topic}?",
            "What are the types of {topic}?",
            "Why is {topic} important?",
            "When should you consider {topic}?",
            "Who needs {topic}?",
            "What does {topic} cover?",
            "How much does {topic} cost?",
            "What are the requirements for {topic}?"
        ]

        for doc in documents:
            content = doc['content']

            # Extract key topics (simple keyword extraction)
            topics = self._extract_topics(content)

            for i in range(min(num_questions_per_doc, len(topics))):
                topic = topics[i]
                question = random.choice(question_templates).format(topic=topic)

                # Use the document content as context for answer generation
                # In a more sophisticated setup, you'd extract specific relevant portions
                answer = self._generate_answer_from_content(question, content)

                qa_pairs.append({
                    'question': question,
                    'context': content[:1000],  # Limit context length
                    'answer': answer,
                    'document_id': doc.get('documentId', ''),
                    'source': doc.get('fileName', '')
                })

        logger.info(f"Generated {len(qa_pairs)} QA pairs from {len(documents)} documents")
        return qa_pairs

    def _extract_topics(self, content: str) -> List[str]:
        """Extract key topics from content (simple rule-based approach)"""
        topics = []

        # Common insurance and business terms
        key_terms = [
            'cyber insurance', 'data breach', 'business interruption',
            'liability coverage', 'risk management', 'cybersecurity',
            'compliance', 'protection', 'coverage', 'policy',
            'premium', 'deductible', 'claim', 'incident response'
        ]

        content_lower = content.lower()
        for term in key_terms:
            if term in content_lower:
                topics.append(term)

        # Extract capitalized phrases (potential proper nouns/important terms)
        import re
        capitalized_phrases = re.findall(r'[A-Z][a-z]+ [A-Z][a-z]+', content)
        topics.extend(capitalized_phrases[:5])  # Limit to top 5

        return list(set(topics))[:10]  # Remove duplicates and limit

    def _generate_answer_from_content(self, question: str, content: str) -> str:
        """
        Generate answer from content (rule-based approach)
        This is a simplified version - in practice, you might use extractive summarization
        """
        # Find sentences that might contain the answer
        sentences = content.split('.')
        relevant_sentences = []

        question_lower = question.lower()
        question_words = set(question_lower.split())

        for sentence in sentences:
            sentence_lower = sentence.lower()
            sentence_words = set(sentence_lower.split())

            # Calculate overlap between question and sentence
            overlap = len(question_words.intersection(sentence_words))
            if overlap >= 2:  # At least 2 words in common
                relevant_sentences.append(sentence.strip())

        # Combine relevant sentences to form an answer
        if relevant_sentences:
            answer = '. '.join(relevant_sentences[:3])  # Use top 3 sentences
            return answer[:300]  # Limit answer length
        else:
            # Fallback: use first few sentences
            return '. '.join(sentences[:2])[:200]

    def prepare_training_dataset(self, qa_pairs: List[Dict[str, str]]) -> Dataset:
        """Prepare dataset for training"""
        if self.is_seq2seq:
            # For T5-style models
            inputs = []
            targets = []

            for qa in qa_pairs:
                # Format: "question: {question} context: {context}"
                input_text = f"question: {qa['question']} context: {qa['context']}"
                target_text = qa['answer']

                inputs.append(input_text)
                targets.append(target_text)

            dataset = Dataset.from_dict({
                'input_text': inputs,
                'target_text': targets
            })

        else:
            # For GPT-style models
            formatted_texts = []

            for qa in qa_pairs:
                # Format: "Context: {context}\nQuestion: {question}\nAnswer: {answer}"
                formatted_text = f"Context: {qa['context']}\nQuestion: {qa['question']}\nAnswer: {qa['answer']}"
                formatted_texts.append(formatted_text)

            dataset = Dataset.from_dict({
                'text': formatted_texts
            })

        return dataset

    def tokenize_dataset(self, dataset: Dataset) -> Dataset:
        """Tokenize the dataset"""
        if self.is_seq2seq:
            def tokenize_function(examples):
                model_inputs = self.tokenizer(
                    examples['input_text'],
                    max_length=self.max_length,
                    truncation=True,
                    padding=True
                )

                labels = self.tokenizer(
                    examples['target_text'],
                    max_length=self.max_length,
                    truncation=True,
                    padding=True
                )

                model_inputs['labels'] = labels['input_ids']
                return model_inputs

        else:
            def tokenize_function(examples):
                return self.tokenizer(
                    examples['text'],
                    max_length=self.max_length,
                    truncation=True,
                    padding=True
                )

        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )

        return tokenized_dataset

    def train_model(
            self,
            documents: List[Dict[str, str]],
            epochs: int = 3,
            batch_size: int = 4,
            learning_rate: float = 5e-4,
            warmup_steps: int = 100,
            save_steps: int = 500,
            eval_steps: int = 500
    ):
        """Train the custom language model"""

        if self.model is None:
            self.load_model_and_tokenizer()

        # Generate QA pairs
        qa_pairs = self.generate_qa_pairs_from_documents(documents)

        # Split data
        random.shuffle(qa_pairs)
        split_idx = int(0.9 * len(qa_pairs))
        train_qa_pairs = qa_pairs[:split_idx]
        eval_qa_pairs = qa_pairs[split_idx:]

        # Prepare datasets
        train_dataset = self.prepare_training_dataset(train_qa_pairs)
        eval_dataset = self.prepare_training_dataset(eval_qa_pairs)

        # Tokenize datasets
        train_dataset = self.tokenize_dataset(train_dataset)
        eval_dataset = self.tokenize_dataset(eval_dataset)

        # Data collator
        if self.is_seq2seq:
            data_collator = DataCollatorForSeq2Seq(
                self.tokenizer,
                model=self.model,
                label_pad_token_id=-100
            )
        else:
            data_collator = None

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=warmup_steps,
            weight_decay=0.01,
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=100,
            evaluation_strategy="steps",
            eval_steps=eval_steps,
            save_steps=save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=None,  # Disable wandb for now
            learning_rate=learning_rate,
            fp16=torch.cuda.is_available(),
            gradient_checkpointing=True,
            dataloader_pin_memory=False,
        )

        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )

        logger.info(f"Starting training with {len(train_qa_pairs)} training examples")

        # Train the model
        trainer.train()

        # Save the final model
        trainer.save_model()
        self.tokenizer.save_pretrained(str(self.output_dir))

        # Save training metadata
        metadata = {
            'base_model': self.model_name,
            'training_examples': len(train_qa_pairs),
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'use_lora': self.use_lora,
            'is_seq2seq': self.is_seq2seq
        }

        with open(self.output_dir / 'training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Training completed. Model saved to {self.output_dir}")

    def load_trained_model(self):
        """Load the trained model"""
        if not self.output_dir.exists():
            raise FileNotFoundError(f"No trained model found at {self.output_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.output_dir))

        if self.is_seq2seq:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(self.output_dir))
        else:
            self.model = AutoModelForCausalLM.from_pretrained(str(self.output_dir))

        logger.info(f"Loaded trained model from {self.output_dir}")
        return self.model, self.tokenizer

    def generate_answer(
            self,
            question: str,
            context: str,
            max_length: int = 200,
            temperature: float = 0.7,
            do_sample: bool = True
    ) -> str:
        """Generate answer using the trained model"""
        if self.model is None:
            self.load_trained_model()

        # Prepare input based on model type
        if self.is_seq2seq:
            input_text = f"question: {question} context: {context}"
        else:
            input_text = f"Context: {context}\nQuestion: {question}\nAnswer:"

        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True
        )

        # Move to device
        if torch.cuda.is_available():
            inputs = {k: v.to('cuda') for k, v in inputs.items()}

        # Generate answer
        with torch.no_grad():
            if self.is_seq2seq:
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                # Extract only the new tokens (answer part)
                input_length = inputs['input_ids'].shape[1]
                answer_tokens = outputs[0][input_length:]
                answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)

        return answer.strip()


# Example usage and testing
if __name__ == "__main__":
    # Initialize trainer
    trainer = CustomLLMTrainer(
        model_name="google/flan-t5-base",
        output_dir="./models/cyber_insurance_qa"
    )

    # Sample documents for training
    sample_documents = [
        {
            'content': """Cyber insurance is a type of insurance coverage designed to protect businesses 
            from internet-based risks and cyber threats. It covers various costs associated with data breaches, 
            including forensic investigations, customer notification, credit monitoring, and legal fees. 
            Cyber insurance also covers business interruption losses when systems are down due to cyber attacks.""",
            'fileName': 'cyber_insurance_basics.pdf',
            'documentId': 'doc1'
        },
        {
            'content': """First-party cyber insurance coverage protects the policyholder's own assets and operations. 
            This includes data breach response costs, business interruption coverage, cyber extortion payments, 
            and system restoration expenses. Coverage limits typically range from $1 million to $100 million 
            depending on the organization's size and risk profile.""",
            'fileName': 'cyber_insurance_coverage.pdf',
            'documentId': 'doc2'
        }
    ]

    # Train the model
    trainer.train_model(
        documents=sample_documents,
        epochs=3,
        batch_size=2,  # Small batch size for demo
        learning_rate=5e-4
    )

    # Test generation
    test_question = "What does cyber insurance cover?"
    test_context = sample_documents[0]['content']
    answer = trainer.generate_answer(test_question, test_context)
    print(f"Question: {test_question}")
    print(f"Answer: {answer}")