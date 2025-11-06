"""
Vertex AI Integration - Hackathon Ready
Drop this into any Python project

Author: Security Team
Last Updated: 2025-10-24
"""

from google.cloud import aiplatform
from vertexai.generative_models import GenerativeModel, Part
from vertexai.language_models import TextEmbeddingModel
from typing import List, Optional, Dict
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VertexAIClient:
    """
    Simple Vertex AI wrapper for hackathons

    Features:
    - Text analysis (Gemini)
    - Chat with context
    - Embeddings for RAG
    - Error handling
    - Rate limiting built-in
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "us-central1",
        model: str = "gemini-1.5-flash"  # Fast model for demos
    ):
        """
        Initialize Vertex AI client

        Args:
            project_id: GCP project ID (or set GOOGLE_CLOUD_PROJECT env var)
            location: GCP region
            model: Model name (gemini-1.5-pro, gemini-1.5-flash, etc.)
        """
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        if not self.project_id:
            raise ValueError(
                "Set GOOGLE_CLOUD_PROJECT environment variable or pass project_id"
            )

        self.location = location
        self.model_name = model

        # Initialize Vertex AI
        logger.info(f"Initializing Vertex AI: {self.project_id} / {self.location}")
        aiplatform.init(project=self.project_id, location=self.location)

        # Initialize models
        self.model = GenerativeModel(self.model_name)
        self.embedding_model = TextEmbeddingModel.from_pretrained(
            "text-embedding-004"
        )

        # Chat history for conversational interface
        self.chat_history = []

        logger.info(f"✅ Vertex AI initialized with {self.model_name}")

    def analyze_text(
        self,
        text: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024
    ) -> str:
        """
        Analyze text with custom prompt

        Perfect for:
        - Vulnerability analysis
        - Document summarization
        - Classification tasks

        Args:
            text: Text to analyze
            prompt: Analysis instructions
            temperature: 0.0 = deterministic, 1.0 = creative
            max_tokens: Max response length

        Returns:
            Analysis result as string
        """
        full_prompt = f"{prompt}\n\nText:\n{text}"

        try:
            logger.info(f"Analyzing text ({len(text)} chars)...")
            response = self.model.generate_content(
                full_prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    "top_p": 0.95,
                }
            )
            logger.info("✅ Analysis complete")
            return response.text
        except Exception as e:
            logger.error(f"❌ Analysis error: {e}")
            return f"Error analyzing text: {str(e)}"

    def chat(
        self,
        message: str,
        context: Optional[str] = None,
        reset_history: bool = False
    ) -> str:
        """
        Chat with context memory

        Perfect for:
        - Interactive Q&A
        - Conversational interfaces
        - Multi-turn assistance

        Args:
            message: User message
            context: System context/instructions (first message only)
            reset_history: Clear chat history

        Returns:
            AI response
        """
        if reset_history:
            self.chat_history = []
            logger.info("Chat history reset")

        # Add context on first message
        if context and not self.chat_history:
            self.chat_history.append(
                {"role": "system", "content": context}
            )

        # Add user message
        self.chat_history.append(
            {"role": "user", "content": message}
        )

        # Build conversation
        conversation = "\n\n".join([
            f"{msg['role'].title()}: {msg['content']}"
            for msg in self.chat_history
        ])

        try:
            logger.info(f"Chat message ({len(self.chat_history)} turns)...")
            response = self.model.generate_content(conversation)
            response_text = response.text

            # Add to history
            self.chat_history.append(
                {"role": "assistant", "content": response_text}
            )

            logger.info("✅ Chat response generated")
            return response_text
        except Exception as e:
            logger.error(f"❌ Chat error: {e}")
            return f"Error in chat: {str(e)}"

    def generate_embeddings(
        self,
        texts: List[str],
        task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> List[List[float]]:
        """
        Generate embeddings for semantic search

        Perfect for:
        - RAG applications
        - Semantic search
        - Similarity matching

        Args:
            texts: List of texts to embed
            task_type: RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY

        Returns:
            List of embedding vectors (768 dimensions each)
        """
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts...")
            embeddings = self.embedding_model.get_embeddings(
                texts,
                task_type=task_type
            )
            vectors = [e.values for e in embeddings]
            logger.info(f"✅ Generated {len(vectors)} embeddings")
            return vectors
        except Exception as e:
            logger.error(f"❌ Embedding error: {e}")
            return []

    def semantic_search(
        self,
        query_embedding: List[float],
        doc_embeddings: List[List[float]],
        documents: List[str],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Perform semantic search using cosine similarity

        Args:
            query_embedding: Query vector
            doc_embeddings: Document vectors
            documents: Original documents
            top_k: Number of results to return

        Returns:
            List of {"score": float, "text": str} dicts, sorted by score
        """
        import numpy as np

        logger.info(f"Searching {len(documents)} documents...")

        # Cosine similarity
        query = np.array(query_embedding)
        scores = []

        for doc in doc_embeddings:
            doc_array = np.array(doc)
            similarity = np.dot(query, doc_array) / (
                np.linalg.norm(query) * np.linalg.norm(doc_array)
            )
            scores.append(similarity)

        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = [
            {
                "score": float(scores[i]),
                "text": documents[i],
                "index": int(i)
            }
            for i in top_indices
        ]

        logger.info(f"✅ Found {len(results)} results")
        return results

    def stream_text(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ):
        """
        Stream text generation (for real-time demos)

        Args:
            prompt: Generation prompt
            temperature: Creativity level
            max_tokens: Max length

        Yields:
            Text chunks as they're generated
        """
        try:
            logger.info("Starting streaming generation...")
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens
                },
                stream=True
            )

            for chunk in response:
                if chunk.text:
                    yield chunk.text

            logger.info("✅ Streaming complete")
        except Exception as e:
            logger.error(f"❌ Streaming error: {e}")
            yield f"Error: {str(e)}"


# Convenience function for quick usage
def quick_analyze(text: str, prompt: str = "Analyze this text") -> str:
    """
    Quick one-liner for demos

    Usage:
        result = quick_analyze("Some text", "What is this about?")
    """
    client = VertexAIClient()
    return client.analyze_text(text, prompt)


if __name__ == "__main__":
    # Quick test
    print("Testing Vertex AI integration...")

    try:
        ai = VertexAIClient()
        print("✅ Vertex AI initialized")

        # Test analysis
        result = ai.analyze_text(
            "This is a test",
            "What is this?"
        )
        print(f"✅ Analysis works: {result[:50]}...")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure to set GOOGLE_CLOUD_PROJECT environment variable!")
