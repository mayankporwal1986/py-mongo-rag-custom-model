import time
import numpy as np
from typing import List, Dict, Any
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity
from app.models.search_models import SearchRequest, SearchResponse, SearchSource
from app.services.ai_service_router import ai_service_router
from config.database import database
from config.settings import settings


class SearchService:
    async def search_and_answer(self, search_request: SearchRequest) -> SearchResponse:
        """Perform vector search and generate AI answer using the selected AI service"""
        start_time = time.time()

        try:
            # Generate embedding for search query using AI router
            query_embeddings = await ai_service_router.generate_embeddings(search_request.query)
            query_embedding = query_embeddings[0]

            # Perform vector search with fallback
            search_results = await self._vector_search(query_embedding, search_request)

            # Generate AI answer from search results using AI router
            if search_results:
                context_chunks = [result['content'] for result in search_results]
                answer, tokens_used = await ai_service_router.generate_answer(
                    search_request.query,
                    context_chunks
                )
            else:
                answer = "I cannot find relevant information in the documents to answer your question."
                tokens_used = 0

            # Format response
            sources = [
                SearchSource(
                    documentId=result['documentId'],
                    fileName=result['fileName'],
                    content=result['content'],
                    chunkIndex=result['chunkIndex'],
                    relevanceScore=result.get('score', 0.0),
                    metadata=result['metadata']
                )
                for result in search_results
            ]

            processing_time = f"{(time.time() - start_time) * 1000:.0f}ms"

            # Get service info for response
            service_info = ai_service_router.get_service_info()

            return SearchResponse(
                query=search_request.query,
                answer=answer,
                sources=sources,
                processingTime=processing_time,
                tokensUsed={
                    "embedding": self._estimate_embedding_tokens(search_request.query),
                    "completion": tokens_used
                },
                serviceInfo=service_info  # Add service info to response
            )

        except Exception as e:
            logger.error(f"Error in search and answer: {e}")
            raise

        except Exception as e:
            logger.error(f"Error in search and answer: {e}")
            raise

    def _estimate_embedding_tokens(self, text: str) -> int:
        """Estimate tokens used for embedding (rough approximation)"""
        # OpenAI embedding models roughly use 1 token per 4 characters
        return len(text) // 4

    async def _vector_search(self, query_embedding: List[float], search_request: SearchRequest) -> List[dict]:
        """Perform MongoDB Atlas vector search with fallback to cosine similarity"""
        try:
            # First, try the vector search approach
            return await self._atlas_vector_search(query_embedding, search_request)

        except Exception as e:
            error_msg = str(e).lower()

            # Check if it's a vector index related error
            if any(keyword in error_msg for keyword in
                   ['embedding is not indexed as vector', 'vector index', 'vectorsearch']):
                logger.warning(f"Vector search failed due to missing index, falling back to cosine similarity: {e}")
                return await self._fallback_vector_search(query_embedding, search_request)
            else:
                # Re-raise if it's a different error
                logger.error(f"Unexpected error in vector search: {e}")
                raise

    async def _atlas_vector_search(self, query_embedding: List[float], search_request: SearchRequest) -> List[dict]:
        """Perform MongoDB Atlas vector search using $vectorSearch"""
        # Build search pipeline
        pipeline = [
            {
                "$vectorSearch": {
                    "index": settings.VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": 100,
                    "limit": search_request.limit or settings.TOP_K_RESULTS
                }
            },
            {
                "$project": {
                    "documentId": 1,
                    "fileName": 1,
                    "content": 1,
                    "chunkIndex": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]

        # Add filters if specified
        if search_request.documentIds or search_request.fileTypes:
            match_conditions = {}
            if search_request.documentIds:
                match_conditions["documentId"] = {"$in": search_request.documentIds}
            if search_request.fileTypes:
                match_conditions["metadata.fileType"] = {"$in": search_request.fileTypes}

            pipeline.insert(1, {"$match": match_conditions})

        # Execute search
        cursor = database.collection.aggregate(pipeline)
        results = await cursor.to_list(length=None)

        logger.info(f"Atlas vector search returned {len(results)} results")
        return results

    async def _fallback_vector_search(self, query_embedding: List[float], search_request: SearchRequest) -> List[dict]:
        """Fallback vector search using in-memory cosine similarity calculation"""
        try:
            # Build query filter
            query_filter = {}
            if search_request.documentIds:
                query_filter["documentId"] = {"$in": search_request.documentIds}
            if search_request.fileTypes:
                query_filter["metadata.fileType"] = {"$in": search_request.fileTypes}

            # Get documents from the collection
            cursor = database.collection.find(query_filter)
            documents = await cursor.to_list(length=None)

            if not documents:
                logger.warning("No documents found in collection")
                return []

            # Calculate similarities
            similarities = []
            query_vec = np.array(query_embedding).reshape(1, -1)

            for doc in documents:
                if 'embedding' in doc and doc['embedding']:
                    try:
                        doc_vec = np.array(doc['embedding']).reshape(1, -1)

                        # Ensure dimensions match
                        if doc_vec.shape[1] != query_vec.shape[1]:
                            logger.warning(f"Dimension mismatch: query={query_vec.shape[1]}, doc={doc_vec.shape[1]}")
                            continue

                        similarity = cosine_similarity(query_vec, doc_vec)[0][0]
                        similarities.append({
                            'document': doc,
                            'score': float(similarity)
                        })
                    except Exception as vec_error:
                        logger.warning(f"Error calculating similarity for document {doc.get('_id')}: {vec_error}")
                        continue

            # Sort by similarity score (descending)
            similarities.sort(key=lambda x: x['score'], reverse=True)

            # Get limit
            limit = search_request.limit or settings.TOP_K_RESULTS

            # Format results to match expected structure
            results = []
            for item in similarities[:limit]:
                doc = item['document']
                results.append({
                    'documentId': doc.get('documentId', str(doc.get('_id', ''))),
                    'fileName': doc.get('fileName', 'Unknown'),
                    'content': doc.get('content', ''),
                    'chunkIndex': doc.get('chunkIndex', 0),
                    'metadata': doc.get('metadata', {}),
                    'score': item['score']
                })

            logger.info(f"Fallback vector search returned {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"Error in fallback vector search: {e}")
            return []

    async def check_vector_index_status(self) -> Dict[str, Any]:
        """Check if vector search index exists and is ready"""
        try:
            # Get embedding dimension from AI router
            embedding_dim = await ai_service_router.get_embedding_dimension()

            # Try a simple vector search to check if index exists
            test_embedding = [0.0] * embedding_dim
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": settings.VECTOR_INDEX_NAME,
                        "path": "embedding",
                        "queryVector": test_embedding,
                        "numCandidates": 1,
                        "limit": 1
                    }
                },
                {"$limit": 1}
            ]

            cursor = database.collection.aggregate(pipeline)
            await cursor.to_list(length=1)

            return {
                "status": "available",
                "message": "Vector search index is available and working",
                "embedding_dimension": embedding_dim
            }

        except Exception as e:
            error_msg = str(e).lower()
            if any(keyword in error_msg for keyword in ['embedding is not indexed as vector', 'vector index']):
                return {
                    "status": "missing",
                    "message": "Vector search index is not available, using fallback search",
                    "embedding_dimension": await ai_service_router.get_embedding_dimension()
                }
            else:
                return {
                    "status": "error",
                    "message": f"Error checking vector index: {e}"
                }

    async def get_service_health(self) -> Dict[str, Any]:
        """Get overall service health including AI service connectivity"""
        try:
            ai_health = await ai_service_router.health_check()
            vector_status = await self.check_vector_index_status()

            return {
                "search_service": "healthy",
                "ai_service": ai_health,
                "vector_index": vector_status,
                "timestamp": time.time()
            }
        except Exception as e:
            return {
                "search_service": "unhealthy",
                "error": str(e),
                "timestamp": time.time()
            }


search_service = SearchService()