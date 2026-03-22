import os
import uuid
import logging
import warnings
import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

logger = logging.getLogger(__name__)


class QdrantHelper:
    """Helper class for Qdrant vector database operations"""

    def __init__(self):
        """Initialize Qdrant client with credentials from environment variables"""
        logger.info("Initializing Qdrant client")

        try:
            qdrant_url = os.getenv("QDRANT_URL")
            qdrant_api_key = os.getenv("QDRANT_API_KEY")
            vector_size = os.getenv("VECTOR_SIZE", "512")

            if not qdrant_url:
                raise ValueError("QDRANT_URL environment variable is not set")

            self._VECTOR_SIZE = int(vector_size)

            self._client = QdrantClient(
                url=qdrant_url,
                api_key=qdrant_api_key,
                timeout=30.0,
                prefer_grpc=False,
            )

            logger.info(f"Qdrant client initialized successfully (vector_size={self._VECTOR_SIZE})")

            self._setup_payload_indexes()

        except ValueError as e:
            logger.error(f"Configuration error: {str(e)}")
            raise
        except Exception as e:
            logger.exception("Failed to initialize Qdrant client")
            raise RuntimeError(f"Qdrant initialization failed: {str(e)}")

    def _validate_vector(self, vector):
        """
        Validate vector dimensions and type

        Args:
            vector: Vector to validate

        Raises:
            ValueError: If vector is invalid
        """
        if vector is None or len(vector) == 0:
            raise ValueError("Vector is empty")

        if len(vector) != self._VECTOR_SIZE:
            raise ValueError(
                f"Invalid vector size. Expected {self._VECTOR_SIZE}, got {len(vector)}"
            )

        # Check for NaN or Inf values
        np_vector = np.array(vector, dtype=np.float32)
        if np.any(np.isnan(np_vector)) or np.any(np.isinf(np_vector)):
            raise ValueError("Vector contains NaN or Inf values")

    def _setup_payload_indexes(self):
        """Create payload indexes required for filtering"""
        collection_name = "face_embeddings"

        if not self._client.collection_exists(collection_name):
            logger.warning(f"Collection '{collection_name}' does not exist yet, skipping index setup")
            return

        self._client.create_payload_index(
            collection_name=collection_name,
            field_name="trackScore",
            field_schema=models.PayloadSchemaType.FLOAT,
        )
        logger.info("Payload index ensured for trackScore")

    def _ensure_collection(self, collection_name):
        """
        Ensure collection exists

        Args:
            collection_name (str): Name of the collection

        Raises:
            ValueError: If collection does not exist
        """
        if not self._client.collection_exists(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

    def create_collection(self, collection_name, vector_size=None, distance=None):
        """
        Create a new collection

        Args:
            collection_name (str): Name of the collection
            vector_size (int, optional): Vector dimension size (default: from env)
            distance (str, optional): Distance metric ('cosine', 'euclid', 'dot') (default: 'cosine')

        Returns:
            dict: {"success": bool, "message": str, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if self._client.collection_exists(collection_name):
                logger.info(f"Collection '{collection_name}' already exists")
                return {"success": True, "message": "Collection already exists"}

            # Map distance parameter to Qdrant Distance enum
            distance_map = {
                "cosine": models.Distance.COSINE,
                "euclid": models.Distance.EUCLID,
                "euclidean": models.Distance.EUCLID,
                "dot": models.Distance.DOT,
            }

            distance_metric = distance_map.get(
                (distance or "cosine").lower(), models.Distance.COSINE
            )

            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size or self._VECTOR_SIZE,
                    distance=distance_metric,
                ),
            )

            logger.info(f"Collection '{collection_name}' created successfully")
            return {"success": True, "message": "Collection created"}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error creating collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error creating collection {collection_name}")
            return {"success": False, "error": str(e)}

    def delete_collection(self, collection_name):
        """
        Delete a collection

        Args:
            collection_name (str): Name of the collection

        Returns:
            dict: {"success": bool, "message": str, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if not self._client.collection_exists(collection_name):
                logger.warning(f"Collection '{collection_name}' does not exist")
                return {"success": True, "message": "Collection does not exist"}

            self._client.delete_collection(collection_name)

            logger.info(f"Collection '{collection_name}' deleted successfully")
            return {"success": True, "message": "Collection deleted"}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error deleting collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error deleting collection {collection_name}")
            return {"success": False, "error": str(e)}

    def upsert(self, collection_name, points):
        """
        Insert or update points in a collection

        Args:
            collection_name (str): Name of the collection
            points (list): List of points, each with 'vector' and optional 'id', 'payload'

        Returns:
            dict: {"success": bool, "count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            self._ensure_collection(collection_name)

            if not points:
                logger.debug("No points provided for upsert")
                return {"success": True, "count": 0, "message": "No points provided"}

            qdrant_points = []

            for i, point in enumerate(points):
                if not isinstance(point, dict):
                    raise ValueError(f"Point at index {i} is not a dictionary")

                if "vector" not in point:
                    raise ValueError(f"Point at index {i} is missing 'vector' field")

                vector = point["vector"]
                self._validate_vector(vector)

                qdrant_points.append(
                    models.PointStruct(
                        id=point.get("id", uuid.uuid4().hex),
                        vector=vector,
                        payload=point.get("payload", {}),
                    )
                )

            result = self._client.upsert(
                collection_name=collection_name, points=qdrant_points
            )

            logger.info(f"Upserted {len(qdrant_points)} points into {collection_name}")
            return {"success": True, "count": len(qdrant_points)}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error upserting to {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error upserting to {collection_name}")
            return {"success": False, "error": str(e)}

    def upload_points(self, collection_name, points):
        """
        Upload points to a collection (deprecated, use upsert instead)

        Args:
            collection_name (str): Name of the collection
            points (list): List of points

        Returns:
            dict: {"success": bool, "result": any, "error": str (optional)}
        """
        warnings.warn(
            "upload_points is deprecated, use upsert instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.upsert(collection_name, points)

    def update_payload(self, collection_name, point_id, payload):
        """
        Update the payload of a specific point

        Args:
            collection_name (str): Name of the collection
            point_id (str): ID of the point to update
            payload (dict): New payload data

        Returns:
            dict: {"success": bool, "message": str, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if not point_id:
                raise ValueError("Point ID is required")

            if not isinstance(payload, dict):
                raise ValueError("Payload must be a dictionary")

            self._ensure_collection(collection_name)

            result = self._client.set_payload(
                collection_name=collection_name,
                payload=payload,
                points=[point_id],
            )

            logger.info(f"Updated payload for point {point_id} in {collection_name}")
            return {"success": True, "message": "Payload updated"}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error updating payload in {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error updating payload in {collection_name}")
            return {"success": False, "error": str(e)}

    def search(self, collection_name, query_vector, top_k=5, score_threshold=None, query_filter=None):
        """
        Search for similar vectors in a collection

        Args:
            collection_name (str): Name of the collection
            query_vector (list): Query vector
            top_k (int): Number of results to return (default: 5)
            score_threshold (float, optional): Minimum score threshold
            query_filter (dict, optional): Filter conditions

        Returns:
            dict: {"success": bool, "result": SearchResult, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if top_k <= 0:
                raise ValueError("top_k must be greater than 0")

            self._ensure_collection(collection_name)
            self._validate_vector(query_vector)

            np_vector = np.array(query_vector, dtype=np.float32).tolist()

            search_result = self._client.query_points(
                collection_name=collection_name,
                query=np_vector,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=query_filter,
            )

            logger.debug(
                f"Search executed on {collection_name}: found {len(search_result.points)} results"
            )
            return {"success": True, "result": search_result}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error searching {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error searching {collection_name}")
            return {"success": False, "error": str(e)}

    def delete_points(self, collection_name, point_ids):
        """
        Delete specific points from a collection

        Args:
            collection_name (str): Name of the collection
            point_ids (list): List of point IDs to delete

        Returns:
            dict: {"success": bool, "count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if not point_ids:
                raise ValueError("Point IDs list is required")

            self._ensure_collection(collection_name)

            self._client.delete(
                collection_name=collection_name,
                points_selector=models.PointIdsList(points=point_ids),
            )

            logger.info(f"Deleted {len(point_ids)} points from {collection_name}")
            return {"success": True, "count": len(point_ids)}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error deleting points from {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error deleting points from {collection_name}")
            return {"success": False, "error": str(e)}

    def get_collection_info(self, collection_name):
        """
        Get information about a collection

        Args:
            collection_name (str): Name of the collection

        Returns:
            dict: {"success": bool, "info": dict, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            self._ensure_collection(collection_name)

            info = self._client.get_collection(collection_name)

            logger.debug(f"Retrieved info for collection {collection_name}")
            return {"success": True, "info": info}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except UnexpectedResponse as e:
            logger.exception(f"Qdrant API error getting info for {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception(f"Unexpected error getting info for {collection_name}")
            return {"success": False, "error": str(e)}

    def health_check(self):
        """
        Check if Qdrant connection is healthy

        Returns:
            dict: {"success": bool, "status": str, "error": str (optional)}
        """
        try:
            # Simple health check by listing collections
            self._client.get_collections()
            return {"success": True, "status": "healthy"}
        except UnexpectedResponse as e:
            logger.error(f"Qdrant health check failed: {str(e)}")
            return {"success": False, "status": "unhealthy", "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error in Qdrant health check")
            return {"success": False, "status": "unhealthy", "error": str(e)}

    def close(self):
        """Close the Qdrant client connection"""
        try:
            self._client.close()
            logger.info("Qdrant client connection closed")
        except Exception as e:
            logger.exception("Error closing Qdrant client")
