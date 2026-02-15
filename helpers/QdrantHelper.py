from qdrant_client import QdrantClient, models
import os
import uuid
import logging
import warnings
import numpy as np

logger = logging.getLogger(__name__)

class QdrantHelper:
    def __init__(self):
        logger.info("initializing Qdrant client")

        self._VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "512"))

        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"), 
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=10.0
        )
    
    def _validate_vector(self, vector):

        if vector is None or len(vector) == 0:
            raise ValueError("Vector is empty")

        if len(vector) != self._VECTOR_SIZE:
            raise ValueError(
                f"Invalid vector size. Expected {self._VECTOR_SIZE}, got {len(vector)}"
            )

    def _ensure_collection(self, collection_name):

        if not self.client.collection_exists(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")
        
    def create_collection(self, collection_name, vector_size=None):

        if self.client.collection_exists(collection_name):
            logger.info(f"Collection '{collection_name}' already exists")
            return
        
        self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size or self._VECTOR_SIZE,
                    distance=models.Distance.COSINE  # or DOT / EUCLID
                )
            )

    def upsert(self, collection_name, points):
        try:
            self._ensure_collection(collection_name)

            if not points:
                return {"success": True, "result": "No points provided"}

            qdrant_points = []
            
            for point in points:
                vector = point["vector"]
                self._validate_vector(vector)  

                qdrant_points.append(
                    models.PointStruct(
                        id=point.get("id", uuid.uuid4().hex),
                        vector=vector,
                        payload=point.get("payload", {})
                    )
                )

            result = self.client.upsert(
                collection_name=collection_name,
                points=qdrant_points
            )

            return {"success": True, "result": result}

        except Exception as e:
            logger.exception("Qdrant upsert failed") 
            return {"success": False, "error": str(e)}
    
    def upload_points(self, collection_name, points):
        try:            
            warnings.warn(
                "upload_points is deprecated, use upsert instead",
                DeprecationWarning,
                stacklevel=2
            )
            self._ensure_collection(collection_name)

            if not points:
                return {"success": True, "result": "No points provided"}

            qdrant_points = []

            for point in points:
                vector = point["vector"]
                self._validate_vector(vector)  

                qdrant_points.append(
                    models.PointStruct(
                        id=point.get("id", uuid.uuid4().hex),
                        vector=vector,
                        payload=point.get("payload", {})
                    )
                )

            result = self.client.upload_points(
                collection_name=collection_name,
                points=qdrant_points
            )

            return {
                "success": True,
                "result": result
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def update_payload(self, collection_name, point_id, payload):
        try:
            self._ensure_collection(collection_name)
            
            result = self.client.set_payload(
                collection_name=collection_name,
                point_id=point_id,
                payload=payload
            )

            return {
                "success": True,
                "result": result
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
        
    def search(self, collection_name, query_vector, top_k=5):
        try:
            self._ensure_collection(collection_name)
            self._validate_vector(query_vector)

            np_vector = np.array(query_vector, dtype=np.float32)
            
            search_result = self.client.query_points(
                collection_name=collection_name,
                query=np_vector,
                limit=top_k
            )

            return {
                "success": True,
                "result": search_result
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }