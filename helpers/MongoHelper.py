import os
import logging
from pymongo import MongoClient
from pymongo.errors import PyMongoError, ConnectionFailure

logger = logging.getLogger(__name__)


class MongoHelper:
    """Helper class for MongoDB operations"""

    def __init__(self):
        """Initialize MongoDB client with credentials from environment variables"""
        logger.info("Initializing MongoDB connection")

        try:
            mongo_uri = os.getenv("MONGO_URI")
            mongo_db = os.getenv("MONGO_DB")

            if not mongo_uri:
                raise ValueError("MONGO_URI environment variable is not set")
            if not mongo_db:
                raise ValueError("MONGO_DB environment variable is not set")

            self._client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=30000,
                maxPoolSize=50,
                minPoolSize=10,
            )

            self.db = self._client[mongo_db]

            # Test connection
            self._client.admin.command("ping")
            logger.info(f"MongoDB connection established to database: {mongo_db}")

        except ValueError as e:
            logger.error(f"Configuration error: {str(e)}")
            raise
        except ConnectionFailure as e:
            logger.exception("Failed to connect to MongoDB")
            raise RuntimeError(f"MongoDB connection failed: {str(e)}")
        except Exception as e:
            logger.exception("Unexpected error initializing MongoDB")
            raise RuntimeError(f"MongoDB initialization failed: {str(e)}")

    def insert(self, collection_name, document):
        """
        Insert a single document into a collection

        Args:
            collection_name (str): Name of the collection
            document (dict): Document to insert

        Returns:
            dict: {"success": bool, "inserted_id": ObjectId, "error": str (optional)}
        """
        try:
            if not document:
                raise ValueError("Document is empty")

            if not collection_name:
                raise ValueError("Collection name is required")

            collection = self.db[collection_name]
            result = collection.insert_one(document)

            logger.info(f"Document inserted into {collection_name}: {result.inserted_id}")
            return {"success": True, "inserted_id": result.inserted_id}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB insert failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during insert")
            return {"success": False, "error": str(e)}

    def insert_many(self, collection_name, documents):
        """
        Insert multiple documents into a collection

        Args:
            collection_name (str): Name of the collection
            documents (list): List of documents to insert

        Returns:
            dict: {"success": bool, "inserted_ids": list, "error": str (optional)}
        """
        try:
            if not documents:
                raise ValueError("Documents list is empty")

            if not collection_name:
                raise ValueError("Collection name is required")

            collection = self.db[collection_name]
            result = collection.insert_many(documents)

            logger.info(f"{len(result.inserted_ids)} documents inserted into {collection_name}")
            return {"success": True, "inserted_ids": result.inserted_ids}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB insert_many failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during insert_many")
            return {"success": False, "error": str(e)}

    def find(self, collection_name, query, projection=None, limit=0):
        """
        Find documents in a collection

        Args:
            collection_name (str): Name of the collection
            query (dict): Query filter
            projection (dict, optional): Fields to include/exclude
            limit (int, optional): Maximum number of documents to return

        Returns:
            dict: {"success": bool, "cursor": Cursor, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            collection = self.db[collection_name]
            cursor = collection.find(query, projection).limit(limit)

            logger.debug(f"Find query executed on {collection_name}")
            return {"success": True, "cursor": cursor}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB find failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during find")
            return {"success": False, "error": str(e)}

    def find_one(self, collection_name, query, projection=None):
        """
        Find a single document in a collection

        Args:
            collection_name (str): Name of the collection
            query (dict): Query filter
            projection (dict, optional): Fields to include/exclude

        Returns:
            dict: {"success": bool, "document": dict, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            collection = self.db[collection_name]
            document = collection.find_one(query, projection)

            logger.debug(f"Find_one query executed on {collection_name}")
            return {"success": True, "document": document}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB find_one failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during find_one")
            return {"success": False, "error": str(e)}

    def update(self, collection_name, query, update, upsert=False):
        """
        Update documents in a collection

        Args:
            collection_name (str): Name of the collection
            query (dict): Query filter
            update (dict): Update operations
            upsert (bool): Insert if no match found (default: False)

        Returns:
            dict: {"success": bool, "matched_count": int, "modified_count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if not update:
                raise ValueError("Update operations are required")

            collection = self.db[collection_name]
            result = collection.update_many(query, update, upsert=upsert)

            logger.info(
                f"Update executed on {collection_name}: "
                f"matched={result.matched_count}, modified={result.modified_count}"
            )
            return {
                "success": True,
                "matched_count": result.matched_count,
                "modified_count": result.modified_count,
                "upserted_id": result.upserted_id if upsert else None,
            }

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB update failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during update")
            return {"success": False, "error": str(e)}

    def update_one(self, collection_name, query, update, upsert=False):
        """
        Update a single document in a collection

        Args:
            collection_name (str): Name of the collection
            query (dict): Query filter
            update (dict): Update operations
            upsert (bool): Insert if no match found (default: False)

        Returns:
            dict: {"success": bool, "matched_count": int, "modified_count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if not update:
                raise ValueError("Update operations are required")

            collection = self.db[collection_name]
            result = collection.update_one(query, update, upsert=upsert)

            logger.info(
                f"Update_one executed on {collection_name}: "
                f"matched={result.matched_count}, modified={result.modified_count}"
            )
            return {
                "success": True,
                "matched_count": result.matched_count,
                "modified_count": result.modified_count,
                "upserted_id": result.upserted_id if upsert else None,
            }

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB update_one failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during update_one")
            return {"success": False, "error": str(e)}

    def delete(self, collection_name, query):
        """
        Delete documents from a collection

        Args:
            collection_name (str): Name of the collection
            query (dict): Query filter

        Returns:
            dict: {"success": bool, "deleted_count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            collection = self.db[collection_name]
            result = collection.delete_many(query)

            logger.info(f"Delete executed on {collection_name}: deleted={result.deleted_count}")
            return {"success": True, "deleted_count": result.deleted_count}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB delete failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during delete")
            return {"success": False, "error": str(e)}

    def count_documents(self, collection_name, query=None):
        """
        Count documents in a collection

        Args:
            collection_name (str): Name of the collection
            query (dict, optional): Query filter (default: {})

        Returns:
            dict: {"success": bool, "count": int, "error": str (optional)}
        """
        try:
            if not collection_name:
                raise ValueError("Collection name is required")

            if query is None:
                query = {}

            collection = self.db[collection_name]
            count = collection.count_documents(query)

            logger.debug(f"Count executed on {collection_name}: count={count}")
            return {"success": True, "count": count}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except PyMongoError as e:
            logger.exception(f"MongoDB count failed for collection {collection_name}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error during count")
            return {"success": False, "error": str(e)}

    def health_check(self):
        """
        Check if MongoDB connection is healthy

        Returns:
            dict: {"success": bool, "status": str, "error": str (optional)}
        """
        try:
            self._client.admin.command("ping")
            return {"success": True, "status": "healthy"}
        except PyMongoError as e:
            logger.error(f"MongoDB health check failed: {str(e)}")
            return {"success": False, "status": "unhealthy", "error": str(e)}

    def close(self):
        """Close the MongoDB connection"""
        try:
            self._client.close()
            logger.info("MongoDB connection closed")
        except Exception as e:
            logger.exception("Error closing MongoDB connection")
