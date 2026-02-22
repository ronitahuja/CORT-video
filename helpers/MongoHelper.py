from pymongo import MongoClient
from pymongo.errors import PyMongoError
import os
import logging

logger = logging.getLogger(__name__)


class MongoHelper:
    def __init__(self):
        logger.info("Creating MongoDB connection")

        self.client = MongoClient(
            os.getenv("MONGO_URI"),
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=5000,
        )

        self.db = self.client[os.getenv("MONGO_DB")]

    def insert(self, collection_name, document):
        try:
            if not document:
                raise ValueError("Document is empty")

            collection = self.db[collection_name]
            result = collection.insert_one(document)

            return {"success": True, "inserted_id": result.inserted_id}

        except (ValueError, PyMongoError) as e:
            logger.exception("Mongo insert failed")
            return {"success": False, "error": str(e)}

    def insert_many(self, collection_name, documents):
        try:
            if not documents:
                raise ValueError("Documents list is empty")

            collection = self.db[collection_name]
            result = collection.insert_many(documents)

            return {"success": True, "inserted_ids": result.inserted_ids}

        except (ValueError, PyMongoError) as e:
            logger.exception("Mongo insert_many failed")
            return {"success": False, "error": str(e)}

    def find(self, collection_name, query):
        try:
            collection = self.db[collection_name]
            cursor = collection.find(query)

            return {"success": True, "cursor": cursor}

        except PyMongoError as e:
            logger.exception("Mongo find failed")
            return {"success": False, "error": str(e)}

    def update(self, collection_name, query, update, upsert=False):
        try:
            collection = self.db[collection_name]
            result = collection.update_many(query, update, upsert=upsert)

            return {
                "success": True,
                "matched_count": result.matched_count,
                "modified_count": result.modified_count,
            }

        except PyMongoError as e:
            logger.exception("Mongo update failed")
            return {"success": False, "error": str(e)}
