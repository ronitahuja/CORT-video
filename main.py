import grpc
from concurrent import futures
from insightface.model_zoo import get_model
import dotenv
import os
import logging
import numpy as np


from helpers import S3Helper
from helpers import MongoHelper
from helpers import QdrantHelper

from service import ImageProcessingServicer
from service import VideoProcessingServicer

import video_processing_pb2_grpc

np.float = float
dotenv.load_dotenv()

logger = logging.getLogger(__name__)

def serve():
    mongo_helper = MongoHelper()
    qdrant_helper = QdrantHelper()
    s3_helper = S3Helper()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))

    video_processing_pb2_grpc.add_VideoProcessingServicer_to_server(
        VideoProcessingServicer(mongo_helper, qdrant_helper, s3_helper), server
    )

    video_processing_pb2_grpc.add_ImageProcessingServicer_to_server(
        ImageProcessingServicer(mongo_helper, qdrant_helper, s3_helper), server
    )

    port = os.getenv("PORT", "50051")

    server.add_insecure_port(f"[::]:{port}")

    server.start()

    logger.info(f"Python gRPC Server Running on port {port}")

    server.wait_for_termination()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve()
