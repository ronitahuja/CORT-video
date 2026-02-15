import grpc
from concurrent import futures
import cv2
import time
from insightface.model_zoo import get_model
import dotenv
import os
import onnxruntime as ort
import logging
from threading import Lock
import matplotlib.pyplot as plt
import urllib.request
import numpy as np

dotenv.load_dotenv()

from helpers import S3Helper
from helpers import MongoHelper
from helpers import QdrantHelper
from helpers import ModelManager

import json

import video_processing_pb2
import video_processing_pb2_grpc

logger = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONSTANTS_PATH = os.path.join(BASE_DIR, "constants.json")

class VideoProcessingServicer(video_processing_pb2_grpc.VideoProcessingServicer):

    def __init__(self, mongo_helper, qdrant_helper):
        self.mongo_helper = mongo_helper
        self.qdrant_helper = qdrant_helper

        self._BATCH_SIZE = 128

        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)

        self.job_collection = constants["mongo_collections"]["jobs"] 
        self.face_embeddings_collection = constants["qdrant_collections"]["face_embeddings"]

        self.detector, self.recognizer = ModelManager.load_models()

        # self._model_lock = Lock()

    def ProcessVideo(self, request, context):

        start_time = time.time()

        try:
            s3Key = request.s3Key
            bucket = request.bucket
            fileName = request.fileName
            videoId= request.videoId

            if not bucket or not s3Key:
                raise ValueError("Invalid request: bucket or s3Key missing")

            presigned_url = S3Helper.get_presigned_url(
                bucket, s3Key, expires_in=3600
            )

            cap = cv2.VideoCapture(presigned_url)

            if not cap.isOpened():
                raise RuntimeError("Failed to open video stream")

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30

            frame_count = 0

            points_to_upsert = []
            # debug_dir = "debug"
            # os.makedirs(debug_dir, exist_ok=True)

            while True:

                if not context.is_active():
                    logger.warning("Client cancelled request")
                    break

                ret, frame = cap.read()

                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if not ret or frame is None:
                    break

                if frame.size == 0:
                    continue

                frame_count += 1

                # cv2.imwrite(f"debug/frame_{frame_count}.jpg", frame)
                
                timestamp_sec = frame_count / fps                

                # with self._model_lock:
                faces, _ = self.detector.detect(frame, input_size=(640, 640))

                for face in faces:
                    x1, y1, x2, y2 = map(int, np.round(face[:4]))

                    h, w, _ = frame.shape

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)

                    crop = frame[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    # with self._model_lock:
                    vector = self.recognizer.get_feat(crop)[0]
                    
                    point = {
                        # "id": f"{videoId}_{frame_count}_{x1}_{y1}",
                        "vector": vector.tolist(),
                        "payload": {
                            "videoId": videoId,
                            "frame": frame_count,
                            "coordinates": [x1, y1, x2, y2], #top-left and bottom-right corners
                            "timestamp": timestamp_sec
                        }
                    }
                    points_to_upsert.append(point)

                    if len(points_to_upsert) >= self._BATCH_SIZE:
                        self.qdrant_helper.upsert(self.face_embeddings_collection, points_to_upsert)
                        points_to_upsert.clear()

            self.qdrant_helper.upsert(self.face_embeddings_collection, points_to_upsert)

            cap.release()

            total_time = time.time() - start_time

            logger.info(
                "Video processed",
                extra={
                    "frames": frame_count,
                    "execution_time_sec": round(total_time, 3)
                }
            )

            return video_processing_pb2.ProcessVideoResponse(
                result="Video processed successfully"
            )

        except Exception as e:
            logger.exception("Video processing failed")

            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

            return video_processing_pb2.ProcessVideoResponse(
                result="Processing failed"
            )

class ImageProcessingServicer(video_processing_pb2_grpc.ImageProcessingServicer):

    def __init__(self, mongo_helper, qdrant_helper):
        self.mongo_helper = mongo_helper
        self.qdrant_helper = qdrant_helper

        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)

        self.job_collection = constants["mongo_collections"]["jobs"] 
        self.face_embeddings_collection = constants["qdrant_collections"]["face_embeddings"]

        self.detector, self.recognizer = ModelManager.load_models()
    
    def ProcessImage(self, request, context):

        try:
            s3Key = request.s3Key
            bucket = request.bucket
            fileName = request.fileName

            if not bucket or not s3Key:
                raise ValueError("Invalid request")

            presigned_url = S3Helper.get_presigned_url(bucket, s3Key)

            resp = urllib.request.urlopen(presigned_url)
            image_bytes = resp.read()

            image_np = np.asarray(bytearray(image_bytes), dtype=np.uint8)
            img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            faces, _ = self.detector.detect(img, input_size=(640, 640))

            segments = []

            for face in faces:
                x1, y1, x2, y2 = map(int, np.round(face[:4]))

                h, w, _ = img.shape

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                crop = img[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                # with self._model_lock:
                vector = self.recognizer.get_feat(crop)[0]
                
                response=self.qdrant_helper.search(
                    collection_name=self.face_embeddings_collection,query_vector=vector,top_k=5
                )

                if not response["success"]:
                    logger.error("Qdrant search failed: %s", response.get("error"))
                    continue
                
                points = response["result"].points
                if not points:
                    continue

                for point in points:
                    if point.score < 0.4:
                        continue

                    payload = point.payload or {}

                    segments.append(
                        video_processing_pb2.VideoSegment(
                            videoId=payload.get("videoId"),
                            startTime=max(payload.get("timestamp") - 5.0, 0),
                            endTime=payload.get("timestamp") + 5.0
                        )
                    )
                    logger.info(f"{point.score=}**************************")

            return video_processing_pb2.ProcessImageResponse(
                segments=segments
            )
        
        except Exception as e:
            logger.exception("Image processing failed")

            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

            return video_processing_pb2.ProcessImageResponse()
        
def serve():
    mongo_helper = MongoHelper()
    qdrant_helper = QdrantHelper()

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10)
    )

    video_processing_pb2_grpc.add_VideoProcessingServicer_to_server(
        VideoProcessingServicer(mongo_helper, qdrant_helper),
        server
    )

    video_processing_pb2_grpc.add_ImageProcessingServicer_to_server(
        ImageProcessingServicer(mongo_helper, qdrant_helper),
        server
    )

    port = os.getenv("PORT", "50051")

    server.add_insecure_port(f"[::]:{port}")

    server.start()

    logger.info(f"Python gRPC Server Running on port {port}")

    server.wait_for_termination()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve()
