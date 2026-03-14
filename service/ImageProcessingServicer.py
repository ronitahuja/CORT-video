from bson import ObjectId
import grpc
import cv2
import dotenv
import os
import logging
import urllib.request
from insightface.utils import face_align
import time
import numpy as np
import json

from helpers import ModelManager

import video_processing_pb2
import video_processing_pb2_grpc

np.float = float

dotenv.load_dotenv()


logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTANTS_PATH = os.path.join(PROJECT_ROOT, "constants.json")


class ImageProcessingServicer(video_processing_pb2_grpc.ImageProcessingServicer):

    def __init__(self, mongo_helper, qdrant_helper, s3_helper):
        self.mongo_helper = mongo_helper
        self.qdrant_helper = qdrant_helper
        self.s3_helper = s3_helper

        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)

        self.job_collection = constants["mongo_collections"]["jobs"]
        self.face_embeddings_collection = constants["qdrant_collections"][
            "face_embeddings"
        ]
        self.video_collections = constants["mongo_collections"]["videos"]
        self.track_collections = constants["mongo_collections"]["tracks"]

        self.detector, self.recognizer = ModelManager.load_models()

    def ProcessImage(self, request, context):

        start_time = time.time()
        try:
            s3Key = request.s3Key
            bucket = request.bucket
            fileName = request.fileName

            if not bucket or not s3Key:
                raise ValueError("Invalid request")

            presigned_url = self.s3_helper.get_presigned_url(bucket, s3Key, 604800)

            logger.info(f"{presigned_url=}================================")

            resp = urllib.request.urlopen(presigned_url)
            image_bytes = resp.read()

            image_np = np.asarray(bytearray(image_bytes), dtype=np.uint8)
            img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            faces, kps = self.detector.detect(img, input_size=(640, 640))

            logger.info(f"Faces detected: {len(faces)}")

            segments = []
            seen_tracks = set()

            for i, face in enumerate(faces):
                x1, y1, x2, y2 = map(int, np.round(face[:4]))

                h, w, _ = img.shape

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                aimg = face_align.norm_crop(img, landmark=kps[i])
                vector = self.recognizer.get_feat(aimg)[0]
                vector = vector / np.linalg.norm(vector)

                response = self.qdrant_helper.search(
                    collection_name=self.face_embeddings_collection,
                    query_vector=vector,
                    top_k=200,
                )

                if not response["success"]:
                    logger.error("Qdrant search failed: %s", response.get("error"))
                    continue

                points = response["result"].points
                if not points:
                    continue

                logger.info(f"Similar faces found: {points} for face {i} coordinates: {(x1, y1, x2, y2)}")
                for point in points:
                    if point.score < 0.4:
                        continue

                    logger.info(f"{point.score=}**************************")
                    payload = point.payload or {}

                    videoId = payload.get("videoId")
                    trackId = payload.get("trackId")

                    if not videoId or not trackId or (videoId, trackId) in seen_tracks:
                        continue

                    seen_tracks.add((videoId, trackId))

                    track_doc = self.mongo_helper.find(
                        self.track_collections, {"_id": videoId + "_" + str(trackId)}
                    )
                    video_data_doc = self.mongo_helper.find(
                        self.video_collections, {"_id": ObjectId(videoId)}
                    )

                    if not track_doc["success"] or not video_data_doc["success"]:
                        logger.error("MongoDB query failed for track or video data")
                        continue

                    video_data_doc = next(video_data_doc["cursor"], None)
                    track_doc = next(track_doc["cursor"], None)

                    s3_url = self.s3_helper.get_presigned_url(
                        video_data_doc["bucket"], video_data_doc["s3Key"]
                    )
                    boxes = track_doc.get("coordinates", [])

                    boxes_proto = [
                        video_processing_pb2.Coordinate(
                            frame=box[0], x1=box[1], y1=box[2], x2=box[3], y2=box[4]
                        )
                        for box in boxes
                    ]

                    segments.append(
                        video_processing_pb2.VideoSegment(
                            s3Url=s3_url,
                            startTime=track_doc["startTime"],
                            endTime=track_doc["endTime"],
                            boxes=boxes_proto,
                        )
                    )

            return video_processing_pb2.ProcessImageResponse(segments=segments)

        except Exception as e:
            logger.exception("Image processing failed")

            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

            return video_processing_pb2.ProcessImageResponse()
