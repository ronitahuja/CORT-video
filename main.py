from bson import ObjectId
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
import tempfile
from insightface.utils import face_align


import numpy as np
np.float = float

from yolox.tracker.byte_tracker import BYTETracker
import json
import argparse

dotenv.load_dotenv()

from helpers import S3Helper
from helpers import MongoHelper
from helpers import QdrantHelper
from helpers import ModelManager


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
        self.video_collections = constants["mongo_collections"]["videos"]
        self.track_collections = constants["mongo_collections"]["tracks"]

        self.tracker_args = argparse.Namespace(
            track_thresh=0.5, # Detection confidence threshold for tracking
            match_thresh=0.8, # IOU threshold for matching detections to existing tracks
            track_buffer=30,  # Number of frames to keep "lost" tracks before deleting them
            aspect_ratio_thresh=3.0, # Aspect ratio threshold for filtering detections
            min_box_area=1.0,
            mot20=False
        )

        self.detector, self.recognizer = ModelManager.load_models()

        # self._model_lock = Lock()

    def ProcessVideo(self, request, context):

        start_time = time.time()
        # temp_dir = tempfile.gettempdir()
        # local_path = None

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

        
            # local_path = os.path.join(temp_dir, fileName)
            # local_path = S3Helper.download_file(bucket, s3Key,local_path)

            cap = cv2.VideoCapture(presigned_url)

            if not cap.isOpened():
                raise RuntimeError("Failed to open video stream")

            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # logger.info(f"Video opened successfully: {fileName}, FPS: {fps}")

            if fps <= 0:
                fps = 30

            frame_count = 0

            points_to_upsert = []

            tracker = BYTETracker(
                args=self.tracker_args,
                frame_rate=fps
            )

            track_times = {}
            track_vectors = {}
            track_boxes = {}
            track_frame_counts = {}

            while True:

                if not context.is_active():
                    logger.warning("Client cancelled request")
                    break

                ret, frame = cap.read()

                if not ret:
                    logger.info("Frame read failed / end of stream")
                    break

                if frame is None:
                    logger.warning("Null frame received")
                    continue

                if frame.size == 0:
                    logger.warning("Empty frame matrix")
                    continue

                # frame=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if not ret or frame is None:
                    break

                if frame.size == 0:
                    continue

                frame_count += 1

                timestamp_sec = (frame_count - 1) / fps

                # with self._model_lock:
                faces, kps = self.detector.detect(frame, input_size=(640, 640))

                img_info = (frame.shape[0], frame.shape[1])
                img_size = (640, 640)

                if faces is None or len(faces) == 0:
                    detections = np.empty((0, 5))
                else:
                    detections = []

                    for face in faces:
                        x1, y1, x2, y2, score = face[:5]
                        detections.append([x1, y1, x2, y2, score])

                    detections = np.array(detections)

                    online_targets = tracker.update(output_results=detections, img_info=img_info, img_size=img_size)

                for target in online_targets:
                    x1, y1, x2, y2 = map(int, target.tlbr)
                    track_id = target.track_id

                    if track_id not in track_frame_counts:
                        track_frame_counts[track_id] = 0

                    track_frame_counts[track_id] += 1

                    if track_id not in track_boxes:
                        track_boxes[track_id] = []
                    track_boxes[track_id].append([track_frame_counts[track_id], x1, y1, x2, y2])


                    if track_id not in track_times:
                        track_times[track_id] = {
                            "start": timestamp_sec,
                            "end": timestamp_sec
                        }
                    else:
                        track_times[track_id]["end"] = timestamp_sec

                    best_idx = None
                    best_iou = -1

                    for i, det in enumerate(detections):
                        cx = (det[0] + det[2]) / 2
                        cy = (det[1] + det[3]) / 2
                        tx = (x1 + x2) / 2
                        ty = (y1 + y2) / 2
                        dist = abs(cx - tx) + abs(cy - ty)
                        if best_idx is None or dist < best_iou:
                            best_iou = dist
                            best_idx = i

                    if best_idx is None:
                        continue

                    aimg = face_align.norm_crop(frame, landmark=kps[best_idx])
                    vector = self.recognizer.get_feat(aimg)[0]

                    if track_id not in track_vectors:
                        track_vectors[track_id] = []

                    track_vectors[track_id].append(vector)
                
            for track_id, vectors in track_vectors.items():
                if not vectors:
                    continue

                mean_vector = np.mean(vectors, axis=0)
                mean_vector = mean_vector / np.linalg.norm(mean_vector)

                point = {
                    # "id": f"{videoId}_{frame_count}_{x1}_{y1}",
                    "vector": mean_vector.tolist(),
                    "payload": {
                        "videoId": videoId,
                        "trackId": track_id
                    }
                }

                points_to_upsert.append(point)
                self.mongo_helper.update(
                    collection_name=self.track_collections,
                    query={"_id": videoId+"_"+str(track_id)},
                    update={"$set": {
                        "videoId": videoId,
                        "startTime": track_times[track_id]["start"],
                        "endTime": track_times[track_id]["end"],
                        "trackId": track_id,
                        "coordinates": track_boxes[track_id],
                        "fps": fps
                    }},
                    upsert=True
                )

                if len(points_to_upsert) >= self._BATCH_SIZE:
                    self.qdrant_helper.upsert(self.face_embeddings_collection, points_to_upsert)
                    points_to_upsert.clear()

            self.qdrant_helper.upsert(self.face_embeddings_collection, points_to_upsert)

            cap.release()
            total_time = time.time() - start_time
            logger.info(
                f"Video processed: frames={frame_count}, execution_time_sec={round(total_time, 3)}"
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
        
        # finally:
        #     if local_path and os.path.exists(local_path):
        #         os.remove(local_path)

class ImageProcessingServicer(video_processing_pb2_grpc.ImageProcessingServicer):

    def __init__(self, mongo_helper, qdrant_helper):
        self.mongo_helper = mongo_helper
        self.qdrant_helper = qdrant_helper

        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)

        self.job_collection = constants["mongo_collections"]["jobs"] 
        self.face_embeddings_collection = constants["qdrant_collections"]["face_embeddings"]
        self.video_collections = constants["mongo_collections"]["videos"]
        self.track_collections = constants["mongo_collections"]["tracks"]

        self.detector, self.recognizer = ModelManager.load_models()
    
    def ProcessImage(self, request, context):

        try:
            s3Key = request.s3Key
            bucket = request.bucket
            fileName = request.fileName

            if not bucket or not s3Key:
                raise ValueError("Invalid request")

            presigned_url = S3Helper.get_presigned_url(bucket, s3Key, 604800)

            logger.info(f"{presigned_url=}================================")

            resp = urllib.request.urlopen(presigned_url)
            image_bytes = resp.read()

            image_np = np.asarray(bytearray(image_bytes), dtype=np.uint8)
            img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

            # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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

                # with self._model_lock:
                aimg = face_align.norm_crop(img, landmark=kps[i])
                vector = self.recognizer.get_feat(aimg)[0]
                vector = vector / np.linalg.norm(vector)
                
                response=self.qdrant_helper.search(
                    collection_name=self.face_embeddings_collection,query_vector=vector,top_k=200
                )

                if not response["success"]:
                    logger.error("Qdrant search failed: %s", response.get("error"))
                    continue
                
                points = response["result"].points
                if not points:
                    continue
                    
                logger.info(f"{x1=}, {y1=}, {x2=}, {y2=}**************************")

                for point in points:
                    logger.info(f"{point.score=}**************************")
                    if point.score < 0.4:
                        continue

                    payload = point.payload or {}

                    videoId = payload.get("videoId")
                    trackId = payload.get("trackId")

                    if not videoId or not trackId or (videoId, trackId) in seen_tracks:
                        continue
                    
                    seen_tracks.add((videoId, trackId))

                    track_doc = self.mongo_helper.find(
                        self.track_collections,
                        {"_id": videoId + "_" + str(trackId)}
                    )
                    video_data_doc = self.mongo_helper.find(
                        self.video_collections,
                        {"_id": ObjectId(videoId)}
                    )


                    if not track_doc["success"] or not video_data_doc["success"]:
                        logger.error("MongoDB query failed for track or video data")
                        continue

                    video_data_doc = next(video_data_doc["cursor"], None)
                    track_doc = next(track_doc["cursor"], None)

                    s3_url=S3Helper.get_presigned_url(video_data_doc["bucket"], video_data_doc["s3Key"])
                    boxes = track_doc.get("coordinates", [])

                    boxes_proto = [
                        video_processing_pb2.Coordinate(
                            frame=box[0],
                            x1=box[1],
                            y1=box[2],
                            x2=box[3],
                            y2=box[4]
                        )
                        for box in boxes
                    ]

                    segments.append(
                        video_processing_pb2.VideoSegment(
                            s3Url=s3_url,
                            startTime=track_doc["startTime"],
                            endTime=track_doc["endTime"],
                            boxes=boxes_proto
                        )
                    )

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
