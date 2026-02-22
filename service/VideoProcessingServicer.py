import grpc
import cv2
import time
import dotenv
import os
import logging
from insightface.utils import face_align


import numpy as np

np.float = float

from yolox.tracker.byte_tracker import BYTETracker
import json
import argparse

dotenv.load_dotenv()

from helpers import ModelManager


import video_processing_pb2
import video_processing_pb2_grpc

logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTANTS_PATH = os.path.join(PROJECT_ROOT, "constants.json")


class VideoProcessingServicer(video_processing_pb2_grpc.VideoProcessingServicer):

    def __init__(self, mongo_helper, qdrant_helper, s3_helper):
        self.mongo_helper = mongo_helper
        self.qdrant_helper = qdrant_helper
        self.s3_helper = s3_helper

        self._BATCH_SIZE = 128

        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)

        self.job_collection = constants["mongo_collections"]["jobs"]
        self.face_embeddings_collection = constants["qdrant_collections"][
            "face_embeddings"
        ]
        self.video_collections = constants["mongo_collections"]["videos"]
        self.track_collections = constants["mongo_collections"]["tracks"]

        self.tracker_args = argparse.Namespace(
            track_thresh=0.5,  # Detection confidence threshold for tracking
            match_thresh=0.8,  # IOU threshold for matching detections to existing tracks
            track_buffer=30,  # Number of frames to keep "lost" tracks before deleting them
            aspect_ratio_thresh=3.0,  # Aspect ratio threshold for filtering detections
            min_box_area=1.0,
            mot20=False,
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
            videoId = request.videoId

            if not bucket or not s3Key:
                raise ValueError("Invalid request: bucket or s3Key missing")

            presigned_url = self.s3_helper.get_presigned_url(
                bucket, s3Key, expires_in=3600
            )

            cap = cv2.VideoCapture(presigned_url)

            if not cap.isOpened():
                raise RuntimeError("Failed to open video stream")

            fps = cap.get(cv2.CAP_PROP_FPS)

            # logger.info(f"Video opened successfully: {fileName}, FPS: {fps}")

            if fps <= 0:
                fps = 30

            frame_count = 0

            points_to_upsert = []

            tracker = BYTETracker(args=self.tracker_args, frame_rate=fps)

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

                    online_targets = tracker.update(
                        output_results=detections, img_info=img_info, img_size=img_size
                    )

                for target in online_targets:
                    x1, y1, x2, y2 = map(int, target.tlbr)
                    track_id = target.track_id

                    if track_id not in track_frame_counts:
                        track_frame_counts[track_id] = 0

                    track_frame_counts[track_id] += 1

                    if track_id not in track_boxes:
                        track_boxes[track_id] = []
                    track_boxes[track_id].append(
                        [track_frame_counts[track_id], x1, y1, x2, y2]
                    )

                    if track_id not in track_times:
                        track_times[track_id] = {
                            "start": timestamp_sec,
                            "end": timestamp_sec,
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
                    "payload": {"videoId": videoId, "trackId": track_id},
                }

                points_to_upsert.append(point)
                self.mongo_helper.update(
                    collection_name=self.track_collections,
                    query={"_id": videoId + "_" + str(track_id)},
                    update={
                        "$set": {
                            "videoId": videoId,
                            "startTime": track_times[track_id]["start"],
                            "endTime": track_times[track_id]["end"],
                            "trackId": track_id,
                            "coordinates": track_boxes[track_id],
                            "fps": fps,
                        }
                    },
                    upsert=True,
                )

                if len(points_to_upsert) >= self._BATCH_SIZE:
                    self.qdrant_helper.upsert(
                        self.face_embeddings_collection, points_to_upsert
                    )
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

            return video_processing_pb2.ProcessVideoResponse(result="Processing failed")

        # finally:
        #     if local_path and os.path.exists(local_path):
        #         os.remove(local_path)
