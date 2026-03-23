from fastapi import APIRouter, HTTPException, status
import cv2
import time
import dotenv
import os
import logging
from insightface.utils import face_align
import numpy as np

np.float = float

from helpers import ModelManager
from models import ProcessVideoRequest, ProcessVideoResponse

from yolox.tracker.byte_tracker import BYTETracker
import json
import argparse
from bson import ObjectId

dotenv.load_dotenv()

logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTANTS_PATH = os.path.join(PROJECT_ROOT, "constants.json")


def create_router(mongo_helper, qdrant_helper, s3_helper):
    router = APIRouter()
    
    _BATCH_SIZE = 128

    with open(CONSTANTS_PATH) as f:
        constants = json.load(f)

    face_embeddings_collection = constants["qdrant_collections"]["face_embeddings"]
    track_collection = constants["mongo_collections"]["tracks"]
    videos_collection = constants["mongo_collections"]["videos"]

    tracker_args = argparse.Namespace(
        track_thresh=0.5,  # Detection confidence threshold for tracking
        match_thresh=0.9,  # IOU threshold for matching detections to existing tracks
        track_buffer=240,  # Number of frames to keep "lost" tracks before deleting them
        aspect_ratio_thresh=3.0,  # Aspect ratio threshold for filtering detections
        min_box_area=1.0,
        mot20=False,
    )

    detector, recognizer = ModelManager.load_models()

    @router.post("/process-video", response_model=ProcessVideoResponse)
    async def process_video(request: ProcessVideoRequest):
        """
        Process a video to detect and track faces, storing embeddings for future matching.
        
        Args:
            request: ProcessVideoRequest containing s3Key, bucket, fileName, and videoId
            
        Returns:
            ProcessVideoResponse with processing result
        """
        start_time = time.time()

        try:
            s3Key = request.s3Key
            bucket = request.bucket
            fileName = request.fileName
            videoId = request.videoId

            if not bucket or not s3Key:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid request: bucket and s3Key are required"
                )

            presigned_url = s3_helper.get_presigned_url(
                bucket, s3Key, expires_in=3600 # 1 hour expiration for processing
            )

            cap = cv2.VideoCapture(presigned_url)

            if not cap.isOpened():
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to open video stream"
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            logger.info(f"Video opened successfully: {fileName}, FPS: {fps}")

            if fps <= 5 or fps > 120 or np.isnan(fps):
                fps = 30

            mongo_helper.update(
                    collection_name=videos_collection,
                    query={"_id": ObjectId(videoId)},
                    update={
                        "$set": {
                            "fps": fps,
                            "frameWidth": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            "frameHeight": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        }
                    }
                )

            frame_count = 0

            points_to_upsert = []

            tracker = BYTETracker(args=tracker_args, frame_rate=fps)

            track_times = {}
            track_vectors = {}
            track_boxes = {}
            track_to_score = {}

            while True:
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

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if frame is None:
                    break

                if frame.size == 0:
                    continue

                frame_count += 1

                timestamp_sec = (frame_count - 1) / fps

                faces, kps = detector.detect(frame, input_size=(640, 640))

                img_info = (frame.shape[0], frame.shape[1])
                img_size = (640, 640)
                online_targets = []

                if faces is None or len(faces) == 0:
                    detections = np.empty((0, 5))
                else:
                    detections = []

                    for face in faces:
                        x1, y1, x2, y2, score = face[:5]
                        h, w = frame.shape[:2]
                        # check and change this if required
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(w, x2)
                        y2 = min(h, y2)
                        detections.append([x1, y1, x2, y2, score])

                    detections = np.array(detections)

                    online_targets = tracker.update(
                        output_results=detections, img_info=img_info, img_size=img_size
                    )

                for target in online_targets:
                    x1, y1, x2, y2 = map(int, target.tlbr)
                    track_id = target.track_id
                    track_score = target.score

                    track_to_score[track_id] = max(track_to_score.get(track_id, 0), track_score)

                    # if track_id not in track_boxes:
                    #     track_boxes[track_id] = []
                    # track_boxes[track_id].append(
                    #     [frame_count, x1, y1, x2, y2]
                    # )

                    if track_id not in track_times:
                        track_times[track_id] = {
                            "start": timestamp_sec,
                            "end": timestamp_sec,
                        }
                    else:
                        track_times[track_id]["end"] = timestamp_sec

                    best_idx = None
                    best_iou = -1

                    # Find the face in detections that corresponds to this track
                    for i, det in enumerate(detections):
                        cx = (det[0] + det[2]) / 2
                        cy = (det[1] + det[3]) / 2
                        tx = (x1 + x2) / 2
                        ty = (y1 + y2) / 2
                        dist = abs(cx - tx) + abs(cy - ty)
                        if best_idx is None or dist < best_iou:
                            best_iou = dist
                            best_idx = i

                    if best_idx is None or best_idx>= len(kps):
                        continue

                    dx1, dy1, dx2, dy2 = map(int, detections[best_idx][:4])

                    if track_id not in track_boxes:
                        track_boxes[track_id] = []
                    track_boxes[track_id].append([frame_count, dx1, dy1, dx2, dy2])

                    aimg = face_align.norm_crop(frame, landmark=kps[best_idx])
                    vector = recognizer.get_feat(aimg)[0]

                    if track_id not in track_vectors:
                        track_vectors[track_id] = []

                    track_vectors[track_id].append(vector)

            for track_id, vectors in track_vectors.items():
                duration = track_times[track_id]["end"] - track_times[track_id]["start"]
                
                if duration < 0.5:
                    logger.info(f"Skipping short track {track_id}: {duration}s")
                    continue
                
                if not vectors:
                    continue
                vectors = np.array(vectors)  
                centroid = np.mean(vectors, axis=0)

                distances = np.linalg.norm(vectors - centroid, axis=1)
                threshold = np.mean(distances) + np.std(distances)
                clean_vectors = vectors[distances < threshold]

                if len(clean_vectors) == 0:
                    clean_vectors = vectors

                mean_vector = np.mean(clean_vectors, axis=0)
                norm = np.linalg.norm(mean_vector)
                if norm == 0:
                    logger.warning(f"Zero vector for track {track_id}, skipping")
                    continue

                mean_vector = mean_vector / norm

                point = {
                    "vector": mean_vector.tolist(),
                    "payload": {"videoId": videoId, "trackId": track_id, "trackScore": float(track_to_score.get(track_id, 0))},
                }

                points_to_upsert.append(point)
                mongo_helper.update(
                    collection_name=track_collection,
                    query={"_id": videoId + "_" + str(track_id)},
                    update={
                        "$set": {
                            "videoId": videoId,
                            "startTime": track_times[track_id]["start"],
                            "endTime": track_times[track_id]["end"],
                            "trackId": track_id,
                            "coordinates": track_boxes[track_id]
                        }
                    },
                    upsert=True,
                )

                if len(points_to_upsert) >= _BATCH_SIZE:
                    qdrant_helper.upsert(
                        face_embeddings_collection, points_to_upsert
                    )
                    points_to_upsert.clear()

            qdrant_helper.upsert(face_embeddings_collection, points_to_upsert)

            total_time = time.time() - start_time
            logger.info(
                f"Video processed: frames={frame_count}, execution_time_sec={round(total_time, 3)}"
            )

            return ProcessVideoResponse(
                result="Video processed successfully"
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Video processing failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Video processing failed: {str(e)}"
            )
        finally:
            cap.release()


    return router
