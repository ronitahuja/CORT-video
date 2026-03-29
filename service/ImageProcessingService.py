from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, HTTPException, status
import cv2
import os
import logging
import urllib.request
from urllib.error import URLError, HTTPError
from insightface.utils import face_align
import time
import numpy as np
import json

from qdrant_client.models import Filter, FieldCondition, Range

from helpers import ModelManager
from models import ProcessImageRequest, ProcessImageResponse, VideoSegment, Coordinate

np.float = float

logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTANTS_PATH = os.path.join(PROJECT_ROOT, "constants.json")

# Constants
MAX_IMAGE_SIZE = 50 * 1024 * 1024  # 50MB
MIN_IMAGE_DIMENSION = 20  # Minimum image dimension in pixels
MIN_FACE_SIZE = 20  # Minimum face size in pixels
SIMILARITY_THRESHOLD = 0.4
MAX_SEARCH_RESULTS = 200
FRAME_BELONG_TO_TRACK_CONFIDENCE = 0.0

def create_router(mongo_helper, qdrant_helper, s3_helper):
    """
    Create image processing router with injected dependencies
    
    Args:
        mongo_helper: MongoDB helper instance
        qdrant_helper: Qdrant helper instance
        s3_helper: S3 helper instance
        
    Returns:
        APIRouter with configured endpoints
    """
    router = APIRouter()
    
    # Validate constants file exists
    if not os.path.exists(CONSTANTS_PATH):
        raise FileNotFoundError(f"Constants file not found: {CONSTANTS_PATH}")
    
    # Load and validate constants
    try:
        with open(CONSTANTS_PATH) as f:
            constants = json.load(f)
        
        # Validate required keys
        required_keys = ["mongo_collections", "qdrant_collections"]
        for key in required_keys:
            if key not in constants:
                raise ValueError(f"Missing required key in constants.json: {key}")
        
        face_embeddings_collection = constants["qdrant_collections"].get("face_embeddings")
        video_collections = constants["mongo_collections"].get("videos")
        track_collections = constants["mongo_collections"].get("tracks")
        
        if not all([face_embeddings_collection, video_collections, track_collections]):
            raise ValueError("Missing required collection names in constants.json")
            
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in constants file: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Failed to load constants: {str(e)}")

    # Load models once at router creation
    try:
        detector, recognizer = ModelManager.load_models()
        logger.info("Models loaded successfully for image processing")
    except Exception as e:
        logger.exception("Failed to load models")
        raise RuntimeError(f"Model loading failed: {str(e)}")

    @router.post("/process-image", response_model=ProcessImageResponse)
    async def process_image(request: ProcessImageRequest):
        """
        Process an image to detect faces and find matching video segments.
        
        This endpoint:
        1. Downloads image from S3
        2. Detects faces in the image
        3. Generates face embeddings
        4. Searches for similar faces in the database
        5. Returns matching video segments
        
        Args:
            request: ProcessImageRequest containing s3Key, bucket, and fileName
            
        Returns:
            ProcessImageResponse with list of matching video segments
            
        Raises:
            HTTPException: 400 for invalid input, 500 for processing errors
        """
        start_time = time.time()
        presigned_url = None
        
        try:
            logger.info(f"Processing image request: {request.fileName} from s3://{request.bucket}/{request.s3Key}")
            
            # Generate presigned URL with error handling
            try:
                presigned_url = s3_helper.get_presigned_url(request.bucket, request.s3Key, 3600)
                if not presigned_url:
                    raise ValueError("Failed to generate presigned URL")
            except Exception as e:
                logger.error(f"S3 URL generation failed: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to access image in S3: {str(e)}"
                )

            # Download image with size check
            try:
                resp = urllib.request.urlopen(presigned_url, timeout=30)
                content_length = resp.headers.get('Content-Length')
                
                if content_length and int(content_length) > MAX_IMAGE_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image too large. Maximum size: {MAX_IMAGE_SIZE} bytes"
                    )
                
                image_bytes = resp.read()
                
                if not image_bytes or len(image_bytes) == 0:
                    raise ValueError("Downloaded image is empty")
                    
            except (URLError, HTTPError) as e:
                logger.error(f"Failed to download image: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to download image: {str(e)}"
                )
            except TimeoutError:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Image download timed out"
                )

            # Decode image
            try:
                image_np = np.asarray(bytearray(image_bytes), dtype=np.uint8)
                img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
                
                if img is None or img.size == 0:
                    raise ValueError("Failed to decode image")
                
                # Validate image dimensions
                h, w = img.shape[:2]
                if h < MIN_FACE_SIZE or w < MIN_FACE_SIZE:
                    raise ValueError(f"Image too small. Minimum size: {MIN_FACE_SIZE}x{MIN_FACE_SIZE}")
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
            except Exception as e:
                logger.error(f"Image decoding failed: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid image format: {str(e)}"
                )

            # Detect faces
            try:
                faces, kps = detector.detect(img, input_size=(640, 640))
                
                if faces is None:
                    faces = []
                    kps = []
                
                logger.info(f"Detected {len(faces)} faces in image")
                
                if len(faces) == 0:
                    return ProcessImageResponse(segments=[])
                    
            except Exception as e:
                logger.exception("Face detection failed")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Face detection failed: {str(e)}"
                )

            # Process each detected face
            segments = []
            seen_tracks = set()
            faces_processed = 0

            for i, face in enumerate(faces):
                try:
                    # Validate face detection
                    if len(face) < 4:
                        logger.warning(f"Invalid face detection at index {i}, skipping")
                        continue
                    
                    x1, y1, x2, y2 = map(int, np.round(face[:4]))

                    # Clamp coordinates to image bounds
                    h, w, _ = img.shape
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w - 1))
                    y2 = max(0, min(y2, h - 1))
                    
                    # Validate face size
                    if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
                        logger.warning(f"Face {i} too small, skipping")
                        continue

                    # Extract face embedding
                    if i >= len(kps) or kps[i] is None or len(kps[i]) == 0:
                        logger.warning(f"No keypoints for face {i}, skipping")
                        continue
                    
                    aimg = face_align.norm_crop(img, landmark=kps[i])
                    if aimg is None or aimg.size == 0:
                        logger.warning(f"Failed to align face {i}, skipping")
                        continue
                    
                    vector = recognizer.get_feat(aimg)[0]
                    norm = np.linalg.norm(vector)
                    if norm == 0:
                        logger.warning(f"Zero vector for face {i}, skipping")
                        continue
                    
                    vector = vector / norm

                    score_filter = Filter(
                        must=[
                            FieldCondition(
                                key="trackScore",       
                                range=Range(gt=FRAME_BELONG_TO_TRACK_CONFIDENCE)  
                            )
                        ]
                    )
                    response = qdrant_helper.search(
                        collection_name=face_embeddings_collection,
                        query_vector=vector,
                        query_filter=score_filter,
                        top_k=MAX_SEARCH_RESULTS,
                    )

                    if not response.get("success"):
                        logger.error(f"Qdrant search failed for face {i}: {response.get('error')}")
                        continue

                    result = response.get("result")
                    if not result or not hasattr(result, 'points'):
                        logger.warning(f"No results for face {i}")
                        continue
                    
                    points = result.points
                    if not points or len(points) == 0:
                        logger.debug(f"No similar faces found for face {i}")
                        continue
                    
                    # Process each matching point
                    for point in points:
                        try:
                            if point.score < SIMILARITY_THRESHOLD:
                                continue

                            payload = point.payload or {}
                            videoId = payload.get("videoId")
                            trackId = payload.get("trackId")

                            # Validate payload
                            if not videoId or not trackId:
                                logger.warning("Missing videoId or trackId in payload")
                                continue
                            
                            # Skip duplicates
                            if (videoId, trackId) in seen_tracks:
                                continue
                            
                            seen_tracks.add((videoId, trackId))

                            # Fetch track document
                            track_result = mongo_helper.find(
                                track_collections, 
                                {"_id": f"{videoId}_{trackId}"}
                            )
                            
                            if not track_result.get("success"):
                                logger.error(f"MongoDB track query failed: {track_result.get('error')}")
                                continue
                            
                            track_doc = next(track_result.get("cursor", iter([])), None)
                            if not track_doc:
                                logger.warning(f"Track not found: {videoId}_{trackId}")
                                continue

                            # Fetch video document
                            try:
                                video_result = mongo_helper.find(
                                    video_collections, 
                                    {"_id": ObjectId(videoId)}
                                )
                            except InvalidId:
                                logger.error(f"Invalid ObjectId: {videoId}")
                                continue
                            
                            if not video_result.get("success"):
                                logger.error(f"MongoDB video query failed: {video_result.get('error')}")
                                continue
                            
                            video_data_doc = next(video_result.get("cursor", iter([])), None)
                            if not video_data_doc:
                                logger.warning(f"Video not found: {videoId}")
                                continue

                            # Validate required fields
                            if not video_data_doc.get("bucket") or not video_data_doc.get("s3Key"):
                                logger.error(f"Missing bucket or s3Key in video document: {videoId}")
                                continue

                            # Generate presigned URL for video
                            try:
                                s3_url = s3_helper.get_presigned_url(
                                    video_data_doc["bucket"], 
                                    video_data_doc["s3Key"]
                                )
                            except Exception as e:
                                logger.error(f"Failed to generate video URL: {str(e)}")
                                continue

                            # Process coordinates
                            boxes = track_doc.get("coordinates", [])
                            boxes_data = []
                            
                            for box in boxes:
                                try:
                                    if len(box) >= 5:
                                        boxes_data.append(
                                            Coordinate(
                                                frame=int(box[0]),
                                                x1=int(box[1]),
                                                y1=int(box[2]),
                                                x2=int(box[3]),
                                                y2=int(box[4])
                                            )
                                        )
                                except (ValueError, IndexError) as e:
                                    logger.warning(f"Invalid box coordinates: {e}")
                                    continue

                            # Append to raw segments list first
                            segments.append({
                                "s3Url": s3_url,
                                "startTime": float(track_doc.get("startTime", 0)),
                                "endTime": float(track_doc.get("endTime", 0)),
                                "boxes": boxes_data,
                                "fps": float(video_data_doc.get("fps", 0)),
                                "frameWidth": int(video_data_doc.get("frameWidth", 0)),   
                                "frameHeight": int(video_data_doc.get("frameHeight", 0)),
                            })
                                                        
                        except Exception as e:
                            logger.exception(f"Error processing point: {str(e)}")
                            continue
                    
                    faces_processed += 1
                    
                except Exception as e:
                    logger.exception(f"Error processing face {i}: {str(e)}")
                    continue
            # 1. Group all segments by their distinct Video URL
            grouped_segments = {}
            for seg in segments:
                vid_id = str(seg["s3Url"].split('?')[0])
                if vid_id not in grouped_segments:
                    grouped_segments[vid_id] = []
                grouped_segments[vid_id].append(seg)
                
            final_output = []
            
            # 2. Process each video's segments cleanly
            for vid_id, vid_segments in grouped_segments.items():
                # Sort segments chronologically so we only ever need to compare with the last block
                vid_segments.sort(key=lambda x: x["startTime"])
                
                # Setup the initial first block
                first_seg = vid_segments[0]
                start_times = [first_seg["startTime"]]
                end_times = [first_seg["endTime"]]
                boxes_lists = [first_seg["boxes"]]
                
                # Merge the rest sequentially
                for seg in vid_segments[1:]:
                    # Check gap against the most recent block
                    gap = seg["startTime"] - end_times[-1]
                    
                    if gap < 10:
                        # Extend the last block
                        end_times[-1] = max(end_times[-1], seg["endTime"])
                        boxes_lists[-1].extend(seg["boxes"])
                    else:
                        # Append a fresh new block
                        start_times.append(seg["startTime"])
                        end_times.append(seg["endTime"])
                        boxes_lists.append(seg["boxes"])
                        
                # 3. Create the finalized strict VideoSegment schema
                final_seg = VideoSegment(
                    s3Url=first_seg["s3Url"],
                    startTime=start_times,
                    endTime=end_times,
                    boxes=boxes_lists,
                    fps=first_seg["fps"],
                    frameWidth=first_seg["frameWidth"],
                    frameHeight=first_seg["frameHeight"]
                )
                
                # Sort the individual coordinates inside each block by frame
                for box_list in final_seg.boxes:
                    box_list.sort(key=lambda x: x.frame)
                    
                final_output.append(final_seg)

            total_time = time.time() - start_time
            logger.info(
                f"Image processing completed: "
                f"faces_detected={len(faces)}, "
                f"faces_processed={faces_processed}, "
                f"segments_found={len(segments)}, "
                f"time={round(total_time, 3)}s"
            )
            
            return ProcessImageResponse(segments=final_output)

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Unexpected error in image processing")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Image processing failed: {str(e)}"
            )

    return router
