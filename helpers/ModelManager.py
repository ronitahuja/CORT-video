import os
import logging
import re
import gdown
import onnxruntime as ort
from pathlib import Path
from insightface.model_zoo import get_model

logger = logging.getLogger(__name__)


class ModelManager:
    _detector = None
    _recognizer = None
    _cache_dir = Path(".models_cache")

    @staticmethod
    def _get_execution_context():
        providers = ort.get_available_providers()

        if "CUDAExecutionProvider" in providers:
            logger.info("GPU detected → Using CUDA")
            return 0
        else:
            logger.info("GPU not available → Using CPU")
            return -1

    @classmethod
    def _extract_gdrive_file_id(cls, url):
        """Extract file ID from Google Drive URL"""
        patterns = [
            r'/file/d/([a-zA-Z0-9_-]+)',
            r'id=([a-zA-Z0-9_-]+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None

    @classmethod
    def _download_from_gdrive(cls, url, output_path):
        file_id = cls._extract_gdrive_file_id(url)
        if not file_id:
            raise ValueError(f"Could not extract file ID from URL: {url}")

        logger.info(f"Downloading model from Google Drive (ID: {file_id})...")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        gdown.download(id=file_id, output=str(output_path), quiet=False, fuzzy=True)
        
        if not output_path.exists() or output_path.stat().st_size < 1_000_000:
            if output_path.exists():
                output_path.unlink()
            raise RuntimeError(f"Download failed or file too small for ID: {file_id}")
        
        logger.info(f"Model downloaded successfully to {output_path}")

    @classmethod
    def _get_local_model_path(cls, model_path_or_url):
        """
        If the path is a URL, download and cache it locally.
        If it's already a local path, return it as-is.
        """
        # Check if it's a URL
        if model_path_or_url.startswith(('http://', 'https://')):
            # Extract filename from URL or use hash
            file_id = cls._extract_gdrive_file_id(model_path_or_url)
            if not file_id:
                raise ValueError(f"Invalid Google Drive URL: {model_path_or_url}")
            
            # Create cache filename based on file ID
            cache_file = cls._cache_dir / f"{file_id}.onnx"
            
            # Download if not cached
            if not cache_file.exists():
                logger.info(f"Model not found in cache. Downloading...")
                cls._download_from_gdrive(model_path_or_url, cache_file)
            else:
                logger.info(f"Using cached model: {cache_file}")
            
            return str(cache_file)
        else:
            # It's already a local path
            if not os.path.exists(model_path_or_url):
                raise FileNotFoundError(f"Model file not found: {model_path_or_url}")
            return model_path_or_url

    @classmethod
    def load_models(cls):
        if cls._detector is None or cls._recognizer is None:

            # Read from .env
            detector_path = os.getenv("MODEL_DETECTOR_PATH")
            recognizer_path = os.getenv("MODEL_RECOGNIZER_PATH")

            if not detector_path or not recognizer_path:
                raise RuntimeError("Model paths not configured")

            # Convert URLs to local paths (download if needed)
            local_detector_path = cls._get_local_model_path(detector_path)
            local_recognizer_path = cls._get_local_model_path(recognizer_path)

            ctx_id = cls._get_execution_context()

            cls._detector = get_model(local_detector_path)
            cls._recognizer = get_model(local_recognizer_path)

            cls._detector.prepare(ctx_id=ctx_id, det_size=(640, 640))
            cls._recognizer.prepare(ctx_id=ctx_id, det_size=(640, 640))

        return cls._detector, cls._recognizer
