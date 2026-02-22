import os
import logging
import onnxruntime as ort
from insightface.model_zoo import get_model

logger = logging.getLogger(__name__)


class ModelManager:
    _detector = None
    _recognizer = None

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
    def load_models(cls):
        if cls._detector is None or cls._recognizer is None:

            detector_path = os.getenv("MODEL_DETECTOR_PATH")
            recognizer_path = os.getenv("MODEL_RECOGNIZER_PATH")

            if not detector_path or not recognizer_path:
                raise RuntimeError("Model paths not configured")

            ctx_id = cls._get_execution_context()

            cls._detector = get_model(detector_path)
            cls._recognizer = get_model(recognizer_path)

            cls._detector.prepare(ctx_id=ctx_id, det_size=(640, 640))
            cls._recognizer.prepare(ctx_id=ctx_id, det_size=(640, 640))

        return cls._detector, cls._recognizer
