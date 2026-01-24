from ultralytics import YOLO
import cv2
import numpy as np


class PersonSegmentationBlur:
    

    def __init__(
        self,
        model_path="yolov8s-seg.pt",
        conf_threshold=0.5
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.prev_mask = None

        self.PERSON_CLASS_ID = 0

    # PRIVATE HELPERS  #

    def _smooth_mask(self, mask):
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        return mask

    def _temporal_smooth_mask(self, current_mask, alpha=0.7):
        if self.prev_mask is None:
            self.prev_mask = current_mask
            return current_mask

        smoothed = cv2.addWeighted(
            current_mask, alpha,
            self.prev_mask, 1 - alpha,
            0
        )

        self.prev_mask = smoothed
        return smoothed

    def _process_frame(self, frame, width, height):
        results = self.model(frame, verbose=False)
        blurred = cv2.GaussianBlur(frame, (51, 51), 0)

        combined_mask = np.zeros((height, width), dtype=np.uint8)

        for r in results:
            if r.masks is None:
                continue

            for i, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if cls_id == self.PERSON_CLASS_ID and conf > self.conf_threshold:
                    mask = r.masks.data[i].cpu().numpy()
                    mask = cv2.resize(mask, (width, height))
                    combined_mask = np.maximum(combined_mask, mask)

        combined_mask = (combined_mask > 0.5).astype(np.uint8) * 255

        person_mask = self._smooth_mask(combined_mask)
        person_mask = self._temporal_smooth_mask(person_mask)

        mask_3c = np.stack([person_mask // 255] * 3, axis=-1)
        output = np.where(mask_3c == 1, frame, blurred)

        return output

    #  PUBLIC FUNCTION  #

    def process_video(self, input_path, output_path):
        

        cap = cv2.VideoCapture(input_path)

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            output_path, fourcc, fps, (width, height)
        )

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            output_frame = self._process_frame(frame, width, height)
            out.write(output_frame)

        cap.release()
        out.release()
