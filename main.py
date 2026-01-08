from ultralytics import YOLO
import cv2
import numpy as np


# ---------------- HELPER FUNCTIONS ---------------- #

def smooth_mask(mask):
    """
    Spatial smoothing for a single frame mask
    """
    kernel = np.ones((7, 7), np.uint8)

    # Fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Smooth edges
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    return mask


def temporal_smooth_mask(current_mask, previous_mask, alpha=0.9):
    """
    Temporal smoothing between frames
    """
    if previous_mask is None:
        return current_mask

    return cv2.addWeighted(
        current_mask, alpha,
        previous_mask, 1 - alpha,
        0
    )


# ---------------- SETUP ---------------- #

model = YOLO("yolov8s-seg.pt")
cap = cv2.VideoCapture("input.mp4")

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output_seg_blur.mp4", fourcc, fps, (width, height))

PERSON_CLASS_ID = 0
CONF_THRESHOLD = 0.5

# 🔴 REQUIRED INITIALIZATION
prev_mask = None


# ---------------- VIDEO LOOP ---------------- #

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    blurred = cv2.GaussianBlur(frame, (51, 51), 0)

    combined_mask = np.zeros((height, width), dtype=np.uint8)

    for r in results:
        if r.masks is None:
            continue

        for i, box in enumerate(r.boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id == PERSON_CLASS_ID and conf > CONF_THRESHOLD:
                mask = r.masks.data[i].cpu().numpy()
                mask = cv2.resize(mask, (width, height))
                combined_mask = np.maximum(combined_mask, mask)

    # Convert to binary
    combined_mask = (combined_mask > 0.5).astype(np.uint8) * 255

    # 🟢 CORE CHANGE (as requested)
    person_mask = smooth_mask(combined_mask)
    person_mask = temporal_smooth_mask(person_mask, prev_mask)
    prev_mask = person_mask.copy()

    # Create 3-channel mask
    mask_3c = np.stack([person_mask // 255] * 3, axis=-1)

    # Combine images
    output = np.where(mask_3c == 1, frame, blurred)

    out.write(output)


cap.release()
out.release()
print("✅ Segmentation-based blur video saved as output_seg_blur.mp4")
