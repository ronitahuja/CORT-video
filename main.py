from object_detection import PersonSegmentationBlur

if __name__ == "__main__":
    processor = PersonSegmentationBlur(
        model_path="yolov8s-seg.pt",
        conf_threshold=0.5
    )

    processor.process_video(
        input_path="input.mp4",
        output_path="output_seg_blur.mp4"
    )
