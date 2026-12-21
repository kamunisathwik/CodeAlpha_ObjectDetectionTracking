"""Real-time object detection and tracking using YOLO and OpenCV."""
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

def parse_source(value: str):
    """Convert numeric webcam source strings to integers; keep video paths as strings."""
    return int(value) if value.isdigit() else value

def build_parser():
    parser = argparse.ArgumentParser(
        description="Detect and track objects in a webcam stream or video file."
    )
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to a video file.")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model weights; downloaded on first run if absent.")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold (0-1).")
    parser.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--save", action="store_true", help="Save annotated output as output/tracked_video.mp4.")
    return parser

def main():
    args = build_parser().parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be between 0 and 1.")

    source = parse_source(args.source)
    model = YOLO(args.model)  # Downloads the selected pretrained weights on first run.
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    output_path = Path("output/tracked_video.mp4")
    if args.save:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Press Q or ESC in the video window to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                conf=args.confidence,
                tracker=args.tracker,
                verbose=False,
            )
            annotated = results[0].plot()

            if args.save:
                if writer is None:
                    height, width = annotated.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not fps or fps <= 0:
                        fps = 25.0
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                writer.write(annotated)

            cv2.imshow("CodeAlpha - Object Detection and Tracking", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if args.save:
        print(f"Annotated video saved to: {output_path.resolve()}")

if __name__ == "__main__":
    main()
