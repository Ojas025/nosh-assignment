"""Run segmentation tracker with proper frame sampling; writes annotated MP4."""

from pathlib import Path
import cv2
from tqdm import tqdm
from common import cli, setup


def main():
    parser = cli("Track individual eggs in video")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/egg_tracking.mp4")
    )
    parser.add_argument("--sample-fps", type=float, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    setup(args, "track")
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    capture = cv2.VideoCapture(args.source)
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frame_stride = max(1, round(source_fps / args.sample_fps))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps / frame_stride,
        (frame_width, frame_height),
    )
    for frame_index in tqdm(range(frame_count), desc="video", unit="frame"):
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % frame_stride:
            continue
        result = model.track(
            frame, imgsz=args.imgsz, device=args.device, persist=True, verbose=False
        )[0]
        out.write(result.plot())
    capture.release()
    out.release()
    print(args.output)


if __name__ == "__main__":
    main()
