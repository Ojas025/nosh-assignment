from pathlib import Path
from common import cli, setup


def main():
    parser = cli("Export trained YOLO model to FP16 TensorRT/engine or ONNX")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--format", choices=["engine", "onnx"], default="engine")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("artifacts/export"))
    args = parser.parse_args()
    setup(args, "export")
    from ultralytics import YOLO

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        YOLO(str(args.weights)).export(
            format=args.format, imgsz=args.imgsz, half=True, device=args.device
        )
    )


if __name__ == "__main__":
    main()
