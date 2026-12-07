"""Fine-tune YOLO segmentation model; labels must be generated/validated before run."""

from pathlib import Path
from common import cli, setup
from ultralytics import YOLO


def main():
    parser = cli("Fine-tune YOLO26n segmentation")
    parser.add_argument("--data", type=Path, default=Path("artifacts/yolo/data.yaml"))
    parser.add_argument("--weights", default="yolo26n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()

    setup(args, "finetune")

    model = YOLO(args.weights)

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=str(args.project),
        name="yolo26n-egg",
        exist_ok=True,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
