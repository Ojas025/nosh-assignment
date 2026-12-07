"""Generate pseudo-ground-truth masks/YOLO-seg labels with a promptable Ultralytics SAM checkpoint.
Use --model sam3.pt when locally available; default sam2.1_b.pt is fallback for smoke runs."""

from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from common import cli, setup, images
from ultralytics import SAM


def main():
    p = cli("Annotate eggs with SAM-family model")
    p.add_argument("--input", type=Path, default=Path("dataset"))
    p.add_argument("--output", type=Path, default=Path("artifacts/sam"))
    p.add_argument("--model", default="sam3.pt")
    p.add_argument("--text", default="egg")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument(
        "--prompt-boxes",
        action="store_true",
        help="prompt SAM with classical bright-object boxes",
    )

    a = p.parse_args()
    setup(a, "annotate")

    semantic = (
        None if a.prompt_boxes or Path(a.model).name != "sam3.pt"
        else __import__(
            "ultralytics.models.sam", fromlist=["SAM3SemanticPredictor"]
        ).SAM3SemanticPredictor(
            overrides={
                "model": a.model,
                "device": a.device,
                "conf": 0.25,
                "task": "segment",
                "mode": "predict",
                "verbose": False,
            }
        )
    )

    model = None if semantic else SAM(a.model)
    ims = images(a.input)

    for im in tqdm(ims, desc="SAM", unit="image"):

        image = cv2.imread(str(im))
        h, w = image.shape[:2]

        boxes = None

        if a.prompt_boxes:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

            candidate = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 100)).astype(
                np.uint8
            ) * 255

            component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
                candidate
            )

            boxes = []
            for component_index in range(1, component_count):
                x, y, box_width, box_height, area = component_stats[component_index]

                if area >= max(80, h * w // 5000):
                    boxes.append([x, y, x + box_width, y + box_height])

        if semantic:
            semantic.set_image(str(im))
            r = semantic(text=[a.text])[0]

        else:
            kwargs = {"imgsz": a.imgsz, "device": a.device, "verbose": False}

            if boxes:
                kwargs["bboxes"] = boxes

            r = model(str(im), **kwargs)[0]

        masks = [] if r.masks is None else r.masks.data.cpu().numpy()

        base = a.output / im.relative_to(a.input)
        base.parent.mkdir(parents=True, exist_ok=True)

        union = (
            (np.any(masks, axis=0).astype(np.uint8) * 255)
            if len(masks)
            else np.zeros((h, w), np.uint8)
        )

        union = cv2.resize(union, (w, h), interpolation=cv2.INTER_NEAREST)

        cv2.imwrite(str(base.with_suffix(".png")), union)

        lines = []
        for one in masks:
            one = cv2.resize(
                (one.astype(np.uint8) * 255), (w, h), interpolation=cv2.INTER_NEAREST
            )

            contours, _ = cv2.findContours(
                one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for c in contours:
                if cv2.contourArea(c) < 50:
                    continue

                pts = c.reshape(-1, 2)
                lines.append(
                    "0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
                )

        base.with_suffix(".txt").write_text("\n".join(lines) + ("\n" if lines else ""))


if __name__ == "__main__":
    main()
