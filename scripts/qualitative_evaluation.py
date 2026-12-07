"""Generate reviewer-facing qualitative segmentation panels from the held-out split."""

from pathlib import Path
import csv

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from common import cli, setup


def intersection_over_union(reference_mask, predicted_mask):
    reference = reference_mask > 0
    predicted = predicted_mask > 0
    union = np.logical_or(reference, predicted).sum()
    return float(np.logical_and(reference, predicted).sum() / union) if union else 1.0


def mask_from_result(result, image_shape):
    if result.masks is None:
        return np.zeros(image_shape[:2], dtype=np.uint8), 0
    instance_masks = result.masks.data.cpu().numpy()
    combined_mask = np.any(instance_masks, axis=0).astype(np.uint8) * 255
    combined_mask = cv2.resize(
        combined_mask,
        (image_shape[1], image_shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return combined_mask, len(instance_masks)


def render_panel(record, output_path):
    original_rgb = cv2.cvtColor(record["image"], cv2.COLOR_BGR2RGB)
    reference_mask = record["reference_mask"] > 0
    predicted_mask = record["predicted_mask"] > 0
    overlap = reference_mask & predicted_mask
    false_negative = reference_mask & ~predicted_mask
    false_positive = predicted_mask & ~reference_mask
    difference = np.zeros((*reference_mask.shape, 3), dtype=np.uint8)
    difference[overlap] = [60, 170, 60]
    difference[false_negative] = [220, 70, 70]
    difference[false_positive] = [230, 160, 30]

    figure, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=160)
    axes[0].imshow(original_rgb)
    axes[0].set_title("Input")
    axes[1].imshow(reference_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("SAM3 reference")
    axes[2].imshow(predicted_mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("YOLO26n prediction")
    axes[3].imshow(original_rgb)
    axes[3].imshow(difference, alpha=0.45)
    axes[3].set_title("Overlay: green overlap, red miss, orange extra")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"{record['filename']} | IoU {record['iou']:.3f} | "
        f"reference instances {record['reference_instances']} | "
        f"predicted instances {record['predicted_instances']}",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    parser = cli("Generate qualitative segmentation evaluation panels")
    parser.add_argument(
        "--model", type=Path, default=Path("models/yolo26n_egg_sam3_best.pt")
    )
    parser.add_argument("--images", type=Path, default=Path("artifacts/split/eval"))
    parser.add_argument("--references", type=Path, default=Path("artifacts/sam3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/qualitative"))
    args = parser.parse_args()
    setup(args, "qualitative-evaluation")

    model = YOLO(str(args.model))
    records = []
    reference_image_index = {path.name: path for path in args.references.rglob("*.png")}
    reference_label_index = {path.name: path for path in args.references.rglob("*.txt")}
    image_paths = sorted(args.images.glob("*"))
    for image_path in tqdm(image_paths, desc="qualitative", unit="image"):
        image = cv2.imread(str(image_path))
        reference_name = image_path.with_suffix(".png").name
        reference_path = reference_image_index.get(reference_name)
        label_path = reference_label_index.get(image_path.with_suffix(".txt").name)
        if reference_path is None or label_path is None:
            continue
        reference_mask = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
        if image is None or reference_mask is None:
            continue
        result = model.predict(image, imgsz=640, device=args.device, verbose=False)[0]
        predicted_mask, predicted_instances = mask_from_result(result, image.shape)
        reference_instances = len(label_path.read_text().splitlines())
        records.append(
            {
                "filename": image_path.name,
                "image": image,
                "reference_mask": reference_mask,
                "predicted_mask": predicted_mask,
                "reference_instances": reference_instances,
                "predicted_instances": predicted_instances,
                "iou": intersection_over_union(reference_mask, predicted_mask),
            }
        )

    records.sort(key=lambda item: item["iou"])
    multi_instance_records = [
        record for record in records if record["reference_instances"] > 1
    ]
    selected = {
        "failure_low_iou": records[:2],
        "success_high_iou": records[-2:],
        "multi_instance": multi_instance_records[:2]
        if multi_instance_records
        else records[:2],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for category, category_records in selected.items():
        for index, record in enumerate(category_records, start=1):
            output_path = args.output / f"{category}_{index:02d}.png"
            render_panel(record, output_path)
            summary_rows.append(
                {
                    "category": category,
                    "filename": record["filename"],
                    "iou": f"{record['iou']:.4f}",
                    "reference_instances": record["reference_instances"],
                    "predicted_instances": record["predicted_instances"],
                    "panel": output_path.name,
                }
            )
    with (args.output / "summary.csv").open("w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"evaluated={len(records)} panels={len(summary_rows)} output={args.output}")


if __name__ == "__main__":
    main()
