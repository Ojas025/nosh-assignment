from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from common import cli, setup, images


def iou(first_mask, second_mask):
    first_mask = first_mask > 0
    second_mask = second_mask > 0
    union_area = (first_mask | second_mask).sum()
    return float((first_mask & second_mask).sum() / union_area) if union_area else 1.0


def main():
    parser = cli("Evaluate classical masks against SAM masks")
    parser.add_argument("--pred", type=Path, default=Path("artifacts/classical"))
    parser.add_argument("--truth", type=Path, default=Path("artifacts/sam"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/eval.csv"))
    args = parser.parse_args()
    setup(args, "evaluate")
    prediction_index = {path.name: path for path in args.pred.rglob("*.png")}
    metric_rows = []
    for truth_path in tqdm(images(args.truth), desc="eval", unit="image"):
        prediction_path = prediction_index.get(truth_path.name)
        if prediction_path is None:
            continue
        truth_mask = cv2.imread(str(truth_path), 0)
        prediction_mask = cv2.imread(str(prediction_path), 0)
        metric_rows.append(
            (
                truth_path.name,
                iou(truth_mask, prediction_mask),
                float(
                    ((truth_mask > 0) & (prediction_mask == 0)).sum()
                    / max(1, (truth_mask > 0).sum())
                ),
                float(
                    ((prediction_mask > 0) & (truth_mask == 0)).sum()
                    / max(1, (prediction_mask > 0).sum())
                ),
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "image,iou,fn_rate,fp_rate\n"
        + "\n".join(",".join(map(str, row)) for row in metric_rows)
    )
    print(
        f"images={len(metric_rows)} mean_iou={np.mean([row[1] for row in metric_rows]):.4f}"
    )


if __name__ == "__main__":
    main()
