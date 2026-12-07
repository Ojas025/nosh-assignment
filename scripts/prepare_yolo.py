"""Materialize YOLO train/val/test tree from split images and annotation masks."""

from pathlib import Path
import shutil
import yaml
from common import cli, setup, images


def main():
    p = cli("Prepare YOLO segmentation dataset")
    p.add_argument("--images", type=Path, default=Path("artifacts/split"))
    p.add_argument("--labels", type=Path, default=Path("artifacts/sam"))
    p.add_argument("--output", type=Path, default=Path("artifacts/yolo"))
    a = p.parse_args()
    setup(a, "prepare-yolo")
    label_index = {x.name: x for x in a.labels.rglob("*.txt")}
    for split in ("dev", "eval"):
        out = "train" if split == "dev" else "val"
        for im in images(a.images / split):
            dst = a.output / out / im.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = label_index.get(im.with_suffix(".txt").name)
            if not src.exists():
                raise FileNotFoundError(
                    f"Missing annotation {src}; run annotate.py first"
                )
            shutil.copy2(im, dst)
            shutil.copy2(src, dst.with_suffix(".txt"))
    (a.output / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(a.output.resolve()),
                "train": "train",
                "val": "val",
                "names": {0: "egg"},
            }
        )
    )


if __name__ == "__main__":
    main()
