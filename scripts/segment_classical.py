"""White-egg segmentation: HSV/Lab threshold, morphology, connected components."""

from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from common import cli, setup, images


def create_mask(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    binary_mask = (
        (hsv_image[:, :, 1] < 90)
        & (hsv_image[:, :, 2] > 100)
        & (lab_image[:, :, 0] > 125)
    ).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    component_count, component_labels, component_stats, _ = (
        cv2.connectedComponentsWithStats(binary_mask)
    )
    filtered_mask = np.zeros_like(binary_mask)
    minimum_area = max(80, image.shape[0] * image.shape[1] // 5000)
    for component_index in range(1, component_count):
        if component_stats[component_index, cv2.CC_STAT_AREA] >= minimum_area:
            filtered_mask[component_labels == component_index] = 255
    return filtered_mask


def main():
    parser = cli("Generate classical egg masks")
    parser.add_argument("--input", type=Path, default=Path("artifacts/split"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/classical"))
    args = parser.parse_args()
    setup(args, "classical")
    for image_path in tqdm(images(args.input), desc="segment", unit="image"):
        output_path = (args.output / image_path.relative_to(args.input)).with_suffix(
            ".png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), create_mask(cv2.imread(str(image_path))))


if __name__ == "__main__":
    main()
