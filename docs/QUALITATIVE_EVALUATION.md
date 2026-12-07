# Qualitative Evaluation

## Evaluation scope

This review complements the held-out quantitative evaluation of the fine-tuned YOLO26n segmentation model. It uses all 22 images in the held-out evaluation split and compares the model output with the corresponding SAM3-derived reference masks.

The reference masks are pseudo-ground truth produced by the retained SAM3 annotation process. They are suitable for consistency analysis, but they are not independent human-verified ground truth.

## Case selection

Cases were selected from the complete held-out split by measured behavior, not by manual preference:

- Two lowest-IoU images represent failure cases.
- Two highest-IoU images represent successful segmentation.
- Two images with multiple reference instances represent instance-separation behavior.

Each panel contains the input image, SAM3 reference mask, YOLO26n prediction, and an overlay. In the overlay, green indicates agreement, red indicates reference foreground missed by the model, and orange indicates predicted foreground outside the reference.

## Selected cases

| Category | Image | IoU | Reference instances | Predicted instances |
| --- | --- | ---: | ---: | ---: |
| Low-IoU failure | `not_damaged_42...jpg` | 0.1772 | 2 | 4 |
| Low-IoU failure | `not_damaged_104...jpg` | 0.8143 | 1 | 2 |
| High-IoU success | `not_damaged_21...jpg` | 0.9922 | 1 | 1 |
| High-IoU success | `not_damaged_162...jpg` | 0.9926 | 1 | 1 |
| Multi-instance | `not_damaged_42...jpg` | 0.1772 | 2 | 4 |
| Multi-instance | `not_damaged_10...jpg` | 0.8577 | 3 | 1 |

### Low-IoU failure cases

![Low-IoU failure case 1](../artifacts/qualitative/failure_low_iou_01.png)

The first failure shows substantial over-segmentation: two reference instances are accompanied by four predicted instances and several regions outside the reference foreground. This is consistent with a crowded or visually ambiguous scene where nearby bright structures are separated into additional predictions.

![Low-IoU failure case 2](../artifacts/qualitative/failure_low_iou_02.png)

The second failure has one reference instance and two predictions. The main egg is detected, but an additional predicted region reduces overlap quality. This is a false-positive or over-segmentation pattern rather than a complete miss.

### High-IoU success cases

![High-IoU success case 1](../artifacts/qualitative/success_high_iou_01.png)

![High-IoU success case 2](../artifacts/qualitative/success_high_iou_02.png)

Both success cases show close contour agreement, one predicted instance for one reference instance, and IoU above 0.99. These examples represent clean foreground separation under relatively clear visual conditions.

### Multi-instance behavior

![Multi-instance case 1](../artifacts/qualitative/multi_instance_01.png)

The first multi-instance case is also the lowest-IoU case: two reference instances lead to four predictions. It demonstrates that the model can produce separate objects, but also that crowded or ambiguous structure can cause duplicate or spurious instances.

![Multi-instance case 2](../artifacts/qualitative/multi_instance_02.png)

The second multi-instance case contains three reference instances but one predicted instance. The foreground is detected as a combined region, showing a failure mode where instance separation is lost even though much of the aggregate foreground is present.

## Qualitative findings

- Clean, isolated eggs are segmented with close contour agreement.
- The model can separate instances, but crowded scenes can produce duplicate predictions.
- Multiple eggs can also merge into one predicted region, reducing instance recall.
- False-positive regions appear around visually similar bright structures and clutter.
- The qualitative patterns are consistent with the quantitative recall gap and with the reported sensitivity to touching objects, reflections, shadows, and occlusion.

## Reproducibility record

The panels were generated from the held-out images in `artifacts/split/eval/`, the fine-tuned checkpoint in `models/yolo26n_egg_sam3_best.pt`, and the SAM3-derived references indexed under `artifacts/sam3/`. The complete selection summary is retained in `artifacts/qualitative/summary.csv`; the generator is `scripts/qualitative_evaluation.py`.

## Interpretation boundary

This is a representative visual error analysis, not an independently annotated human-ground-truth study. The images establish observable behavior and failure modes; the quantitative metrics remain the primary numerical evaluation of agreement with the retained SAM3 reference process.
