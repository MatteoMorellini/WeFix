"""MaskFormer car masks for only the Stanford Cars images UrbanCars' val/test draw.

Same filter (metadata train.txt/test.txt + body_type.json), same train+test concat,
same Random(0) shuffle and index ranges as gen_urbancars.py (num_train 4000,
num_val 500, num_test 500), so the generated val/test splits match the official
script. The per-image mask logic is predict_car_mask.MaskPredictor's, unchanged.

Run from the Whac-A-Mole repo root (relative metadata paths), with data/ linked.
    python predict_masks_subset.py --splits val test
"""

import argparse
import json
import os
import random

import cv2
import scipy.io as sio
import torch
import torch.nn.functional as F
from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.engine.defaults import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config
from tqdm import tqdm

from create_datasets.urbancars.maskformer.mask_former.config import add_mask_former_config

META = "create_datasets/urbancars/metadata/stanford_cars"
ROOT = "data/stanford_cars"
RANGES = {"train": (0, 4000), "val": (4000, 4500), "test": (4500, 5000)}


def samples(urban_or_country: int) -> list[tuple[str, str, list[int]]]:
    body = json.load(open(f"{META}/body_type.json"))
    out = []
    for split in ("train", "test"):
        keep = set(open(f"{META}/{split}.txt").read().splitlines())
        mat = (
            f"{ROOT}/devkit/cars_train_annos.mat"
            if split == "train"
            else f"{ROOT}/cars_test_annos_withlabels.mat"
        )
        for a in sio.loadmat(mat, squeeze_me=True)["annotations"]:
            if a["fname"] in keep and body[a["class"] - 1] == urban_or_country:
                out.append(
                    (split, a["fname"], [a["bbox_x1"], a["bbox_y1"], a["bbox_x2"], a["bbox_y2"]])
                )
    return out


def needed(splits: list[str]) -> list[tuple[str, str, list[int]]]:
    todo = []
    for obj in (0, 1):
        rows = samples(obj)
        order = list(range(len(rows)))
        random.Random(0).shuffle(order)
        for s in splits:
            lo, hi = RANGES[s]
            todo += [rows[i] for i in order[lo:hi]]
    return todo


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    # Retry pass for cars left without a mask: panoptic thresholds 0.8 -> 0.5.
    parser.add_argument("--relaxed", action="store_true")
    # Last resort for cars still without a mask: best-IoU segment of any category.
    parser.add_argument("--any-category", action="store_true")
    args = parser.parse_args()
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_mask_former_config(cfg)
    cfg.merge_from_file(f"{META}/maskformer_panoptic_swin_large_IN21k_384_bs64_554k.yaml")
    if args.relaxed:
        cfg.merge_from_list(
            [
                "MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD",
                0.5,
                "MODEL.MASK_FORMER.TEST.OVERLAP_THRESHOLD",
                0.5,
            ]
        )
    cfg.freeze()
    predictor = DefaultPredictor(cfg)
    todo = needed(args.splits)
    print(f"{len(todo)} car images need masks", flush=True)
    missing = 0
    for split, fname, bbox in tqdm(todo, mininterval=30):
        out_dir = f"{ROOT}/mask/cars_{split}"
        os.makedirs(out_dir, exist_ok=True)
        mask_fpath = f"{out_dir}/{os.path.splitext(fname)[0]}_mask.png"
        if os.path.exists(mask_fpath):
            continue
        img = read_image(f"{ROOT}/cars_{split}/{fname}", format="BGR")
        h, w = img.shape[:2]
        shorter_side = min(h, w)
        if shorter_side > 1024:
            scale = 1024 / shorter_side
            resized_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            resized_img = img
        panoptic_seg, pred_list = predictor(resized_img)["panoptic_seg"]
        if shorter_side > 1024:
            panoptic_seg = F.interpolate(
                panoptic_seg.unsqueeze(0).unsqueeze(0).float(), (h, w), mode="nearest"
            )[0, 0].int()
        h, w = panoptic_seg.shape[:2]
        x1, y1, x2, y2 = bbox
        bbox_mask = torch.zeros((h, w), dtype=torch.long, device=panoptic_seg.device)
        bbox_mask[y1 : y2 + 1, x1 : x2 + 1] = 1
        bbox_area = torch.sum(bbox_mask).item()
        max_iou, max_iou_id = 0, None
        for pred in pred_list:
            if not args.any_category and pred["category_id"] not in [2, 7]:
                continue
            cur = panoptic_seg == pred["id"]
            area = cur.sum().item()
            if area == h * w:
                continue
            inter = (cur * bbox_mask).sum().item()
            iou = inter / (area + bbox_area - inter + 1e-6)
            if iou > max_iou:
                max_iou, max_iou_id = iou, pred["id"]
        if max_iou_id is None:
            missing += 1
            print(f"no car mask: {split}/{fname}", flush=True)
            continue
        cv2.imwrite(mask_fpath, (panoptic_seg == max_iou_id).long().cpu().numpy() * 255)
    print(f"done; {missing} images without a mask", flush=True)


if __name__ == "__main__":
    main()
