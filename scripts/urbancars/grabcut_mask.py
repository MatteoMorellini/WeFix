"""GrabCut car mask from the annotated box, for cars MaskFormer cannot segment.

python grabcut_mask.py train 01052.jpg   # from the Whac-A-Mole repo root
"""

import sys

import cv2
import numpy as np
import scipy.io as sio

ROOT = "data/stanford_cars"
split, fname = sys.argv[1:]
mat = (
    f"{ROOT}/devkit/cars_train_annos.mat"
    if split == "train"
    else f"{ROOT}/cars_test_annos_withlabels.mat"
)
a = next(a for a in sio.loadmat(mat, squeeze_me=True)["annotations"] if a["fname"] == fname)
img = cv2.imread(f"{ROOT}/cars_{split}/{fname}")
x1, y1, x2, y2 = (int(a[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
mask = np.zeros(img.shape[:2], np.uint8)
cv2.setRNGSeed(0)
cv2.grabCut(
    img,
    mask,
    (x1, y1, x2 - x1, y2 - y1),
    np.zeros((1, 65)),
    np.zeros((1, 65)),
    5,
    cv2.GC_INIT_WITH_RECT,
)
car = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
cv2.imwrite(f"{ROOT}/mask/cars_{split}/{fname[:-4]}_mask.png", car)
print(f"{split}/{fname}: foreground {car.mean() / 255:.3f} of the image, box {(x1, y1, x2, y2)}")
