"""Step 1 of the leaf-allometry SKILL: extract per-leaf geometric features
from YOLO-seg polygon labels of the LaaGee Universal Leaf Segmentation dataset.

Input : <LEAFSEG_ROOT>/yolo_leaf_{split}/{images,labels}/{split}/
Output: data/leaf_features.csv
"""
import os
import glob
import math
import argparse

import numpy as np
import pandas as pd
import cv2
from PIL import Image

cv2.setNumThreads(1)


def find_image(lbl_path: str, img_dir: str):
    stem = os.path.splitext(os.path.basename(lbl_path))[0]
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def parse_polygon(line: str):
    parts = [float(x) for x in line.strip().split()]
    if len(parts) < 7:  # class + at least 3 points
        return None
    cls = int(parts[0])
    xy = np.asarray(parts[1:], dtype=np.float64)
    if len(xy) % 2 != 0:
        xy = xy[:-1]
    return cls, xy.reshape(-1, 2)


def features_from_polygon(poly_norm, img_w, img_h, min_area=50.0):
    pts = np.column_stack([poly_norm[:, 0] * img_w, poly_norm[:, 1] * img_h]).astype(np.float32)
    x1 = int(max(0, math.floor(pts[:, 0].min()) - 1))
    y1 = int(max(0, math.floor(pts[:, 1].min()) - 1))
    x2 = int(min(img_w, math.ceil(pts[:, 0].max()) + 2))
    y2 = int(min(img_h, math.ceil(pts[:, 1].max()) + 2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 3 or bh < 3:
        return None
    local = pts.copy()
    local[:, 0] -= x1
    local[:, 1] -= y1
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(local).astype(np.int32)], 1)
    area = float(mask.sum())
    if area < min_area:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area:
        return None
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length = float(max(rw, rh))
    width = float(min(rw, rh))
    if length <= 1 or width < 0.5:
        return None
    perim = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else np.nan
    extent = area / (length * width) if length * width > 0 else np.nan
    circularity = 4 * math.pi * area / (perim * perim) if perim > 0 else np.nan
    return dict(
        area_px=area,
        length_px=length,
        width_px=width,
        aspect_ratio=length / width,
        extent=extent,
        circularity=circularity,
        solidity=solidity,
        perimeter_px=perim,
        bbox_w=float(bw),
        bbox_h=float(bh),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\Users\32440\Doubao\chats\2026-11-30\new-chat\leafseg")
    ap.add_argument("--out", default="data/leaf_features.csv")
    ap.add_argument("--min-area", type=float, default=50.0)
    args = ap.parse_args()

    rows, excluded = [], 0
    total = 0
    for split in ("train", "val", "test"):
        img_dir = os.path.join(args.root, f"yolo_leaf_{split}", "images", split)
        lbl_dir = os.path.join(args.root, f"yolo_leaf_{split}", "labels", split)
        for lbl_path in sorted(glob.glob(os.path.join(lbl_dir, "*.txt"))):
            img_path = find_image(lbl_path, img_dir)
            if img_path is None:
                continue
            with Image.open(img_path) as im:
                img_w, img_h = im.size
            stem = os.path.splitext(os.path.basename(lbl_path))[0]
            with open(lbl_path, encoding="utf-8") as f:
                lines = [l for l in f if l.strip()]
            for i, line in enumerate(lines):
                total += 1
                parsed = parse_polygon(line)
                if parsed is None:
                    excluded += 1
                    continue
                cls, poly = parsed
                if cls != 0:
                    excluded += 1
                    continue
                poly = np.clip(poly, 0.0, 1.0)
                feat = features_from_polygon(poly, img_w, img_h, args.min_area)
                if feat is None:
                    excluded += 1
                    continue
                feat.update(
                    split=split,
                    image=os.path.basename(img_path),
                    instance_id=i,
                    img_w=img_w,
                    img_h=img_h,
                )
                rows.append(feat)

    df = pd.DataFrame(rows)
    df["lw_product"] = df["length_px"] * df["width_px"]
    df["k_inst"] = df["area_px"] / df["lw_product"]
    cols = ["split", "image", "instance_id", "img_w", "img_h", "area_px", "length_px",
            "width_px", "aspect_ratio", "extent", "circularity", "solidity", "perimeter_px",
            "lw_product", "k_inst"]
    df = df[cols]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"instances parsed={total} kept={len(df)} excluded={excluded}")
    print(df.groupby("split").size().to_string())
    print("\nk_inst quantiles:")
    print(df["k_inst"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(3).to_string())
    print("\naspect_ratio quantiles:")
    print(df["aspect_ratio"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_string())
    print("\noverall k = sum(A)/sum(LW) =", round(df["area_px"].sum() / df["lw_product"].sum(), 4))


if __name__ == "__main__":
    main()
