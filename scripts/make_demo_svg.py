# -*- coding: utf-8 -*-
"""生成报告中的单叶测量示意矢量图 assets/measure_demo.svg。

读取 LaaGee 测试集 test_salma_00199 的真实叶片多边形，挑选面积最大的实例，
将其旋转到最小外接矩形的主轴方向，用 SVG 重绘掩码轮廓、外接矩形与尺寸标注。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "leafseg"
OUT = Path(__file__).resolve().parents[1] / "assets"
STEM = "test_salma_00199"


def parse_label(path):
    polys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = [float(x) for x in line.split()]
        polys.append(np.array(parts[1:]).reshape(-1, 2))
    return polys


def main():
    ap = argparse.ArgumentParser(description="生成单叶测量示意 SVG")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="LaaGee YOLO 数据根目录")
    args = ap.parse_args()
    root = Path(args.root)
    img = cv2.imread(str(root / "yolo_leaf_test" / "images" / "test" / (STEM + ".jpg")))
    H, W = img.shape[:2]
    polys = parse_label(root / "yolo_leaf_test" / "labels" / "test" / (STEM + ".txt"))

    best = None
    for poly in polys:
        pts = (poly * [W, H]).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        area = abs(float(cv2.contourArea(pts)))
        if best is None or area > best[0]:
            best = (area, pts, rect, box)

    area, pts, rect, box = best
    # 用外接矩形两条边的方向作为局部坐标轴：长边为 u，短边为 v
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    if np.linalg.norm(e1) >= np.linalg.norm(e2):
        long_e, short_e = e1, e2
    else:
        long_e, short_e = e2, e1
    u = long_e / np.linalg.norm(long_e)
    v = short_e / np.linalg.norm(short_e)
    origin = box[np.argmin(box[:, 0] + 0.0 * box[:, 1])]  # 任意参考点，下面会平移
    pu = (pts - pts.mean(axis=0)) @ u
    pv = (pts - pts.mean(axis=0)) @ v
    L = float(pu.max() - pu.min())
    Wd = float(pv.max() - pv.min())
    pu = pu - pu.min()
    pv = pv - pv.min()
    poly_svg = [(float(x), float(y)) for x, y in zip(pu, pv)]

    # 画布布局
    X0, X1 = 84, 968
    Y0 = 128
    plot_h = (X1 - X0) * (Wd / L)
    Y1 = Y0 + plot_h
    sx = (X1 - X0) / L
    sy = plot_h / Wd

    def tx(x):
        return X0 + x * sx

    def ty(y):
        return Y0 + y * sy

    d = "M " + " L ".join(f"{tx(x):.1f} {ty(y):.1f}" for x, y in poly_svg) + " Z"
    k = area / (L * Wd)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 348" role="img" aria-label="叶片掩码与最小外接矩形测量示意">
  <defs>
    <marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L6,3 L0,6 Z" fill="#3b5548"/>
    </marker>
    <linearGradient id="leafFill" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#3aa077" stop-opacity=".55"/>
      <stop offset="100%" stop-color="#1f6f54" stop-opacity=".38"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="1120" height="348" rx="16" fill="#f7faf7"/>
  <text x="34" y="40" font-family="Arial, 'Microsoft YaHei', sans-serif" font-size="22" font-weight="700" fill="#17251f">Instance mask → min-area rectangle</text>
  <text x="34" y="72" font-family="Arial, 'Microsoft YaHei', sans-serif" font-size="17" fill="#4f6358">L = {L:.0f} px　W = {Wd:.0f} px　A = {area:,.0f} px²　k = A / (L·W) = {k:.3f}</text>
  <rect x="{X0}" y="{Y0:.1f}" width="{X1 - X0}" height="{plot_h:.1f}" fill="#ffffff" stroke="#17251f" stroke-width="2.2" stroke-dasharray="9 6"/>
  <path d="{d}" fill="url(#leafFill)" stroke="#1f6f54" stroke-width="2.8" stroke-linejoin="round"/>
  <!-- L 尺寸标注 -->
  <line x1="{X0}" y1="{Y1 + 42:.1f}" x2="{X1}" y2="{Y1 + 42:.1f}" stroke="#3b5548" stroke-width="1.6" marker-start="url(#arr)" marker-end="url(#arr)"/>
  <line x1="{X0}" y1="{Y1 + 32:.1f}" x2="{X0}" y2="{Y1 + 52:.1f}" stroke="#3b5548" stroke-width="1.6"/>
  <line x1="{X1}" y1="{Y1 + 32:.1f}" x2="{X1}" y2="{Y1 + 52:.1f}" stroke="#3b5548" stroke-width="1.6"/>
  <rect x="{(X0 + X1) / 2 - 76:.1f}" y="{Y1 + 26:.1f}" width="152" height="30" rx="8" fill="#f7faf7"/>
  <text x="{(X0 + X1) / 2:.1f}" y="{Y1 + 47:.1f}" text-anchor="middle" font-family="Arial, 'Microsoft YaHei', sans-serif" font-size="18" fill="#1f6f54" font-weight="700">L = {L:.0f} px</text>
  <!-- W 尺寸标注 -->
  <line x1="{X1 + 30}" y1="{Y0:.1f}" x2="{X1 + 30}" y2="{Y1:.1f}" stroke="#3b5548" stroke-width="1.6" marker-start="url(#arr)" marker-end="url(#arr)"/>
  <line x1="{X1 + 20}" y1="{Y0:.1f}" x2="{X1 + 40}" y2="{Y0:.1f}" stroke="#3b5548" stroke-width="1.6"/>
  <line x1="{X1 + 20}" y1="{Y1:.1f}" x2="{X1 + 40}" y2="{Y1:.1f}" stroke="#3b5548" stroke-width="1.6"/>
  <text x="{X1 + 46}" y="{(Y0 + Y1) / 2 + 6:.1f}" font-family="Arial, 'Microsoft YaHei', sans-serif" font-size="18" fill="#1f6f54" font-weight="700">W = {Wd:.0f} px</text>
  <text x="34" y="322" font-family="Arial, 'Microsoft YaHei', sans-serif" font-size="14" fill="#6a7c72">绿色：真实多边形掩码（按最小外接矩形主轴旋转）　黑色虚线：最小外接矩形</text>
</svg>
'''
    OUT.mkdir(exist_ok=True)
    out = OUT / "measure_demo.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size/1024:.1f} KB)  L={L:.1f} W={Wd:.1f} A={area:.1f} k={k:.3f}")


if __name__ == "__main__":
    main()
