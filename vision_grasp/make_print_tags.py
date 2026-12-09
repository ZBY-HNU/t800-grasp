#!/usr/bin/env python3
"""Build printable AprilTag sheets and a 1:10 placement drawing.

Outputs in vision_grasp/print/:
  tag16h5_id{0..3}_100mm.pdf   one tag per page, exact 100 mm code
  table_3_tag_placement.pdf    top view with dimensions and the position table
  tag_positions.csv            machine-readable centre coordinates

Print at 100% / "actual size"; do not use fit-to-page. Verify the printed code
square measures 100.0 mm and the patch (crop marks) 133.3 mm.

Run:
    /home/aris/venvs/isaacsim/bin/python vision_grasp/make_print_tags.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_apriltag_assets as assets  # noqa: E402

OUT = HERE / "print"
MODULES = 6  # 16h5: 4x4 data + one black border on each side
MM_PER_INCH = 25.4


def marker_bits(tag_id: int) -> list[list[bool]]:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    image = cv2.aruco.generateImageMarker(dictionary, tag_id, 600)
    step = image.shape[0] / MODULES
    return [[bool(image[int((row + 0.5) * step), int((col + 0.5) * step)] < 128)
             for col in range(MODULES)] for row in range(MODULES)]


def draw_bits(ax, x0, y0, code_mm, bits):
    module = code_mm / MODULES
    for row, cells in enumerate(bits):
        for col, black in enumerate(cells):
            if black:
                ax.add_patch(Rectangle(
                    (x0 + col * module, y0 + (MODULES - 1 - row) * module),
                    module, module, facecolor="black", edgecolor="none"))


def page(width_mm, height_mm):
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def crop_marks(ax, x0, y0, size, arm=5.0):
    light = dict(color="0.55", linewidth=0.25)
    for cx, sx in ((x0, -1), (x0 + size, 1)):
        for cy, sy in ((y0, -1), (y0 + size, 1)):
            ax.plot([cx, cx + sx * arm], [cy, cy], **light)
            ax.plot([cx, cx], [cy, cy + sy * arm], **light)


def tag_pdf(tag_id: int, path: Path) -> None:
    patch = assets.PATCH_SIZE_M * 1000.0
    code = assets.TAG_SIZE_M * 1000.0
    quiet = (patch - code) / 2.0
    width, height = 210.0, 297.0  # A4 portrait
    fig, ax = page(width, height)
    x0, y0 = (width - patch) / 2.0, 90.0
    draw_bits(ax, x0 + quiet, y0 + quiet, code, marker_bits(tag_id))
    crop_marks(ax, x0, y0, patch)
    ax.text(width / 2, height - 20,
            f"T800 table_3 — AprilTag 16h5 — ID {tag_id}",
            ha="center", va="center", fontsize=10)
    ax.text(width / 2, height - 29,
            "code 100.0 mm  ·  patch 133.3 mm  ·  top edge = table +Y",
            ha="center", va="center", fontsize=7, color="0.35")

    # 1:1 calibration bar: exactly 100 mm between the end ticks.
    bar_y = 50.0
    ax.plot([55, 155], [bar_y, bar_y], color="black", linewidth=0.6)
    for x in (55, 155):
        ax.plot([x, x], [bar_y - 3, bar_y + 3], color="black", linewidth=0.6)
    ax.text(105, bar_y - 7, "100 mm check", ha="center", va="center", fontsize=7)

    ax.text(width / 2, 30, "A4 210 × 297 mm — print at 100% / actual size",
            ha="center", va="center", fontsize=7)
    ax.text(width / 2, 22, "do not use fit-to-page; cut on the corner marks",
            ha="center", va="center", fontsize=7, color="0.35")
    fig.savefig(path, format="pdf")
    plt.close(fig)


def placement_pdf(path: Path) -> None:
    width, height = 210.0, 297.0  # A4 portrait
    fig, ax = page(width, height)
    scale = 0.1
    ox, oy = 110.0, 195.0  # table centre on the page
    table_w, table_h = 1500.0 * scale, 600.0 * scale
    left, right = ox - table_w / 2, ox + table_w / 2
    bottom, top = oy - table_h / 2, oy + table_h / 2
    ax.add_patch(Rectangle((left, bottom), table_w, table_h, fill=False,
                           edgecolor="0.25", linewidth=0.8))

    patch = assets.PATCH_SIZE_M * 1000.0 * scale
    for tag in assets.TAGS:
        cx, cy = tag["center_xy_m"]
        px, py = ox + cx * 1000 * scale, oy + cy * 1000 * scale
        code = assets.TAG_SIZE_M * 1000.0 * scale
        quiet = (patch - code) / 2.0
        draw_bits(ax, px - patch / 2 + quiet, py - patch / 2 + quiet, code,
                  marker_bits(tag["id"]))
        ax.add_patch(Rectangle((px - patch / 2, py - patch / 2), patch, patch,
                               fill=False, edgecolor="0.55", linewidth=0.25))
        ax.plot([px], [py], marker="+", color="tab:red", markersize=2.5,
                markeredgewidth=0.4)
        ax.text(px + patch / 2 + 1.5, py, f"id {tag['id']}", fontsize=5.5,
                va="center")

    # Robot at table x=-1000 mm (0.25 m behind the near table edge), facing +X.
    robot_x = ox - 1000 * scale
    ax.annotate("", xy=(robot_x + 12, oy), xytext=(robot_x + 2, oy),
                arrowprops=dict(arrowstyle="-|>", linewidth=0.7, color="tab:blue"))
    ax.text(robot_x + 7, oy - 4, "robot", fontsize=5.5,
            color="tab:blue", ha="center")
    ax.annotate("", xy=(left + 9, bottom), xytext=(left, bottom),
                arrowprops=dict(arrowstyle="-|>", linewidth=0.6, color="0.15"))
    ax.text(left + 9, bottom - 3, "+X", fontsize=5.5)
    ax.annotate("", xy=(left, bottom + 9), xytext=(left, bottom),
                arrowprops=dict(arrowstyle="-|>", linewidth=0.6, color="0.15"))
    ax.text(left - 7, bottom + 9, "+Y", fontsize=5.5)

    # Dimensions in millimetres (the drawing is 1:10).
    near_center = ox + assets.TAGS[0]["center_xy_m"][0] * 1000 * scale
    far_center = ox + assets.TAGS[2]["center_xy_m"][0] * 1000 * scale
    dim_y = bottom - 7
    ax.annotate("", xy=(near_center, dim_y), xytext=(far_center, dim_y),
                arrowprops=dict(arrowstyle="<->", linewidth=0.5))
    ax.text((near_center + far_center) / 2, dim_y - 3.5,
            "square side 400 mm (tag centres)", fontsize=5.5, ha="center")
    near_patch_left = near_center - patch / 2
    ax.annotate("", xy=(left, dim_y - 8), xytext=(near_patch_left, dim_y - 8),
                arrowprops=dict(arrowstyle="<->", linewidth=0.5))
    ax.text((left + near_patch_left) / 2, dim_y - 11.5, "83.3", fontsize=5.5,
            ha="center")
    ax.annotate("", xy=(right + 4, top), xytext=(right + 4, top - 3.33),
                arrowprops=dict(arrowstyle="<->", linewidth=0.5))
    ax.text(right + 6, top - 1.7, "33.3", fontsize=5.5, va="center")
    ax.annotate("", xy=(right + 8, oy + 20), xytext=(right + 8, oy - 20),
                arrowprops=dict(arrowstyle="<->", linewidth=0.5))
    ax.text(right + 10.5, oy, "400", fontsize=5.5, rotation=90,
            va="center", ha="center")

    ax.text(width / 2, height - 20, "table_3 tag placement — top view, 1:10",
            ha="center", fontsize=10)
    ax.text(width / 2, height - 29,
            "100 mm 16h5 code, 133.3 mm patch, yaw 0; every tag's top edge points +Y",
            ha="center", fontsize=6.5, color="0.3")

    rows = [" id   x(mm)   y(mm)   ctr-near   ctr-side"]
    for tag in assets.TAGS:
        x, y = (value * 1000.0 for value in tag["center_xy_m"])
        rows.append(f"{tag['id']:>2} {x:>7.1f} {y:>7.1f} {x + 750:>14.1f} "
                    f"{300 - abs(y):>15.1f}")
    ax.text(15, 130, "\n".join(rows), family="monospace", fontsize=7, va="top")
    ax.text(15, 100, "+X points away from the robot; +Y is the robot's left. "
            "All values in mm in the /World/Table2 frame (tabletop centre).",
            fontsize=6.5, color="0.3")
    ax.text(15, 80, "A4 210 × 297 mm — drawing 1:10, print at 100% / actual size.",
            fontsize=7)
    ax.text(15, 72, "The four tag sheets are 1:1; this page is the dimensioned "
            "layout reference only.", fontsize=6.5, color="0.35")
    fig.savefig(path, format="pdf")
    plt.close(fig)


def positions_csv(path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "center_x_mm", "center_y_mm", "yaw_deg",
                         "code_mm", "patch_mm", "from_near_edge_mm",
                         "from_side_edge_mm"])
        for tag in assets.TAGS:
            x, y = (value * 1000.0 for value in tag["center_xy_m"])
            writer.writerow([tag["id"], f"{x:.1f}", f"{y:.1f}", tag["yaw_deg"],
                             f"{assets.TAG_SIZE_M * 1000:.1f}",
                             f"{assets.PATCH_SIZE_M * 1000:.1f}",
                             f"{x + 750:.1f}", f"{300 - abs(y):.1f}"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for tag in assets.TAGS:
        tag_pdf(tag["id"], OUT / f"tag16h5_id{tag['id']}_100mm.pdf")
    placement_pdf(OUT / "table_3_tag_placement.pdf")
    positions_csv(OUT / "tag_positions.csv")
    print(f"wrote print files to {OUT}")


if __name__ == "__main__":
    main()
