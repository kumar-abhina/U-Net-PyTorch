"""Draw the U-Net architecture and the steps of the project."""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, ORANGE, GREEN, GRAY, RED = "#4c78a8", "#f58518", "#54a24b", "#8a8f98", "#d1495b"
WIDTHS = (64, 128, 256, 512, 1024)
SIZES = (256, 128, 64, 32, 16)


def arrow(axis, start, end, color, dashed=False):
    style = dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=16)
    style["linestyle"] = "--" if dashed else "-"
    axis.annotate("", end, start, arrowprops=style)


def draw_architecture(path):
    fig, axis = plt.subplots(figsize=(14, 8))
    middle, heights, tops = 13, (3.6, 2.9, 2.2, 1.6, 1.1), []
    y = 0
    for height in heights:
        tops.append(y)
        y -= height + 1.15

    def block(x, level, channels, color):
        """Draw the two convolutions of one level as two slabs; return the left and right end."""
        width, height = 0.22 + 0.09 * level, heights[level]
        for k in range(2):
            corner = x + k * (width + 0.1), tops[level] - height
            axis.add_patch(Rectangle(corner, width, height, facecolor=color, edgecolor="white"))
        end = x + 2 * width + 0.1
        middle_x = (x + end) / 2
        axis.text(middle_x, tops[level] + 0.1, channels, ha="center", va="bottom", fontsize=11)
        return x, end

    left = [block(2.2 + 2.1 * i, i, WIDTHS[i], BLUE) for i in range(4)]
    bottom = block(middle - 2.45, 4, WIDTHS[4], GREEN)
    right = [block(18.4 - 2.1 * i, i, WIDTHS[i], ORANGE) for i in range(4)]

    for i in range(4):
        side = tops[i] - heights[i] / 2
        arrow(axis, (left[i][1] + 0.12, side), (right[i][0] - 0.12, side), GRAY, dashed=True)
        size = f"{SIZES[i]} x {SIZES[i]}"
        axis.text(left[i][0] - 0.15, side, size, ha="right", va="center", fontsize=10)
        below = left[i + 1] if i < 3 else bottom
        start = sum(left[i]) / 2, tops[i] - heights[i] - 0.08
        end = sum(below) / 2 - (0.25 if i < 3 else 0.6), tops[i + 1] + 0.55
        arrow(axis, start, end, RED)
        below = right[i + 1] if i < 3 else bottom
        start = sum(below) / 2 + (0.25 if i < 3 else 0.6), tops[i + 1] + 0.55
        arrow(axis, start, (sum(right[i]) / 2, tops[i] - heights[i] - 0.08), GREEN)
    text = f"{SIZES[4]} x {SIZES[4]}"
    axis.text(bottom[0] - 0.15, tops[4] - 0.55, text, ha="right", va="center", fontsize=10)

    for x, name in ((-0.6, "Photo\n3 channels"), (20.6, "Mask\n1 channel")):
        axis.add_patch(Rectangle((x, -3.6), 0.16, 3.6, facecolor="black"))
        axis.text(x + 0.08, 0.1, name, ha="center", va="bottom", fontsize=11)
    arrow(axis, (-0.35, -0.7), (left[0][0] - 0.12, -0.7), GRAY)
    arrow(axis, (right[0][1] + 0.12, -1.8), (20.5, -1.8), BLUE)
    axis.text(19.8, -2.0, "1 x 1", ha="center", va="top", fontsize=10)

    legend = [
        ("Encoder: two 3 x 3 convolutions, batch norm, ReLU", BLUE, "s"),
        ("Bottom: the same, with the most channels", GREEN, "s"),
        ("Decoder: joins both inputs, then two 3 x 3 convolutions", ORANGE, "s"),
        ("Max pooling: half the size", RED, r"$\rightarrow$"),
        ("Transposed convolution: double the size", GREEN, r"$\rightarrow$"),
        ("Skip connection: copy the features", GRAY, r"$\rightarrow$"),
    ]
    for text, color, mark in legend:
        axis.scatter([], [], color=color, marker=mark, s=120, label=text)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.01, -0.02), frameon=False, fontsize=10)
    axis.text(9.9, 1.25, "U-Net: 31 million parameters", ha="center", fontsize=15, weight="bold")
    axis.set(xlim=(-1.6, 21.6), ylim=(-16.3, 2))
    axis.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")


def draw_pipeline(path):
    steps = [
        ("Data", "1,000 photos with masks\n10 materials\n(Flickr Material Database)"),
        ("Split", "700 training\n100 validation\n200 test"),
        ("Prepare", "Resize to 256 x 256\nRandom horizontal flips\n(training only)"),
        ("Train", "50 epochs, batches of 16\nBinary cross-entropy\nAdam, cosine schedule"),
        ("Select", "Keep the epoch with\nthe best validation IoU"),
        ("Test", "IoU, Dice and accuracy\non the 200 test photos\nafter training"),
    ]
    fig, axis = plt.subplots(figsize=(15, 2.7))
    for i, (title, text) in enumerate(steps):
        x, color = 2.6 * i, (GRAY, GRAY, GRAY, BLUE, ORANGE, GREEN)[i]
        box = FancyBboxPatch(
            (x, 0), 2.1, 1.5, boxstyle="round,pad=0.05", facecolor="white", edgecolor=color, lw=2
        )
        axis.add_patch(box)
        axis.text(x + 1.05, 1.28, title, ha="center", va="center", weight="bold", fontsize=12)
        axis.text(x + 1.05, 0.58, text, ha="center", va="center", fontsize=9)
        if i:
            arrow(axis, (x - 0.43, 0.75), (x - 0.06, 0.75), GRAY)
    axis.set(xlim=(-0.2, 15.4), ylim=(-0.2, 1.7))
    axis.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    folder = pathlib.Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    draw_architecture(folder / "architecture.png")
    draw_pipeline(folder / "pipeline.png")
