"""Draw the chassis geometry and load transfer used by the four-wheel model."""

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D


INK = "#20272d"
BLUE = "#234f76"
GRAY = "#737d86"
PALE = "#eef2f5"


def arrow(ax, start, end, color=BLUE, connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=color,
                                lw=1.1, mutation_scale=9, connectionstyle=connection,
                                shrinkA=0, shrinkB=0, zorder=6))


def wheel(ax, x, y, steer=0):
    transform = Affine2D().rotate_deg_around(x, y, steer) + ax.transData
    tire = Rectangle((x - 0.155, y - 0.255), 0.31, 0.51, fc=INK, ec=INK, lw=0.8,
                     transform=transform, zorder=3)
    ax.add_patch(tire)
    for offset in (-0.091, 0.091):
        ax.plot([x + offset, x + offset], [y - 0.22, y + 0.22], transform=transform,
                lw=0.42, color="#a3adb5", zorder=4)
    ax.add_patch(Circle((x, y), 0.064, fc="none", ec="white", lw=0.72, zorder=5))


def plan_view(ax):
    body = [(1.22, .68), (2.27, .68), (2.36, .95), (2.28, 1.46), (2.28, 1.95),
            (2.37, 2.39), (2.18, 2.73), (1.31, 2.73), (1.12, 2.39), (1.21, 1.95),
            (1.21, 1.46), (1.13, .95)]
    ax.add_patch(Polygon(body, closed=True, fc=PALE, ec=GRAY, lw=0.75, zorder=1))
    rear, front, center = 0.91, 2.34, 1.74
    left, right = 1.025, 2.455
    axle_y = (front, rear)
    ax.plot([center, center], [.71, 2.69], lw=0.55, ls="--", color=GRAY, zorder=2)
    for y in axle_y:
        ax.plot([left, right], [y, y], lw=0.85, color=GRAY, zorder=2)
        wheel(ax, left, y, steer=16 if y == front else 0)
        wheel(ax, right, y, steer=16 if y == front else 0)

    ax.plot([left, left], [front, front + 0.42], ls=(0, (2, 1.6)), lw=0.55, c=GRAY, zorder=5)
    angle = math.radians(16)
    ax.plot([left, left - .42 * math.sin(angle)], [front, front + .42 * math.cos(angle)],
            ls=(0, (2, 1.6)), lw=.55, c=BLUE, zorder=2)
    ax.add_patch(Arc((left, front), 0.71, 0.71, theta1=90, theta2=106,
                     color=BLUE, lw=0.9, zorder=6))
    ax.text(.86, 2.73, r"$\delta$", ha="right", va="center", color=BLUE)

    origin = (center, 1.54)
    ax.add_patch(Circle(origin, 0.035, fc=INK, ec="none", zorder=7))
    ax.text(1.81, 1.43, "CG", ha="left", va="center")
    arrow(ax, origin, (center, 1.91), color=INK)
    arrow(ax, origin, (1.35, 1.54), color=INK)
    ax.text(center - .055, 1.93, r"$x$", ha="right", va="bottom")
    ax.text(1.28, 1.57, r"$y$", ha="right", va="bottom")
    arrow(ax, (2.05, 1.54), (1.95, 1.78), color=INK, connection="arc3,rad=0.26")
    ax.text(2.08, 1.70, r"$r$", ha="left", va="center")

    braking_end = (right + .55 * math.sin(angle), front - .55 * math.cos(angle))
    lateral_end = (right - .55 * math.cos(angle), front - .55 * math.sin(angle))
    arrow(ax, (right, front), braking_end)
    arrow(ax, (right, front), lateral_end)
    ax.text(braking_end[0] + .08, braking_end[1], r"$F_{x,\mathrm{FR}}$", ha="left",
            va="center", color=BLUE)
    ax.text(lateral_end[0] - .03, lateral_end[1] - .09, r"$F_{y,\mathrm{FR}}$", ha="center",
            va="top", color=BLUE)

    ax.add_patch(Polygon([(center - .115, rear), (center, rear + .115),
                          (center + .115, rear), (center, rear - .115)],
                         closed=True, fc="white", ec=INK, lw=.95, zorder=6))
    arrow(ax, (center - .12, rear), (left + .17, rear), color=INK)
    arrow(ax, (center + .12, rear), (right - .17, rear), color=INK)
    ax.text(center, .49, "Limited-slip differential", ha="center", va="center")
    ax.plot([center, center], [.57, .80], lw=.65, color=GRAY, zorder=3)

    for y, label in [(2.34, "Front steer"), (.91, "Rear drive")]:
        ax.text(.16, y, label, ha="left", va="center", color=GRAY, fontsize=8.1)
    for y in axle_y:
        ax.plot([2.70, 3.26], [y, y], ls=(0, (2, 2)), lw=.50, color=GRAY)
    ax.add_patch(FancyArrowPatch((3.21, rear), (3.21, front), arrowstyle="<->",
                                color=GRAY, mutation_scale=7, lw=.63,
                                shrinkA=0, shrinkB=0))
    ax.text(3.28, (front + rear) / 2, r"$L$", ha="left", va="center", color=GRAY)


def load_view(ax, y, side):
    left, right, center = 4.22, 6.43, 5.33
    ax.plot([3.91, 6.80], [y, y], lw=.75, color=GRAY)
    if side:
        body = [(4.02, y + .24), (6.60, y + .24), (6.69, y + .33),
                (6.50, y + .43), (4.09, y + .43)]
        ax.add_patch(Polygon(body, closed=True, fc=PALE, ec=GRAY, lw=.72))
        for xpos in (left, right):
            ax.add_patch(Circle((xpos, y + .147), .147, fc=INK, ec="none", zorder=3))
    else:
        ax.add_patch(Rectangle((4.15, y + .26), 2.35, .18, fc=PALE, ec=GRAY, lw=.72))
        for xpos in (left, right):
            ax.add_patch(Rectangle((xpos - .084, y), .168, .28, fc=INK, ec="none", zorder=3))
    for xpos, length, label in (
        (left, .31, r"$F_{z,\mathrm{r}}$" if side else r"$F_{z,\mathrm{left}}$"),
        (right, .62, r"$F_{z,\mathrm{f}}$" if side else r"$F_{z,\mathrm{right}}$"),
    ):
        ax.plot([xpos, xpos], [y - .07, y], color=BLUE, lw=.65)
        arrow(ax, (xpos, y), (xpos, y + length))
        ax.text(xpos + .10, y + length + .015, label, color=BLUE, ha="left", va="bottom")
    ylabel = r"$\bar{a}_x<0$" if side else r"$\bar{a}_y>0$"
    arrow(ax, (center + .08, y + .47), (center - .43, y + .47), color=INK)
    ax.add_patch(Circle((center + .08, y + .47), .026, fc=INK, ec="none", zorder=7))
    ax.text(center - .16, y + .52, ylabel, ha="center", va="bottom")
    ax.text(center, y + .77, "Braking, side view" if side else "Left turn, rear view",
            ha="center", va="center", weight="bold")
    if side:
        ax.text(left, y - .105, "Rear", ha="center", va="top", color=GRAY)
        ax.text(right, y - .105, "Front", ha="center", va="top", color=GRAY)
    else:
        ax.text(left, y - .105, "Inside", ha="center", va="top", color=GRAY)
        ax.text(right, y - .105, "Outside", ha="center", va="top", color=GRAY)


def chassis_figure():
    fig = plt.figure(figsize=(7.16, 3.03))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7.16), ylim=(0, 3.03))
    ax.axis("off")
    plan_view(ax)
    load_view(ax, 1.97, side=True)
    load_view(ax, .69, side=False)
    ax.plot([3.48, 3.48], [.44, 2.83], color="#cbd0d4", lw=.65)
    ax.text(1.74, .14, "(a) Four-wheel layout and tire forces", ha="center", va="center")
    ax.text(5.35, .14, "(b) Load transfer", ha="center", va="center")
    return fig
