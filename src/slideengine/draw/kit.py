"""Tools for a picture whose code is written for one page (slideengine.author).

THIS FILE IS COPIED INTO make_charts.py, so it may import only the standard library, numpy and matplotlib.

Everything is placed in slide pixels, counted from the bottom left of the picture. So the parts of an illustration, the
arrow between two charts and the label on a curve share one coordinate system, whatever scales the charts have.
"""

import copy
import math
import re
from collections import namedtuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.axis import Axis
from matplotlib.text import Text
from matplotlib.ticker import LogFormatterSciNotation

PICTURE_DPI = 96            # one unit is one slide pixel; the files are written finer than this
SIGNS_FONT = "DejaVu Sans"  # comes with matplotlib and holds the signs that the fonts of a report lack, such as the raised minus
UNIT_LETTERS = 5            # "6 MW", "7 m/s", "12 hours": longer words after a number are no unit but the thing that is counted
# "center" is the middle of the capital letters, so words side by side at one height stand on one line and sit in the middle of a shape.
ANCHORS = {"center": "center_baseline", "top": "top", "bottom": "bottom", "baseline": "baseline"}


class TextBox(namedtuple("TextBox", "x0 y0 x1 y1")):
    """The place a text takes: box.x1 or box[2], box.width, box.height."""

    width = property(lambda self: self.x1 - self.x0)
    height = property(lambda self: self.y1 - self.y0)


class Kit:
    """What the code of a picture gets as `kit`: the empty figure, two pixel layers and a few drawing tools."""

    def __init__(self, fig, style, size):
        self.fig, self.style = fig, style
        self.width, self.height = size
        self.colors = dict(style["colors"])
        self.back = self._layer(-10)            # under the charts
        self.front = self._layer(50)            # over the charts

    def _layer(self, zorder):
        ax = self.fig.add_axes((0, 0, 1, 1), zorder=zorder)
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.axis("off")
        ax.patch.set_visible(False)
        return ax

    def color(self, name):
        """A color of the report by its name; any other matplotlib color is passed through."""
        return self.colors.get(name, name)

    def chart(self, left, bottom, width, height, grid="y", up=None, across=None):
        """Axes for data whose plot area is this box. Leave room outside it for tick labels and axis names. `up` names the vertical
        axis, in one line above the chart, `across` the horizontal one, below it: so all charts of a report name them alike."""
        ax = self.fig.add_axes((left / self.width, bottom / self.height, width / self.width, height / self.height))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)
        if grid:
            ax.grid(axis=grid)
        if up:
            self.text(left, bottom + height + 12, up, 13, "muted", anchor="bottom")
        if across:
            ax.set_xlabel(across)
        return ax

    def at(self, ax, x, y):
        """Where a data point of a chart lies in the picture. Set the axis limits first."""
        px, py = ax.transData.transform((x, y))
        return float(px), float(py)

    def text(self, x, y, words, size=14, color="ink", bold=False, align="left", anchor="center", width=None, halo=False, on=None):
        """Words at a point. align: left, center, right. anchor: top, center, bottom, baseline. `width` breaks the words
        into lines no wider than that. Returns the box they take, with x0, y0, x1, y1, width and height."""
        ax = on or self.front
        weight = "bold" if bold else "normal"
        lines = str(words).split("\n")
        if width:
            lines = [line for part in lines for line in self._wrap(part, size, weight, width)]
        item = ax.text(x, y, "\n".join(lines), fontsize=size, color=self.color(color), fontweight=weight, ha=align, va=ANCHORS[anchor], multialignment=align)
        if halo:
            from matplotlib import patheffects
            item.set_path_effects([patheffects.withStroke(linewidth=3.5, foreground=self.color("white"))])
        box, up = item.get_window_extent(self.fig.canvas.get_renderer()), {"top": 1, "bottom": -1}.get(anchor, 0)
        if up and len(lines) > 1 and on is None:        # matplotlib puts some air above and below several lines and none at a single one: beside each other they would not line up
            single = ax.text(x, y, lines[0], fontsize=size, fontweight=weight)
            up *= (box.height / len(lines) - single.get_window_extent(self.fig.canvas.get_renderer()).height) / 2
            single.remove()
            item.set_y(y + up)
            box = item.get_window_extent(self.fig.canvas.get_renderer())
        return TextBox(float(box.x0), float(box.y0), float(box.x1), float(box.y1))

    def measure(self, words, size=14, bold=False):
        """Width of one line of words."""
        return self._line_width(words, size, "bold" if bold else "normal")

    def _line_width(self, words, size, weight):
        renderer = self.fig.canvas.get_renderer()
        font = matplotlib.font_manager.FontProperties(family=matplotlib.rcParams["font.family"], size=size, weight=weight)
        return renderer.get_text_width_height_descent(words, font, ismath=False)[0]

    def _wrap(self, words, size, weight, width):
        """As few lines as fit in `width`, of even length and ending where the reader pauses. A number keeps its unit, the short
        word after it."""
        pieces = []
        for word in words.split(" "):
            if pieces and pieces[-1][-1:].isdigit() and len(word) <= UNIT_LETTERS:
                pieces[-1] += " " + word
            else:
                pieces.append(word)
        best = [(0, 0.0, [])]               # for the first n pieces: number of lines, how uneven they are, the lines
        for end in range(1, len(pieces) + 1):
            ways = []
            for start in range(end - 1, -1, -1):
                line = " ".join(pieces[start:end])
                filled = self._line_width(line, size, weight) / width
                if filled > 1 and ways:
                    break
                count, uneven, before = best[start]
                pause = 0 if end == len(pieces) or line[-1:] in ",;:.!?" else 0.15
                ways.append((count + 1, uneven + (1 - filled) ** 2 + pause, before + [line]))
            best.append(min(ways))
        return best[-1][2]

    def arrow(self, start, end, color="ink", line=2, bend=0.0, both=False, dashed=False, head=14, on=None):
        """An arrow between two points. `bend` curves it (-0.4 to 0.4)."""
        arrow = patches.FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=head,
                                        connectionstyle="arc3,rad=%g" % bend, shrinkA=0, shrinkB=0, linewidth=line,
                                        linestyle=(0, (4, 3)) if dashed else "solid", color=self.color(color), joinstyle="miter")
        return (on or self.front).add_patch(arrow)

    def line(self, points, color="ink", line=2, dashed=False, on=None):
        """A line through points."""
        return (on or self.front).plot([p[0] for p in points], [p[1] for p in points], color=self.color(color), linewidth=line,
                                       linestyle=(0, (4, 3)) if dashed else "solid", solid_joinstyle="round")[0]

    def box(self, x, y, width, height, fill="panel", edge=None, line=1.5, radius=8, on=None):
        """A rounded box, its bottom left corner at x, y."""
        shape = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=%g" % min(radius, width / 2, height / 2),
                                       facecolor=self.color(fill) if fill else "none",
                                       edgecolor=self.color(edge) if edge else "none", linewidth=line if edge else 0)
        return (on or self.back).add_patch(shape)

    def span(self, start, end, words=None, color="ink", size=14, side="above", line=1.5, bold=True):
        """A measuring line between two points, with short end marks and its words in the middle.
        side: above, below, left, right or on (the words interrupt the line)."""
        (x0, y0), (x1, y1) = start, end
        long = math.hypot(x1 - x0, y1 - y0) or 1.0
        nx, ny = -(y1 - y0) / long * 5, (x1 - x0) / long * 5
        self.line([start, end], color, line)
        for x, y in (start, end):
            self.line([(x - nx, y - ny), (x + nx, y + ny)], color, line)
        if words is None:
            return None
        gap = 7
        place = {"above": (0, gap, "center", "bottom"), "below": (0, -gap, "center", "top"), "left": (-gap, 0, "right", "center"),
                 "right": (gap, 0, "left", "center"), "on": (0, 0, "center", "center")}[side]
        box = self.text((x0 + x1) / 2 + place[0], (y0 + y1) / 2 + place[1], words, size, color, bold, place[2], place[3])
        if side == "on":
            self.front.add_patch(patches.Rectangle((box.x0 - 4, box.y0 - 2), box.width + 8, box.height + 4, facecolor=self.color("white"),
                                                   edgecolor="none", zorder=2.1))        # over the line, under the words
        return box

    def pointer(self, words, at, to, size=14, color="ink", bold=False, align="left", width=None, line=1.2):
        """Words at one point with a thin line to the thing they name."""
        box = self.text(at[0], at[1], words, size, color, bold, align, "center", width)
        x = box.x0 - 5 if to[0] < box.x0 else box.x1 + 5 if to[0] > box.x1 else min(max(to[0], box.x0), box.x1)
        y = min(max(to[1], box.y0), box.y1) if not box.x0 <= to[0] <= box.x1 else (box.y0 - 4 if to[1] < box.y0 else box.y1 + 4)
        self.line([(x, y), to], color, line)
        return box


    def icon(self, name, x, y, size=40, color="ink", ground="white", on=None, anchor="center"):
        """A pictogram with its middle at x, y. `ground` is the color behind it, for the parts that are cut out.
        With anchor="bottom" what one sees of it has its middle over x, stands on y and is as high as `size`, a wide one lower: so several of them line up."""
        if name not in self.style["icons"]:
            raise KeyError("there is no pictogram %r; there are: %s" % (name, ", ".join(sorted(self.style["icons"]))))
        ax, left, top = on or self.front, x - size / 2, y + size / 2
        if anchor == "bottom":
            x0, y0, x1, y1 = self.ink_box(self.style["icons"][name])
            size = min(size / (y1 - y0), 1.25 * size / (x1 - x0))
            left, top = x - (x0 + x1) / 2 * size, y + y1 * size
        for kind, inked, *numbers in self.style["icons"][name]:
            paint, layer = self.color(color if inked else ground), 3
            if kind in ("line", "arc"):
                thick, points = self._stroke(kind, numbers)
                ax.plot([left + a * size for a, _ in points], [top - b * size for _, b in points], color=paint, linewidth=thick * size * 72 / PICTURE_DPI, solid_capstyle="butt", solid_joinstyle="miter", zorder=layer)
            elif kind == "shape":
                points = [(left + a * size, top - b * size) for a, b in zip(numbers[::2], numbers[1::2])]
                ax.add_patch(patches.Polygon(points, closed=True, facecolor=paint, edgecolor="none", zorder=layer))
            elif kind == "disc":
                cx, cy, rx, ry = numbers
                ax.add_patch(patches.Ellipse((left + cx * size, top - cy * size), 2 * rx * size, 2 * ry * size, facecolor=paint, edgecolor="none", zorder=layer))
            else:
                bx, by, wide, tall, corner = numbers
                ax.add_patch(patches.FancyBboxPatch((left + bx * size, top - (by + tall) * size), wide * size, tall * size, facecolor=paint, edgecolor="none",
                                                    boxstyle="round,pad=0,rounding_size=%g" % (corner * size), zorder=layer))

    @staticmethod
    def _stroke(kind, numbers):
        """How thick a line or an arc of a pictogram is, and the points it runs through."""
        if kind == "line":
            return numbers[0], list(zip(numbers[1::2], numbers[2::2]))
        thick, cx, cy, rx, ry, start, end = numbers
        angles = [math.radians(start + (end - start) * step / 48) for step in range(49)]
        return thick, [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]

    @staticmethod
    def ink_box(parts):
        """What the ink of a pictogram covers of the unit box: left, top, right, bottom."""
        spots = []
        for kind, inked, *numbers in parts:
            if not inked:
                continue
            if kind in ("line", "arc"):
                thick, points = Kit._stroke(kind, numbers)
                sides = [((d - b) / math.hypot(c - a, d - b), (a - c) / math.hypot(c - a, d - b)) for (a, b), (c, d) in zip(points, points[1:])]
                for spot, (ax, ay), (bx, by) in zip(points, sides[:1] + sides, sides + sides[-1:]):       # at a corner the edges meet farther out
                    out = thick / 2 / (1 + ax * bx + ay * by)
                    spots += [(spot[0] + way * out * (ax + bx), spot[1] + way * out * (ay + by)) for way in (1, -1)]
            elif kind == "shape":
                spots += zip(numbers[::2], numbers[1::2])
            elif kind == "disc":
                cx, cy, rx, ry = numbers
                spots += [(cx - rx, cy - ry), (cx + rx, cy + ry)]
            else:
                bx, by, wide, tall, _corner = numbers
                spots += [(bx, by), (bx + wide, by + tall)]
        xs, ys = zip(*spots)
        return min(xs), min(ys), max(xs), max(ys)


class PlainLog(LogFormatterSciNotation):
    """Labels of a log scale as numbers everyone reads, 0.1, 10, 1,000, where matplotlib writes powers. Wider scales keep the powers."""

    def __call__(self, value, position=None):
        words = super().__call__(value, position)
        low, high = sorted(self.axis.get_view_interval())
        if not words or low < 1e-4 or high > 1e6:
            return words
        return "%s" % format(value, ",.0f" if value >= 1 and abs(value - round(value)) < 1e-9 * value else ",.4g")


def plain_log_scales(fig):
    """Every log scale that still has the labels matplotlib gives it gets plain numbers."""
    for axis in [axis for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) if axis.get_scale() == "log"]:
        for get, put in ((axis.get_major_formatter, axis.set_major_formatter), (axis.get_minor_formatter, axis.set_minor_formatter)):
            if type(get()) is LogFormatterSciNotation:
                put(PlainLog(axis.get_transform().base, labelOnlyBase=get().labelOnlyBase))


def close_percents(fig):
    """95% where the code of the picture says 95 %, as everywhere else in the report."""
    for item in fig.findobj(Text):
        words = item.get_text()
        if (closed := re.sub(r"(?<=\d)[ \u00a0]%", "%", words)) != words:
            item.set_text(closed)


def picture_defaults(style):
    """Matplotlib settings that make every picture of a report look like one system."""
    colors = style["colors"]
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": [*style["fonts"], SIGNS_FONT], "font.size": 13, "axes.unicode_minus": False,
        "axes.edgecolor": colors["axis"], "axes.linewidth": 0.9, "axes.labelcolor": colors["muted"], "axes.labelsize": 13,
        "axes.titlesize": 14, "xtick.color": colors["axis"], "ytick.color": colors["axis"], "xtick.labelcolor": colors["muted"],
        "ytick.labelcolor": colors["muted"], "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.major.pad": 5,
        "ytick.major.pad": 5, "text.color": colors["ink"], "grid.color": colors["grid"], "grid.linewidth": 0.8,
        "axes.prop_cycle": matplotlib.cycler(color=[colors[name] for name in style["series"]]),
        "lines.linewidth": 2.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
        "legend.fontsize": 12, "figure.facecolor": colors["white"], "axes.facecolor": "none", "savefig.facecolor": colors["white"],
        "svg.fonttype": "path", "svg.hashsalt": "slideengine",
        "text.hinting": "none",             # words are as wide in the finished picture as they are measured; fitted to whole pixels they grow by 3%
    })


def draw_picture(function, tables, facts, style, size):
    """A new figure of `size` slide pixels, drawn by `function(kit, tables, facts)`. The function works on copies: what it changes
    must not reach the next picture."""
    style = copy.deepcopy(style)
    picture_defaults(style)
    fig = plt.figure(figsize=(size[0] / PICTURE_DPI, size[1] / PICTURE_DPI), dpi=PICTURE_DPI)
    function(Kit(fig, style, size), copy.deepcopy(tables), copy.deepcopy(facts))
    plain_log_scales(fig)
    close_percents(fig)
    return fig


def ticks_of(fig):
    """The ids of all tick labels, and of those that are drawn: matplotlib keeps labels for ticks outside the range of a chart and
    for axes that are switched off, such as the two that lie under and over the whole picture."""
    ticks, drawn = set(), set()
    for axis in fig.findobj(Axis):
        ticks |= {id(label) for label in axis.get_ticklabels(which="both")}
        if axis.axes.axison and axis.axes.get_visible() and axis.get_visible():
            drawn |= {id(label) for tick in axis._update_ticks() for label in (tick.label1, tick.label2)}
    return ticks, drawn


def words_of(fig):
    """All words and numbers one sees in a picture, a text on a line."""
    fig.canvas.draw()
    ticks, drawn = ticks_of(fig)
    return "\n".join(" ".join(item.get_text().split()) for item in fig.findobj(Text) if item.get_visible() and item.get_text().strip() and (id(item) not in ticks or id(item) in drawn))


def save_picture(fig, stem, dpi):
    """Write <stem>.png and <stem>.svg, then release the figure. Its letters are drawn as shapes, so the svg also carries its words, for a
    search, for a screen reader, and to tell whether a picture drawn again still says the same."""
    words = words_of(fig)
    fig.savefig(str(stem) + ".png", dpi=dpi, metadata={"Software": None})
    fig.savefig(str(stem) + ".svg", metadata={"Date": None, "Creator": None, "Description": words})
    plt.close(fig)
