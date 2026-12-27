"""The process that runs code the model wrote. Started by `sandbox.run` and `sandbox.run_file`, never imported by the engine.

It loads its input and every library first, then closes itself off (`close_off`), and only then runs the code.
Nothing is imported from slideengine: the two files it needs are loaded by their paths.
"""

import contextlib
import copy
import importlib
import importlib.util
import io
import json
import math
import os
import pickle
import re
import sys
import traceback
import types
import warnings
import zoneinfo

CODE_NAME = "written_code.py"
PRINTED_MAX = 24000                     # characters of printed output handed back. Counts are asked for 16,000 and print 8,000 to 15,000; of seven that went beyond 16,000 six had less than 24,000
LOOK_DPI = 192                          # the picture that is looked at: two pixels per slide pixel
SMALL_TEXT_PT = 11.9                    # a hair under the 12 pt the picture rules ask for
INKED = 60                              # opacity (of 255) from which a pixel belongs to a letter
HALO_PX = 2                             # what the light rim of a text adds to its letters on each side
BUSY_SHARE = 0.05                       # share of a label's area that may differ from its background
BUSY_LEVEL = 60                         # summed red, green and blue distance that counts as another color
TIGHT_PX, TIGHT_SHARE = 3, 0.5          # a line or edge this close beside a label, along this share of its height, touches it
MARGIN_SHARE = 0.25                     # an empty edge wider than this share of the picture is reported; at a tenth, five of seven were drawn anew for a bar a little wider
EDGE_PX = 2                             # a shape that reaches further than this over the edge of the picture is cut
GROUND_SHARE = 0.9                      # a shape along this share of a side is a ground of the picture and may run out of it
BLOCKED_EVENTS = ("socket.", "subprocess.", "ctypes.", "winreg.", "urllib.", "http.", "ftplib.", "smtplib.", "imaplib.",
                  "poplib.", "telnetlib.", "webbrowser.", "pty.", "syslog.", "os.system", "os.exec", "os.posix_spawn",
                  "os.spawn", "os.startfile", "os.fork", "os.kill", "os.chmod", "os.chown",
                  "os.setxattr", "os.removexattr", "signal.", "sys.addaudithook", "sys.settrace", "sys.setprofile")
CHANGING_EVENTS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate", "os.utime",
                   "shutil.")
LISTING_EVENTS = ("os.listdir", "os.scandir", "os.walk", "os.chdir", "glob.glob")


# ---------------------------------------------------------------- closing the process off

def settle_libraries():
    """What libraries do for themselves the first time they are used and could not do in a closed process: scikit-learn looks up
    the libraries it computes with, and joblib starts further processes for `n_jobs`; here it uses threads. pandas' `query`
    runs a text as code and is taken away; the `query` of a search tree stays."""
    import pandas as pd

    def refused(*_args, **_named):
        raise PermissionError("not allowed in this code: DataFrame.query. Choose rows with a condition: frame[frame.a > 3]")
    pd.DataFrame.query = refused
    if "sklearn" in sys.modules:
        import joblib
        from sklearn.cluster import KMeans
        joblib.parallel_config(backend="threading")
        KMeans(1, n_init=1).fit([[0.0], [1.0]])


def limit_memory(megabytes):
    """No more memory than this for the process, and no second process."""
    limit = int(megabytes) * 1024 * 1024
    if os.name != "nt":
        import resource
        if sys.platform != "darwin":                    # macOS refuses a limit below the hundreds of GB it sets aside for every process
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("smallest", ctypes.c_size_t), ("largest", ctypes.c_size_t), ("processes", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    limits = Extended()
    limits.basic.flags = 0x100 | 0x8                    # memory of the process, number of processes
    limits.basic.processes = 1
    limits.process_memory = limit
    job = kernel.CreateJobObjectW(None, None)
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise OSError(ctypes.get_last_error(), "the memory limit could not be set")


def close_off(folder):
    """From here on: no network, no other program, nothing read outside Python and the fonts, nothing written
    outside `folder`. An audit hook cannot be taken away again."""
    import matplotlib
    from matplotlib import font_manager

    def real(path):
        return os.path.normcase(os.path.realpath(os.fsdecode(path)))

    own = real(folder)
    readable = {own, real(sys.prefix), real(sys.base_prefix), real(matplotlib.get_configdir()), real(matplotlib.get_cachedir())}
    readable |= {real(os.path.dirname(font.fname)) for font in font_manager.fontManager.ttflist}
    readable |= {real(path) for path in (*zoneinfo.TZPATH, "/sys/fs/cgroup")}       # Linux and macOS: the time zones, and how many processors there are
    readable = tuple(readable)
    writing_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def inside(path, roots):
        path = real(path)
        return any(path == root or path.startswith(root + os.sep) for root in roots)

    def refuse(what):
        raise PermissionError("not allowed in this code: " + what)

    def watch(event, args):
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                return
            writing = bool(mode and set(mode) & set("wax+")) or bool(isinstance(flags, int) and flags & writing_flags)
            if not inside(path, (own,) if writing else readable):
                refuse("opening %s" % os.path.basename(os.fsdecode(path)))
        elif event.startswith(CHANGING_EVENTS):
            if not all(inside(item, (own,)) for item in args if isinstance(item, (str, bytes, os.PathLike))):
                refuse(event)
        elif event in LISTING_EVENTS:
            if not all(inside(item or ".", readable) for item in args if isinstance(item, (str, bytes, os.PathLike))):
                refuse(event)
        elif event.startswith(BLOCKED_EVENTS):
            refuse(event)

    sys.addaudithook(watch)


# ---------------------------------------------------------------- results as plain data

def plain_table(data, shared):
    """A table as its column names, their kinds and its rows. Clock times lose their offset from UTC, so all of a table must have one."""
    import numpy as np
    import pandas as pd
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if not isinstance(data, pd.DataFrame):                  # beside a gap pandas makes long whole numbers decimals, which cannot hold them
        for name, cells in pd.DataFrame(data, dtype=object).items():
            if pd.api.types.is_float_dtype(frame[name]) and any(isinstance(cell, (int, np.integer)) and abs(int(cell)) > 2 ** 53 for cell in cells):
                frame[name] = cells.map(lambda cell: None if pd.isna(cell) else str(cell))
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index(drop=frame.index.name is None and not isinstance(frame.index, pd.MultiIndex))
    names = [" ".join(str(part) for part in name if str(part)) if isinstance(name, tuple) else str(name) for name in frame.columns]
    if len(set(names)) != len(names):
        raise ValueError("a table has two columns with the same name: %s" % ", ".join(names))
    frame = frame.set_axis(names, axis=1).copy()
    zoned = [name for name in names if isinstance(frame[name].dtype, pd.DatetimeTZDtype)]
    if len({moment.utcoffset() for name in zoned for moment in frame[name].dropna()}) > 1:
        raise ValueError("the clock times in %s have different offsets from UTC, as when the clocks change, so the time between two of them would "
                         "come out wrong; give UTC (.dt.tz_convert('UTC')), or .dt.tz_localize(None) where only the clock time counts" % " and ".join(map(repr, zoned)))
    for name in zoned:
        frame[name] = frame[name].dt.tz_localize(None)
    rows = [[shared.plain(value) for value in row] for row in frame.astype(object).itertuples(index=False, name=None)]
    return {"columns": names, "kinds": shared.kinds_of(frame), "rows": rows}


class Watched(dict):
    """A dict that notes which of its entries were used, also in its copies. Because it has an `__iter__` of its own, `dict(it)` and
    `{**it}` take every entry through `__getitem__`; of a plain subclass Python would copy them unseen."""

    def __init__(self, items, used):
        super().__init__(items)
        self.used = used

    def __deepcopy__(self, memo):
        return Watched(copy.deepcopy(dict(super().items()), memo), self.used)

    def copy(self):
        return Watched(super().items(), self.used)

    __copy__ = copy

    def __iter__(self):
        return super().__iter__()

    def __getitem__(self, name):
        value = super().__getitem__(name)                   # one that does not exist was not used
        self.used.add(name)
        return value

    def get(self, name, default=None):
        return self[name] if name in self else default

    def values(self):
        return [self[name] for name in self]

    def items(self):
        return [(name, self[name]) for name in self]


def watched_fact(name, fields, used):
    """A fact that notes its name when it is read, however the code came by it."""
    class Fact(types.SimpleNamespace):
        def __getattribute__(self, field):
            if not field.startswith("_"):
                used.add(name)
            return super().__getattribute__(field)
    return Fact(**fields)


# ---------------------------------------------------------------- the kinds of code

def run_analysis(space, given, job, folder):
    shared, tables = given["shared"], {}
    result = shared.analysed(space, given["tables"])
    for name, table in result["tables"].items():
        entry = table if isinstance(table, dict) and "data" in table else {"data": table}
        about = shared.plain({key: item for key, item in entry.items() if key != "data"})
        tables[str(name)] = {"about": about, **plain_table(entry["data"], shared)}
    return {"facts": shared.plain(result["facts"]), "tables": tables, "notes": shared.plain(result["notes"])}


def run_tests(space, given, job, folder):
    """Checks of an answer on the raw tables. They only print what they find."""
    space["test"]({name: table.copy() for name, table in given["tables"].items()})
    return {}


def run_picture(space, given, job, folder):
    used = {"facts": set(), "tables": set(), "icons": set()}
    facts = {name: watched_fact(name, fields, used["facts"]) for name, fields in given["facts"].items()}
    style = {**job["style"], "icons": Watched(job["style"]["icons"], used["icons"])}
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        fig = given["kit"].draw_picture(space["picture"], Watched(given["tables"], used["tables"]), facts, style, job["size"])
        words = given["kit"].words_of(fig)
        found = {**inspect_picture(fig, *job["size"], given["kit"].ticks_of), "words": words}
    found["missing"] = sorted({chr(int(number)) for note in told for number in re.findall(r"^Glyph (\d+) .*missing from", str(note.message))})
    found["used"] = {part: sorted(names) for part, names in used.items()}
    fig.savefig(os.path.join(folder, "picture.png"), dpi=LOOK_DPI)
    return found


TASKS = {"analysis": run_analysis, "tests": run_tests, "picture": run_picture}


# ---------------------------------------------------------------- what can be measured about a picture

def letters_box(item, box, pen, height):
    """The box of the letters as they are drawn, found by drawing this text alone. Matplotlib's box of a text is as high as
    its lines are set, so a number and the name close below it would count as touching."""
    import numpy as np
    pen.clear()
    item.draw(pen)
    left, top = max(0, int(box.x0) - 3), max(0, int(height - box.y1) - 3)
    inked = np.asarray(pen.buffer_rgba())[top:max(0, int(height - box.y0) + 4), left:max(0, int(box.x1) + 4), 3] > INKED
    rows, columns = np.flatnonzero(inked.any(axis=1)), np.flatnonzero(inked.any(axis=0))
    if not len(rows):
        return box.x0, box.y0, box.x1, box.y1
    halo = HALO_PX if item.get_path_effects() else 0
    return (left + columns[0] + halo, height - top - rows[-1] - 1 + halo, left + columns[-1] + 1 - halo, height - top - rows[0] - halo)


def text_items(fig, ticks, drawn):
    """Every drawn text with the box of its letters in slide pixels, counted from the bottom left. Tick labels are marked: they are the
    scale of a chart."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.text import Text
    (width, height), renderer, items = fig.canvas.get_width_height(), fig.canvas.get_renderer(), []
    pen = RendererAgg(width, height, fig.dpi)
    for item in fig.findobj(Text):
        words = item.get_text().strip()
        if not words or not item.get_visible() or (item.axes is not None and not item.axes.get_visible()):
            continue
        if id(item) in ticks and id(item) not in drawn:
            continue
        box = item.get_window_extent(renderer)
        if box.width >= 0.5 and box.height >= 0.5:
            letters = letters_box(item, box, pen, height)
            cut = box.x0 < -1 or box.x1 > width + 1 or (box.y0 < 0 and letters[1] <= 0) or (box.y1 > height and letters[3] >= height)
            items.append({"text": words, "box": [round(float(v), 1) for v in letters], "cut": bool(cut),
                          "size": float(item.get_fontsize()), "tick": id(item) in ticks,
                          "turned": float(item.get_rotation()) % 90 != 0, "artist": item})
    return items


def cut_shapes(fig, width, height):
    """Where the edge of the picture cuts shapes, or leaves them out: the stretches along each side, in slide pixels from the bottom
    left. Only the layers that cover the whole picture count; what a chart draws outside its range is not meant to be seen."""
    renderer, sides = fig.canvas.get_renderer(), {"top": [], "bottom": [], "left": [], "right": []}
    for ax in fig.axes:
        if any(abs(a - b) > 1e-6 for a, b in zip(ax.get_position().bounds, (0, 0, 1, 1))):
            continue
        for shape in (*ax.patches, *ax.lines, *ax.collections, *ax.images):
            x0, y0, x1, y1 = shape.get_window_extent(renderer).extents
            if shape.get_clip_path() is not None:           # the code itself lets only a part of it show
                path, place = shape.get_clip_path().get_transformed_path_and_affine()
                shown = path.get_extents(place)
                x0, y0, x1, y1 = max(x0, shown.x0), max(y0, shown.y0), min(x1, shown.x1), min(y1, shown.y1)
            if (not shape.get_visible() or not all(map(math.isfinite, (x0, y0, x1, y1))) or x1 < x0 or y1 < y0
                    or x1 - x0 >= GROUND_SHARE * width or y1 - y0 >= GROUND_SHARE * height):
                continue
            for side, over, start, end, long in (("top", y1 - height, x0, x1, width), ("bottom", -y0, x0, x1, width),
                                                 ("left", -x0, y0, y1, height), ("right", x1 - width, y0, y1, height)):
                if over > EDGE_PX and end > 0 and start < long:
                    sides[side].append([max(0, int(start)), min(int(long), int(end) + 1)])
    cut = {}
    for side, stretches in sides.items():
        for start, end in sorted(stretches):
            if cut.get(side) and start <= cut[side][-1][1] + 8:     # parts of one thing
                cut[side][-1][1] = max(cut[side][-1][1], end)
            else:
                cut.setdefault(side, []).append([start, end])
    return cut


def inspect_picture(fig, width, height, ticks_of):
    """Words that collide, leave the picture, are too small or lie over drawn marks, shapes cut at the edge, and edges left empty."""
    import numpy as np
    fig.canvas.draw()
    items = text_items(fig, *ticks_of(fig))
    found = {"outside": [], "overlap": [], "small": [], "over_marks": [], "tight": [], "empty_edges": {}, "cut": cut_shapes(fig, width, height)}
    for index, item in enumerate(items):
        if item["cut"]:
            found["outside"].append(item["text"])
        if item["size"] < SMALL_TEXT_PT:
            found["small"].append("%s (%.1f pt)" % (item["text"], item["size"]))
        for other in items[index + 1:]:
            a, b = item["box"], other["box"]
            if (not item["turned"] and not other["turned"] and min(a[2], b[2]) - max(a[0], b[0]) > 0.5
                    and min(a[3], b[3]) - max(a[1], b[1]) > 0.5):
                found["overlap"].append([item["text"], other["text"]])
    full = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for item in items:
        item["artist"].set_visible(False)
    fig.canvas.draw()
    bare = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for item in items:
        item["artist"].set_visible(True)
        if item["tick"] or item["turned"] or item["artist"].get_bbox_patch() is not None or item["artist"].get_path_effects():
            continue
        x0, y0, x1, y1 = item["box"]
        rows, left, right = slice(max(0, int(height - y1)), int(height - y0) + 1), max(0, int(x0)), int(x1) + 1
        crop = bare[rows, left:right].reshape(-1, 3)
        if len(crop):
            colors, counts = np.unique(crop, axis=0, return_counts=True)
            ground = colors[counts.argmax()]

            def other(pixels):
                return np.abs(pixels - ground).sum(axis=-1) > BUSY_LEVEL
            beside = np.hstack([other(bare[rows, max(0, left - TIGHT_PX):left]), other(bare[rows, right:right + TIGHT_PX])])
            if other(crop).mean() > BUSY_SHARE:
                found["over_marks"].append(item["text"])
            elif beside.size and beside.mean(axis=0).max() > TIGHT_SHARE:
                found["tight"].append(item["text"])
    ink = np.abs(full - full[0, 0]).sum(axis=2) > 24
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(rows):
        edges = {"left": columns[0], "right": width - 1 - columns[-1], "top": rows[0], "bottom": height - 1 - rows[-1]}
        found["empty_edges"] = {side: int(room) for side, room in edges.items()
                                if room > MARGIN_SHARE * (width if side in ("left", "right") else height)}
    found["blank"] = not len(rows)
    found["texts"] = [{key: item[key] for key in ("text", "box", "size", "tick")} for item in items]
    return found


# ---------------------------------------------------------------- one job

def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def own_traceback(error, code):
    """The error and the lines of the written code it went through."""
    lines = code.splitlines()
    steps = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == CODE_NAME]
    shown = ["line %d: %s" % (frame.lineno, lines[frame.lineno - 1].strip()) for frame in steps if frame.lineno <= len(lines)]
    return "\n".join([*shown, "%s: %s" % (type(error).__name__, error)])


def main(folder):
    with open(os.path.join(folder, "job.json"), encoding="utf-8") as file:
        job = json.load(file)
    with open(os.path.join(folder, "input.pkl"), "rb") as file:
        given = pickle.load(file)
    sys.dont_write_bytecode = True
    limit_memory(job["memory_mb"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot                                                    # noqa: F401  loaded before the lock
    for name in job["imports"]:
        try:
            importlib.import_module(name)
        except Exception as error:                                              # a library that is broken or blocked on this computer
            return hand_back(folder, {"ok": False, "error": "%s cannot be loaded on this computer, do without it (%s)" % (name, error), "printed": ""})
    given["shared"] = load_by_path("standalone", os.path.join(os.path.dirname(os.path.abspath(__file__)), "standalone.py"))
    if job["kit"]:
        given["kit"] = load_by_path("picture_kit", job["kit"])
    settle_libraries()
    printed = io.StringIO()
    close_off(folder)
    try:
        with contextlib.redirect_stdout(printed):
            space = {"__name__": "written_code"}
            exec(compile(job["code"], CODE_NAME, "exec"), space)
            answer = {"ok": True, "result": TASKS[job["task"]](space, given, job, folder)}
    except BaseException as error:                                              # whatever the written code raises is its answer
        answer = {"ok": False, "error": own_traceback(error, job["code"])}
    said = printed.getvalue()
    cut = max(0, len(said) - PRINTED_MAX)
    hand_back(folder, {**answer, "printed": said[:PRINTED_MAX] + ("\n... cut here, %d characters more" % cut if cut else ""), "cut": cut})


def hand_back(folder, answer):
    with open(os.path.join(folder, "answer.json"), "w", encoding="utf-8") as file:
        json.dump(answer, file, ensure_ascii=False, allow_nan=False)


def run_file(path, megabytes):
    """A generated script, run from its own folder and closed off in it."""
    import runpy
    sys.dont_write_bytecode = True
    limit_memory(megabytes)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot                                                    # noqa: F401
    import openpyxl                                                             # noqa: F401
    settle_libraries()
    close_off(os.path.dirname(os.path.abspath(path)))
    sys.argv = [path]
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "--file":
        run_file(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
