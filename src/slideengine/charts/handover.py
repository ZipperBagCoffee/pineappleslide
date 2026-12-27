"""Bind selection outputs to drawing inputs and the ledger of plotted values."""

from __future__ import annotations

import json
import re
from decimal import Decimal

import numpy as np
import pandas as pd

from ..config import load_text, load_theme, read_registry_yaml
from ..analysis.registry import load_method_registry
from ..specs import Fact, FactValue, SpecError
from .order import natural_order
from ..units import difference_unit, name_and_unit, uncertainty_decimals, with_unit


def load_boundary(path):
    """Translate a GeoJSON FeatureCollection to the corner rows consumed by draw.maps."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("type") != "FeatureCollection" or not data.get("features"):
            raise ValueError("expected a nonempty GeoJSON FeatureCollection")
        rows = []
        for feature in data["features"]:
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise ValueError("expected a GeoJSON Feature")
            props = feature.get("properties") or {}
            region = props.get("region", props.get("name", feature.get("id")))
            if region is None or not str(region).strip():
                raise ValueError("each feature needs properties.region, properties.name or id")
            geometry = feature["geometry"]
            polygons = geometry["coordinates"]
            if geometry["type"] == "Polygon":
                polygons = [polygons]
            elif geometry["type"] != "MultiPolygon" or not polygons:
                raise ValueError("expected Polygon or MultiPolygon outlines")
            for polygon in polygons:
                if len(polygon) != 1:
                    raise ValueError("expected one outer ring per polygon, without holes")
                ring = np.asarray(polygon[0], dtype=float)
                # GeoJSON linear rings are closed and contain at least four positions (RFC 7946 §3.1.6).
                if (ring.ndim != 2 or len(ring) < 4 or ring.shape[1] < 2 or not np.isfinite(ring).all()
                        or not np.array_equal(ring[0], ring[-1])):
                    raise ValueError("expected a closed ring of finite coordinates")
                part = len(rows)
                rows.extend({"region": str(region), "part": part, "x": float(x), "y": float(y)}
                            for x, y in ring[:, :2])
        return rows
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SpecError(f"{path}: invalid map boundary ({exc})") from None


def _composite(panel, contract, frame, fields, options, rules, language):
    """Bind the selected panel and the slot declarations to the children's contracts."""
    config = rules.handover
    slots = options.get("slots", [])
    if "base" in contract.options:
        base = config["overlays"].get(options.get("kind"))
        if not base:
            return "missing base declaration"
        parts = [base]
    else:
        parts = list(config["layouts"].get("+".join(slots), []))
        if not parts or len(parts) != len(slots):
            return "missing composite parts"
    if panel:
        child = rules.archetypes.get(panel.draw_function)
        bindings = {f.name: f.name for f in child.fields if f.required or f.name in fields}
        selected = {"draw_function": child.name, "fields": bindings, "options": panel.draw_options}
        # D7 supplies one percentage. A donut also needs its complement,
        # whereas a progress bar or a grid reads the percentage directly.
        if child.name == "pie" and len(frame) == 1 and "value" in fields and "category" not in fields:
            value = frame[fields["value"]].iat[0]
            if not 0 <= value <= 100:
                return "a percentage must be between zero and 100"
            frame.loc[1, fields["value"]] = np.nan
            frame["slice_pct"] = [value, 100 - value]
            names = options.get("display_names", {})
            frame["slice_label"] = [names.get(fields["value"], fields["value"]), load_text(language).get("chart_labels", {}).get("remainder", "Remainder")]
            fields.update(category="slice_label", slice_pct="slice_pct")
            bindings["value"] = "slice_pct"
            selected["options"] = {**panel.draw_options, "center_value": False}
        parts[slots.index("chart") if slots else 0] = selected

    groups = []
    if "part" in fields:
        groups = list(frame[fields["part"]].dropna().unique())
        if len(groups) != len(parts):
            return "one nonempty group is required for each composite slot"
        if "zoom_panel" in slots:
            groups.sort(key=lambda group: -int((frame[fields["part"]] == group).sum()))
    bound = []
    for index, part in enumerate(parts):
        child = rules.archetypes.get(part["draw_function"])
        if any(key not in fields or fields[key] not in frame for key in part["fields"].values()):
            return "missing column for composite base or part"
        mapping = {role: fields[key] for role, key in part["fields"].items()}
        if child.name == "kpi_tiles":
            mapping.update({role: col for role, col in fields.items() if role.rstrip("0123456789") == "value"})
        if any(f.required and f.name not in mapping for f in child.fields):
            return "missing required child field"
        if any(not child.field(k.rstrip("0123456789")) for k in mapping):
            return "undeclared child field"
        opts = {k: v for k, v in part.get("options", {}).items() if rules.archetypes.knows_option(child.name, k)}
        if mapping.get("value") == "slice_pct":
            opts["emphasis"] = [frame["slice_label"].iloc[0]]       # the remainder is context, not a second subject
        if child.name == "kpi_tiles":
            opts["tiles"] = len(mapping)
            mapping.update({role: fields[role] for role in ("events", "n") if role in fields})
        if fields.get("value") in mapping.values() or mapping.get("value") == "slice_pct":
            # A part that shows the value itself prints it as the picture was told to: with its unit, decimals and name.
            for key in ("value_unit", "value_decimals", "display_names", "words"):
                if key in options:
                    opts.setdefault(key, options[key])
        spec = {"draw_function": child.name, "fields": mapping, "options": opts}
        if groups:
            spec["part"] = groups[index]
        if child.name == "choropleth":
            # Composite panels filter rows by the child fields. Pass
            # polygon rows separately through the map renderer's contract.
            opts["boundary"] = frame.loc[frame["boundary_x"].notna(),
                                         ["boundary_region", "boundary_x", "boundary_y"]].rename(
                columns=lambda k: k.removeprefix("boundary_")).to_dict("records")
        bound.append(spec)
    if "arrow_from" in fields:
        if not {"category", "arrow_to"} <= fields.keys():
            return "missing arrow base or endpoint"
        labels = set(frame[fields["category"]].dropna())
        if any(not set(frame[fields[k]].dropna()) <= labels for k in ("arrow_from", "arrow_to")):
            return "an arrow endpoint is absent from the base chart"
    if slots:
        options["parts"] = bound
    else:
        options["base"] = bound[0]
    for key in list(fields):
        if not contract.field(key):
            del fields[key]
    return ""


def _model_axes(kind, lead, frame, options, formulas):
    """Use the fitted model's scale and score, independent of its lead fact's unit."""
    params = lead.params
    decimals = lead.value.display_decimals
    output = params.get("output", lead.measure).replace("_", " ")
    options["value_unit"] = ""
    options.pop("value_decimals", None)
    if kind == "prediction":
        options.update(x_label=f"Actual {output}", y_label=f"Predicted {output}")
    elif kind == "cv":
        options["value_axis_label"] = f"{params['metric']} on the same validation folds"
    elif kind == "global":
        options["value_axis_label"] = f"Mean absolute SHAP contribution to {output}"
    elif kind == "waterfall":
        options.update(value_unit=output, value_decimals=decimals)
    elif kind == "dependence":
        options.update(x_label=params["feature"].replace("_", " "), y_label=f"SHAP contribution to {output}",
                       display_names={"interaction_value": params["interaction"].replace("_", " ")})
    elif kind in ("permutation", "summary"):
        if kind == "permutation":
            param = "heldout_metric"
            delta = {"RMSE": "Increase in RMSE", "Accuracy": "Loss of accuracy"}[params["metric"]]
            label = f"{delta} after shuffling   |   Original {params['metric']}"
        else:
            param = "base_value"
            label = f"SHAP contribution to {output}   |   Base prediction"
        frame[param] = params[param]
        formulas[param] = (f"{lead.id} parameter {param}", "")
        options["value_axis_label"] = f"{label} {params[param]:,.{decimals}f}"


def interval_name(language, level, kind="confidence"):
    """What an interval is, in the words the slides use: "95% CI"."""
    return f"{100 * level:g}% {read_registry_yaml('story', language + '.yaml')['intervals'][kind]}"


def _interval_legend(language, level, kind, adjustment=None):
    """The same in a legend, which has room for the full English words. An adjusted interval names its procedure."""
    if language == "en":
        return f"{100 * level:g}% " + (f"simultaneous {adjustment} interval" if adjustment else f"{kind} interval")
    return interval_name(language, level, kind) + (f" ({adjustment})" if adjustment else "")


def _slopes_only(frame, fields, options, language):
    """Leave the intercept of a regression out of the picture: it is a level, and its scale flattens the changes per step
    beside it. Its row stays in the sheet with all its numbers, without a bound to draw. A slope over time is named by its
    step in the report language."""
    terms = frame[fields["category"]].astype(str)
    level = terms.eq("(intercept)")                                 # analysis.methods.timeseries._coefficient_output
    if not level.any() or level.all():
        return
    frame["drawn_low"] = frame[fields["lower"]].where(~level)
    fields["lower"] = "drawn_low"
    steps = read_registry_yaml("story", language + ".yaml")["grains"]
    names = {term: f"1{steps[step]}" for term in terms[~level]
             if (step := term.removeprefix("one ")) != term and steps.get(step, step) != step}
    if names:
        options["display_names"] = {**names, **options.get("display_names", {})}


def _name_slope_axis(frame, fields, options, lead, inputs):
    """The only estimate drawn is the change of the measure per step of time: the axis names the measure and the step."""
    terms = frame.loc[frame[fields["lower"]].notna(), fields["category"]].astype(str)
    steps = read_registry_yaml("story", inputs.language + ".yaml")["grains"]
    step = terms.iloc[0].removeprefix("one ") if len(terms) == 1 and terms.iloc[0].startswith("one ") else None
    if step not in steps or not lead.measure or lead.type != "F08":
        return
    from ..story.wording import counting_unit
    name, unit = _reader_name(lead.measure, inputs.labels, inputs.language)
    # A change of a count is read in what is counted ("건" of "배송 건수"). The facts get that unit after the charts are planned.
    unit = lead.value.unit or difference_unit(unit) or counting_unit(name, inputs.language)
    title = load_text(inputs.language)["chart_labels"]["change_per_step"].format(name=name, step=steps[step])
    options.setdefault("value_axis_label", with_unit(title, unit))
    options["value_unit"] = options.get("value_unit") or unit


def _method_level(frame, formulas):
    """The level at which every method computes its intervals, put on the sheet with its origin."""
    level = float(load_method_registry().limits.get("confidence_level"))
    frame["interval_level"] = level
    formulas["interval_level"] = ("method setting confidence_level", "")
    return level


def _comparisons(facts):
    """[(baseline, the groups set against it in order of the facts)] for every comparison the facts state."""
    arms = {}
    for fact in facts:
        baseline = fact.params.get("baseline")
        if isinstance(baseline, str) and fact.breakdown:
            others = arms.setdefault((fact.breakdown, baseline), [])
            others.extend(f.value for f in fact.focus
                          if f.field == fact.breakdown and f.value != baseline and f.value not in others)
    return [(baseline, others) for (_field, baseline), others in arms.items()]


def _compared_columns(fields, table, comparisons, most):
    """(column, names shown, baseline, others) for each column of a chart that shows the groups of one comparison.
    `most` is how many groups beside the baseline can be told apart by color."""
    for role in ("series", "group", "color", "category"):
        column = fields.get(role)
        if column not in table or pd.api.types.is_numeric_dtype(table[column]):
            continue
        shown = {str(name) for name in table[column].dropna()}
        for baseline, others in comparisons:
            if len(shown) >= 2 and shown <= {baseline, *others} and len(others) <= most:
                yield column, shown, baseline, others
                break


def group_colors(figures, facts, theme="default"):
    """{column: {group: color}}: the color each compared group keeps in every chart of the deck.

    The facts name the baseline of a comparison and the group set against it. With two groups the baseline
    takes the quiet text color and the other the accent; further groups take the palette in the methods' order.
    """
    colors = load_theme(theme)["colors"]
    comparisons, found = _comparisons(facts), {}
    for figure in figures:
        for column, _shown, baseline, others in _compared_columns(figure.spec.fields, figure.table, comparisons,
                                                                  len(colors["categorical"])):
            palette = dict(zip(others, [colors["accent"]] + [c for c in colors["categorical"] if c != colors["accent"]]))
            for name, color in {baseline: colors["text_secondary"], **palette}.items():
                found.setdefault(column, {}).setdefault(name, color)
    return found


def emphasised_groups(targets, fields, table, facts, theme="default"):
    """The items to emphasise, with the baseline of a two-group comparison replaced by the group set against it.

    `group_colors` gives that group the accent and the baseline the quiet color. A title fact can still be about the
    baseline alone (its rate, say); weight and line width would then mark one group and color the other.
    With several groups set against the baseline no single one takes its place, so the targets stay as they are.
    """
    most = len(load_theme(theme)["colors"]["categorical"])
    for _column, shown, baseline, others in _compared_columns(fields, table, _comparisons(facts), most):
        against = [name for name in others if name in shown]
        if baseline in shown and len(against) == 1:
            targets = list(dict.fromkeys(against[0] if name == baseline else name for name in targets))
    return targets


def _reader_name(column, labels, language):
    """(name, unit) of a data column: the author's label, else the engine's word for it, else the column name in words."""
    name, unit = name_and_unit(column, labels.get(column, ""))
    if column not in labels:
        name = load_text(language).get("chart_labels", {}).get(name.casefold().replace(" ", "_"), name)
    return name, unit


def _as_stated(name, lead, frame, language):
    """The measure with the statistic each point of a series is ("median wait"), where the title is about a median, a lowest
    or a highest value. The points of a distribution are single rows and keep the bare name."""
    words = read_registry_yaml("story", language + ".yaml")
    form = words["statistics"].get(lead.params.get("statistic")) if "period" in frame else None
    return form.format(label=name) if form and not re.search(words["names"]["self_described"], name, re.I) else name


def _in_points(fact, measure):
    """Does the fact state a change of the measure itself in percentage points? Then the levels it changed between are
    percentages. A change in the share one category holds of an amount says nothing about the amount."""
    return fact.measure == measure and fact.type in ("F02", "F08", "F09") and fact.value.unit == "pp" and not fact.breakdown


def _author_labels(name, frame, fields, options, lead, inputs, meta):
    """Put the names the author gave to columns on the chart. Sheet keys stay as they are."""
    labels = inputs.labels
    states = {role: column for column, role in inputs.column_roles.items()}
    shown = {}
    for target, role in meta.get("state_labels", {}).items():
        if label := labels.get(states.get(role)):
            if target in ("x_label", "y_label"):
                options[target] = label
            else:
                shown[target] = label
    given = {column: labels[column] for column in frame.columns if column in labels}
    if name in ("kpi_tiles", "composite_layout") and lead.measure and fields.get("value") and fields["value"] not in given:
        # A tile is named by its column, and the summary table of a method calls every number "value".
        words = load_text(inputs.language).get("chart_labels", {})
        measure, _ = _reader_name(lead.measure, labels, inputs.language)
        if lead.type in ("F02", "F03"):
            measure = words.get("difference_in", "Difference in {name}").format(name=measure)
        of = ", ".join(dict.fromkeys(f.value for f in [*lead.focus, *lead.subspace]))
        given[fields["value"]] = measure + (f" — {of}" if of else "")
    options_names = {**options.get("display_names", {}), **shown, **given}
    if options_names:
        options["display_names"] = options_names


def _localize_labels(language, name, frame, fields, options, lead, value_is_measure=False, author=None):
    """Translate display text only. Sheet keys, category identities and units remain unchanged."""
    author = author or {}
    wording = load_text(language)
    # Wording with a gap to fill is no name: "Difference in minutes" would be read as "Difference in {name}" with the unit minutes.
    labels = {key: text for key, text in (wording.get("chart_labels") or {}).items() if "{" not in str(text)}
    if not labels:
        return
    by_words = {column.replace("_", " "): label for column, label in author.items()}

    def translated(text):
        if text in author or text in by_words:
            return author.get(text) or by_words[text]
        key = text.casefold().replace(" ", "_")
        if key in labels:
            return labels[key]
        base, unit = name_and_unit(key)
        return with_unit(labels[base.replace(" ", "_")], unit) if base.replace(" ", "_") in labels else text

    gap_unit = ""
    parts = [s.replace("_", " ") for s in str(lead.params.get("series") or "").split(" minus ")]
    if value_is_measure and lead.measure:
        measure, unit = _reader_name(lead.measure, author, language)
        parts = [with_unit(_as_stated(measure, lead, frame, language), unit if unit == lead.value.unit else "")]
    if name == "pareto":
        # The bars are amounts of the measure, or gaps to its reference when the method measured the gaps.
        side = lead.params.get("gap_side")
        if side:
            parts, gap_unit = [f"gap {side} reference"], _reader_name(lead.measure, author, language)[1]
        else:
            parts = [(lead.measure or "").replace("_", " ")]
    if parts != [""] and "value" in (fields.get("y"), fields.get("value")):
        options["display_names"] = {"value": with_unit(" − ".join(map(translated, parts)), gap_unit), **options.get("display_names", {})}
    names = list(frame.columns)
    if "series" in fields:
        names.extend(frame[fields["series"]].dropna().unique())
    if name == "waterfall":
        # The endpoints are column names embedded in the category data.
        categories = frame[fields["category"]].dropna()
        if not categories.empty:
            names.extend(categories.iloc[[0, -1]])
    display = {s: label for s in names if isinstance(s, str) and (label := translated(s)) != s}
    display.update({key: translated(value) for key, value in options.get("display_names", {}).items()})
    if display:
        options["display_names"] = display
    for option in ("x_label", "y_label", "value_axis_label"):
        if options.get(option):
            options[option] = translated(options[option])
    if "chart_words" in wording:
        options["words"] = {**wording["chart_words"], **options.get("words", {})}


def _counts_behind_a_rate(name, frame, fields, options, lead, inputs, formulas):
    """A percentage of a yes/no outcome says how many of how many, and an axis of such percentages says of what."""
    if name == "interval_plot":
        estimate = fields.get("estimate")
        if estimate is None or not {"events", "n"} <= set(frame.columns):
            return
        found = f"{lead.id} table"
    elif name == "bar":
        estimate = fields.get("value")
        if lead.params.get("unpaired_repeat") and "n" in frame and "n" not in fields:
            # Each group of repeated units states its own size: their sum is no sample.
            fields["n"], formulas["n"] = "n", (f"{lead.id} table, all rows", "count")
        if (lead.aggregation != "rate" or not {"events", "n"} <= set(frame.columns) or {"share", "amount"} & fields.keys()
                or not pd.api.types.is_numeric_dtype(frame[estimate])):
            return
        found = f"{lead.id} table"
    elif name in ("kpi_tiles", "composite_layout"):
        estimate = fields.get("value")
        if estimate is None or len(frame) != 1 or lead.aggregation != "rate" or not lead.value.n or lead.params.get("events") is None:
            return
        found = lead.id
    else:
        return
    per_row = name in ("interval_plot", "bar")
    events = frame["events"] if per_row else pd.Series([lead.params["events"]], index=frame.index)
    total = frame["n"] if per_row else pd.Series([lead.value.n], index=frame.index)
    if not np.allclose((100 * events / total).astype(float), frame[estimate].astype(float)):
        return                                          # the numbers are not the share these counts give
    frame["events"], frame["n"] = events, total
    fields.update({"amount" if name == "bar" else "events": "events", "n": "n"})      # a bar prints "62.5% (150)", n below
    formulas.update(events=(f"{found}, rows with the outcome", "count"), n=(f"{found}, all rows", "count"))
    if per_row:
        options["value_unit"] = options.get("value_unit") or "%"
        options.setdefault("value_decimals", load_method_registry().limits.get("display.decimals")["percent"])
        if lead.measure:
            options.setdefault("value_axis_label", with_unit(_reader_name(lead.measure, inputs.labels, inputs.language)[0], "%"))


def _switch_line(frame, fields, options):
    """Mark where the second stretch of the time axis begins, or the period between the two that holds the date itself."""
    named = frame[fields["series"]].dropna()
    if named.nunique() != 2:
        return
    start = named.index[named.ne(named.iloc[0])][0]
    between = frame.loc[named.index[named.eq(named.iloc[0])][-1]:start].iloc[1:]
    # The stretch label begins with the name of its first period. A period between the two is named in the same form.
    label, at = str(named[start]).split(" ")[0], between[fields["x"]].iloc[0]
    if len(between) > 1:
        label = f"{at:%Y-%m-%d}" if "/" in label else str(pd.Period(at, freq=pd.Period(label).freq))      # a week is its days
    options["x_reference_lines"] = [{"value": at, "label": label}]


def _summary_beside_groups(frame, fields, options, lead, inputs):
    """Boxes show spread and median only. The mean the title compares, the median and the size stand beside each group."""
    group, value = fields["group"], fields["value"]
    measure, unit = _reader_name(lead.measure, inputs.labels, inputs.language)
    decimals = options.setdefault("value_decimals", lead.value.display_decimals)
    options["value_unit"] = options.get("value_unit") or lead.value.unit or unit
    options.setdefault("value_axis_label", with_unit(measure, unit or lead.value.unit))
    options["orientation"] = "h"
    words = load_text(inputs.language).get("chart_labels", {})
    texts = {}
    for name, values in frame.groupby(group, sort=False, observed=True)[value]:
        texts[name] = (f"{name}\n{words.get('mean', 'Mean')} {values.mean():,.{decimals}f}\n"
                       f"{words.get('median', 'Median')} {values.median():,.{decimals}f}\nn = {values.count():,}")
    frame["group_label"] = frame[group].map(texts)
    fields["group"] = "group_label"
    frame.attrs["summarized_group"] = group


def _statistic_among_points(frame, fields, options, lead, inputs):
    """Single observations do not show the statistic the title compares. Mark the median or mean of each group."""
    group, statistic = fields.get("group"), lead.aggregation
    if (statistic not in ("median", "mean") or not group or lead.breakdown != group or lead.subspace
            or fields["value"] != lead.measure or options.get("summary", "none") != "none"):
        return
    options["summary"] = statistic
    # The groups are compared by the marked value. Ordered categories (arrangement rule AR-1) keep their places.
    options.setdefault("sort", "desc" if natural_order(frame[group].dropna(), inputs.state_order) is None else "none")
    options.setdefault("value_decimals", lead.value.display_decimals)
    if word := load_text(inputs.language).get("chart_labels", {}).get(statistic):
        options["words"] = {statistic: word, **options.get("words", {})}


def _flow_grid(frame, fields, options, inputs, size):
    """Say which side of a grid of flows sends and which receives, and put what each place sent, received and gained on
    the sheet, so that every printed number can be looked up. Returns why the names do not fit the slot, else ""."""
    options.update(x_label=_reader_name(fields["column"], inputs.labels, inputs.language)[0],
                   y_label=_reader_name(fields["row"], inputs.labels, inputs.language)[0])
    from ..draw.extended_flow import _xf_drawing_values
    roles = {"source_total": "total", "target_total": "column_total", "target_net": "net"}
    for column, values, _formula, _unit in list(_xf_drawing_values("heatmap", fields, frame, options)):
        role = roles[column]
        while column in frame:
            column += "_drawn"
        frame[column], fields[role] = values, column
    return _flow_names_fit(frame, fields, options, inputs, size) if size else ""


def _flow_names_fit(frame, fields, options, inputs, size):
    """Every place needs its name at both ends of a flow, so none is left out of the picture (draw/relation.py, flow_totals).
    Do they stand clear of each other at the smallest chart font: one line per row, and a column as wide as its name on up
    to three lines? Returns the reason when they do not."""
    from ..draw.relation import RL_GAP_PX, _rl_fold
    from ..render.style import make_style
    from ..render.textfit import text_width_px
    style = make_style("default", inputs.language, size.width, size.height)
    font = style["font_size_min_pt"]
    line = font * 96 / 72                                           # 96 slide pixels per inch
    words = load_text(inputs.language).get("chart_words", {})
    names = options.get("display_names", {})
    places = [str(names.get(name, name)) for name in dict.fromkeys([*frame[fields["row"]].dropna(), *frame[fields["column"]].dropna()])]
    under = [words.get(word, "") for role, word in (("column_total", "flow_received"), ("net", "flow_net")) if role in fields]

    def width(text, points=font):
        return max(text_width_px(part, tuple(style["fonts"]), points) for part in text.split("\n"))

    rows = len(places) + (len(under) + 0.3 if under else 0)         # the spacing of draw_heatmap
    columns = len(places) + (1.3 if "total" in fields else 0)
    beside = max(width(name, style["font_size_pt"]) for name in [*places, *under])         # row names keep the larger size if they can
    room = (size.width - beside - 6 * line) / columns               # 6 lines: the color key
    lines = next((n for n in (1, 2, 3) if all(width(_rl_fold(name, n)) + RL_GAP_PX <= room for name in places)), None)
    if lines is None:
        return f"the names of {len(places)} places do not fit side by side in {size.width} px, not even on three lines"
    height = size.height - (lines + 1) * 1.2 * line - 3 * RL_GAP_PX                 # the names and the heading over them
    if height < rows * line:
        return f"the names of {len(places)} places need {rows * line:.0f} px at {font:g} pt, one line per row, and {height:.0f} px are left"
    return ""


def _count_and_share(frame, fields, options, lead, transform, formulas):
    """A bar for a count of rows also states its share of all rows, and a bar for such a share states the count. A bar for
    the share of a sum states the amount.

    Only where the bars are the parts of one whole: one row per category of a count or an amount that adds up.
    """
    value = fields.get("value")
    summed = lead.aggregation == "sum" and transform == "share"
    if (not (summed or lead.aggregation == "count") or options.get("transform") or {"target", "lower", "color", "category2"} & fields.keys()
            or frame[fields["category"]].duplicated().any()):
        return
    raw = value.removesuffix("_share") if transform == "share" else value
    if raw not in frame or (transform == "share") != (raw != value) or transform not in ("raw", "share"):
        return
    counts = frame[raw].astype(float)
    if counts.isna().any() or (counts < 0).any() or len(counts) < 2 or counts.sum() <= 0:
        return
    if not summed and (counts % 1).any():
        return
    if summed and not np.allclose(frame[value].astype(float), 100 * counts / counts.sum()):
        return                                          # these amounts are not what the shares were taken of
    if transform == "share":
        fields["amount"] = raw
        return
    share = "share_pct" if "share_pct" in frame else "share_of_all_pct"
    computed = 100 * counts / counts.sum()
    if share in frame and not np.allclose(frame[share].astype(float), computed):
        return                                          # the table's own shares are of another whole
    if share not in frame:
        frame[share] = computed
        formulas[share] = (f"100 * {raw} / sum({raw})", "%")
    fields["share"] = share


def drawing_inputs(panel, contract, frame, fields, options, meta, facts, inputs, rules, transform, semantic,
                   *, boundary=None, size=None):
    """Return an unmet precondition or an empty string. Never infer units from equal numbers."""
    config = rules.handover
    lead = facts[0]
    targets = {t.kind: t.value for t in inputs.targets if t.measure == lead.measure}
    formulas = frame.attrs["drawing_formulas"] = {}
    options.update(meta.get("plot", {}))
    if lead.params.get("detector") == "mix_shift" and "sort" in options:
        # The window labels represent successive periods, already in chronological order.
        options["sort"] = "none"
        options.pop("sort_by", None)
    if contract.name == "control_chart":
        # A run count can coincide with a subgroup mean. It does not set measurement precision.
        precisions = [f.value.display_decimals for f in facts
                      if (f.value.ci_kind or f.params.get("interval_kind")) == "control_limit"]
        options.pop("value_decimals", None)
        if precisions:
            options["value_decimals"] = max(precisions)
    if "model_plot" in meta:
        _model_axes(meta["model_plot"], lead, frame, options, formulas)
    # The analysis owns these reductions. Keep its quantiles, bin assignments and fits.
    if "contrast" in meta:
        column = meta["contrast"]
        if frame[column].notna().any():
            first, second = frame[fields["series"]].unique()
            fields["text"] = column
            options["direct_labels"] = True
            options["display_names"] = {column: f"{second} minus {first}"}
    if "reference_series_param" in meta:
        options["reference_series"] = [lead.params[meta["reference_series_param"]]]
    for param in meta.get("label_params", []):
        frame[param] = lead.params[param]
        formulas[param] = (f"{lead.id} parameter {param}", "")
    for axis, template in meta.get("parameter_labels", {}).items():
        options[axis] = template.format(**lead.params)
    if "embedding_params" in meta:
        for param in meta["embedding_params"]:
            frame[param] = lead.params[param]
            formulas[param] = (f"{lead.id} parameter {param}", "")
        options["x_label"] = (f"t-SNE   |   Perplexity {lead.params['perplexity']:.4g}   |   "
                              f"Neighbors {lead.params['n_neighbors']}   |   Seed {lead.params['seed']}")
    if contract.name == "density" and "bandwidth" in lead.params:
        options["bandwidth"] = frame["bandwidth"] = lead.params["bandwidth"]
        formulas["bandwidth"] = (f"{lead.id} parameter bandwidth", "")
    if "funnel_bounds" in meta:
        fields["lower2"], fields["upper2"] = meta["funnel_bounds"]
        options["limit_levels"] = lead.params["levels"]
    if "outliers" in meta:
        options["emphasis"] = frame.loc[frame[meta["outliers"]], fields["label"]].tolist()
    if "fitted_band" in meta:
        fields["fit"], fields["lower"], fields["upper"] = meta["fitted_band"]
        frame["interval_level"] = lead.params["interval_level"]
        formulas["interval_level"] = (f"{lead.id} parameter interval_level", "")
        options["band_label"] = f"{100 * lead.params['interval_level']:g}% confidence band for mean bias"
    # Selection has already consumed its own transforms. Top-N folding is
    # local to this handover and the renderer needs its flag for the last bar.
    step = options.get("transform")
    if step and step not in rules.item_transforms:
        if meta.get("precomputed") != step:
            return f"requires a precomputed {step} table"
        options.pop("transform")
    if step == "absolute_value":
        options["value_axis_label"] = f"Absolute standardized effect (alpha = {lead.params['alpha']:g})"
    elif step == "quantiles":
        dots = frame[fields["value"]].dropna()
        frame["dot_count"], frame["dot_probability_pct"] = len(dots), 100 / len(dots)
        formulas["dot_count"] = ("count of posterior quantiles", "count")
        formulas["dot_probability_pct"] = ("100 / dot_count", "%")
        # Square-root histogram rule, with zero on an edge to preserve the sign of each dot.
        options["bin_width"] = float(np.diff(np.histogram_bin_edges(dots, bins="sqrt"))[0])
        options["value_axis_label"] = (f"Posterior difference (pp)   |   {len(dots)} dots, "
                                       f"{100 / len(dots):g}% each   |   Chance to win {frame.win_pct.iat[0]:.1f}%")
    elif step == "bin_means":
        options["y_label"] = f"Mean {lead.measure}"
        if "slope" in meta:
            fields["slope"] = meta["slope"]
            frame["bandwidth"] = lead.params["bandwidth"]
            formulas["bandwidth"] = (f"{lead.id} parameter bandwidth", "")
            options["x_label"] = f"Running variable (local linear fit, bandwidth {lead.params['bandwidth']:g})"
    if meta.get("common_support"):
        scores = frame.groupby(fields["group"], observed=True)[fields["value"]]
        low, high = scores.min().max(), scores.max().min()
        if low <= high:
            frame["support_low"], frame["support_high"] = low, high
            formulas["support_low"] = ("maximum of the within-arm minimum propensities", "")
            formulas["support_high"] = ("minimum of the within-arm maximum propensities", "")
            options["x_reference_lines"] = ["support_low", "support_high"] if low < high else ["support_low"]
        else:
            options["x_label"] += " (no common support)"
    if "psi_contribution" in frame and contract.name == "histogram":
        frame["contribution_note"] = frame.psi_contribution.map("{:.3f}".format)
        fields["note"] = "contribution_note"
        frame["window_label"] = frame[fields["group"]].astype(str) + " (n = " + frame["n"].astype(str) + ")"
        fields["group"] = "window_label"
    if "metric" in lead.params and contract.name == "line_band":
        options["y_label"] = lead.params["metric"].replace("_", " ") + " (mean ± SD)"
    if "variance_axes" in meta:
        for axis, param in zip(("x", "y"), meta["variance_axes"]):
            frame[param] = lead.params[param]
            formulas[param] = (f"{lead.id} parameter {param}", "%")
            options[f"{axis}_label"] = f"{fields[axis].upper()} ({lead.params[param]:.2f}%)"
    if "chosen_threshold" in lead.params and contract.name == "heatmap":
        threshold, rate = lead.params["chosen_threshold"], lead.params["base_rate"]
        frame["threshold"], frame["prevalence_pct"] = threshold, 100 * rate
        formulas["threshold"] = (f"{lead.id} parameter chosen_threshold", "")
        formulas["prevalence_pct"] = (f"100 * {lead.id} parameter base_rate", "%")
        options["x_label"] = f"Predicted at {threshold:g}   |   Positive rate {100 * rate:.1f}%"
    if step == "top_n_other":
        limit = config["max_bars"]
        category, value = fields["category"], fields["value"]
        ranked = frame.dropna(subset=[category, value]).sort_values(value, ascending=False, kind="stable")
        if len(ranked) > limit:
            tail = ranked.iloc[limit - 1:]
            frame["top_category"] = pd.Series([*ranked[category].iloc[:limit - 1], f"Others ({len(tail)})"])
            frame["top_value"] = pd.Series([*ranked[value].iloc[:limit - 1], tail[value].sum()])
            frame["other_count"] = pd.Series({limit - 1: len(tail)})
            formulas["other_count"] = (f"count of nonmissing {category}, {value} pairs after rank {limit - 1}", "count")
            formulas["top_value"] = (f"first {limit - 1} descending {value} values, then sum of remaining {value}",
                                     options.get("value_unit", ""))
            fields.update(category="top_category", value="top_value")
        else:
            options.pop("transform")
    if step in ("boxcox_profile", "ppcc_profile") and "y" in fields:
        if "maximum" in options.get("mark_points", []) and "maximum" not in frame:
            frame["maximum"] = frame.index == frame[fields["y"]].idxmax()
        if "profile_axis" in meta:
            options.update(x_label=meta["profile_axis"], y_label="Probability plot correlation")
    if step == "mean_difference" and {"x", "y"} <= fields.keys():
        refs = ["agreement_limits"]
        if lead.params.get("agreement_limit") is not None:
            refs.extend(["acceptable_low", "acceptable_high"])
        paired = next((f.params["paired_measurement"] for f in facts if f.params.get("paired_measurement")), None)
        if paired is None:
            return "missing the second column of the pair"
        words = load_text(inputs.language).get("chart_labels", {})
        (first, unit), (second, second_unit) = (_reader_name(c, inputs.labels, inputs.language) for c in (lead.measure, paired))
        unit = unit or second_unit
        between = " minus " if inputs.language == "en" else " − "
        spread = frame[fields["y"]].dropna().astype(float)
        options.update(reference_lines=refs, value_unit=unit,
                       x_label=with_unit(words.get("mean_of_paired_readings", "Mean of paired readings"), unit),
                       y_label=with_unit(first + between + second, unit),
                       # Every line states the mean difference or a limit built on it: no digit beyond its standard error.
                       value_decimals=uncertainty_decimals(spread.std(ddof=1) / np.sqrt(len(spread)), max(
                           f.value.display_decimals for f in facts if f.value.unit == lead.value.unit)))
    if "design_targets" in meta:
        response = fields["y"]
        target = meta["design_targets"][response]
        label = "Power" if response == "power" else "Minimum detectable difference"
        options.pop("value_decimals", None)
        options.update(reference_lines=[target], x_reference_lines=["design_n"], y_label=label,
                       value_unit="" if response == "power" else lead.value.unit,
                       x_label=f"Sample size per arm   |   two-sided alpha {lead.params['alpha']:g}"
                               f"   |   target power {lead.params['target_power']:g}"
                               f"   |   planned difference {lead.params['planned_effect']:g}")
        frame["design"] = frame[fields["x"]].eq(frame["design_n"])
        options["mark_points"] = ["design"]
    if "class_order" in meta:
        options.update(class_order=meta["class_order"],
                       x_label=f"{lead.params['adjustment']} adjusted comparisons at alpha {lead.params['alpha']:g}")
    if "equivalence_margins" in meta.get("lines", {}):
        options.update(orientation="h", value_axis_label=f"Pre-specified margins   |   {frame.verdict.iat[0]}")
    if options.get("fill_between") == "by_sign" and "y2" not in fields:
        if "series" not in fields or frame[fields["series"]].nunique() != 2:
            return "a shaded difference requires two comparable series"
    for key, value in meta.get("guide_values", {}).items():
        frame[key] = value
    if options.get("stats_box") and "statistics" in meta:
        lines = []
        for fact in facts:
            label = fact.id.rsplit(".", 1)[-1]
            if label in meta["statistics"]:
                lines.append(f"{label.upper()} {fact.value.number:.{fact.value.display_decimals}f}")
        if not lines:
            return "missing statistics for the summary box"
        ordered = frame.sort_values(fields["value"], ignore_index=True)
        frame[ordered.columns] = ordered
        frame["note"] = pd.Series(lines, dtype="string")
        fields["note"] = "note"
    if "overall" in meta:
        fields["overall"] = meta["overall"]
        fields["section"] = meta["section"]
    if "favourable" in meta:
        fields["favourable"] = meta["favourable"]
    if contract.name == "sankey" and options.get("mode") == "alluvial":
        if "direction" in meta:
            fields["direction"] = meta["direction"]
        if "stage_order_param" in meta:
            options["stage_order"] = lead.params[meta["stage_order_param"]]
    if "series" in meta:
        fields["series"] = meta["series"]
        options["forecast_divider"] = False
    if "context" in meta:
        fields["context"] = meta["context"]
        words = load_text(inputs.language).get("chart_labels") or {}
        options["display_names"] = {meta["context"]: words.get("observed", "Observed"), **options.get("display_names", {})}
    if meta.get("y_is_measure") and lead.measure:
        options["y_label"] = _as_stated(_reader_name(lead.measure, inputs.labels, inputs.language)[0], lead, frame, inputs.language)
    if "history" in meta:
        name = fields["y"]
        joined = name + "_with_history"
        frame[joined] = frame[name].fillna(frame[meta["history"]])
        fields["y"] = joined
        fields["lower2"], fields["upper2"] = meta["bounds"]
    band = meta.get("band_meaning")
    if band and contract.name == "line_band":
        options["band_labels"] = [interval_name(inputs.language, _method_level(frame, formulas)) if band == "confidence"
                                  else load_text(inputs.language)["interval_labels"][band]]
        if "series" in fields:         # the bands of all lines mean the same: the first one says so
            options["band_labels"] += [""] * (frame[fields["series"]].nunique() - 1)
    if contract.name == "scatter" and meta.get("relation") and lead.measure:
        options.update(band=band, band_label=interval_name(inputs.language, _method_level(frame, formulas)),
                       x_label=lead.params["x_label"], y_label=with_unit(*_reader_name(lead.measure, inputs.labels, inputs.language)))
        frame["fit_label"] = f"r = {lead.value.number:.{lead.value.display_decimals}f}, n = {lead.value.n:,}"
        fields["fit_label"] = "fit_label"
    if contract.name == "km_curve" and options.get("band") == "confidence" and "ci_level" not in frame:
        frame["ci_level"] = _method_level(frame, formulas)
    if meta.get("interval_band"):
        level = lead.value.ci_level
        frame["interval_level"] = level
        formulas["interval_level"] = (f"{lead.id} interval level", "")
        options["band_labels"] = [f"{level:.0%} {lead.value.ci_kind} band"]
    if "overall_row" in contract.options and "lower" in fields:
        interval = next((f.value for f in facts if f.value.ci_level is not None), None)
        if interval:
            frame["interval_level"] = interval.ci_level
            frame["interval_label"] = _interval_legend(inputs.language, interval.ci_level, interval.ci_kind)
            if options.get("graded") and "inner_level" in lead.params:
                fields["lower2"], fields["upper2"] = meta["bounds"]
                frame["inner_level"] = lead.params["inner_level"]
                formulas["inner_level"] = (f"{lead.id} parameter inner_level", "")
                frame.loc[frame.index[1:], "interval_label"] = _interval_legend(
                    inputs.language, lead.params["inner_level"], interval.ci_kind)
            if meta.get("adjustment"):
                frame["interval_label"] = _interval_legend(inputs.language, interval.ci_level, interval.ci_kind,
                                                           lead.params["adjustment"])
        elif isinstance(lead.params.get("interval_level"), (int, float)):
            level = float(lead.params["interval_level"])
            frame["interval_level"] = level
            formulas["interval_level"] = (f"{lead.id} parameter interval_level", "")
            frame["interval_label"] = _interval_legend(inputs.language, level, "confidence")
        elif options.get("mark") != "bar":
            # The methods name the bounds of an interval ci_low and ci_high. Any other pair is a range of the input.
            frame["interval_label"] = (interval_name(inputs.language, _method_level(frame, formulas))
                                       if fields["lower"] == "ci_low" and fields["upper"] == "ci_high"
                                       else load_text(inputs.language)["interval_labels"]["data_range"])
        if contract.name == "interval_plot":
            _slopes_only(frame, fields, options, inputs.language)
            _name_slope_axis(frame, fields, options, lead, inputs)
        if "interval_label" in frame:
            fields["interval_label"] = "interval_label"
        if fields.get("overall") or options.get("text_columns") or fields.get("section"):
            options["orientation"] = "h"
    if contract.name == "histogram" and meta.get("form") == "difference":      # its lines are read in the unit of the change
        options["value_unit"] = options.get("value_unit") or lead.value.unit
    if contract.name == "interval_plot":
        null = meta.get("null")
        null_column = meta.get("null_column")
        if null is None and null_column in frame and frame[null_column].nunique() == 1:
            null = frame[null_column].dropna().iloc[0]
        if "log_axis_for_ratios" in options or null == 1:
            options["log_axis_for_ratios"] = bool(null == 1)
        if (meta.get("form") == "difference" and lead.type == "F02" and lead.measure and lead.aggregation in (None, "mean")
                and lead.value.unit not in rules.rate_units and fields.get("estimate") == "difference"):
            words = load_text(inputs.language).get("chart_labels", {})
            measure, unit = _reader_name(lead.measure, inputs.labels, inputs.language)
            title = words.get("difference_in", "Difference in {name}").format(name=measure)
            unit = lead.value.unit or unit
            options.setdefault("value_axis_label", with_unit(title, unit))
            options["value_unit"] = options.get("value_unit") or unit
        if options.get("value_decimals") and options.get("value_unit", "") not in rules.rate_units and null != 1:
            # Shares keep the decimals of the display convention. Other estimates print no digit beyond their interval.
            half = (frame[fields["upper"]].astype(float) - frame[fields["lower"]].astype(float)).div(2)
            if half.gt(0).any():
                options["value_decimals"] = uncertainty_decimals(half[half.gt(0)].min(), options["value_decimals"])
        if null == 1:       # the line of no effect comes first: it decides the colors and the decimals
            others = [r for r in options.get("reference_lines") or [] if r != "null_value" and r != 1]
            options["reference_lines"] = ["null_value", *others]
    if contract.name == "interval_plot" and "scale" in frame and frame["scale"].nunique() == 1:
        # The table names its estimate: give the column that name, and the digits of that kind of number.
        kind = frame["scale"].iloc[0]
        wanted = {"hazard_ratio": "ratio", "pp_difference": "points"}.get(kind)
        if wanted:
            options.setdefault("value_decimals", load_method_registry().limits.get("display.decimals")[wanted])
        name = load_text(inputs.language)["chart_labels"][kind]
        if kind == "mean_difference" and lead.measure:      # a difference of means is in the unit of the outcome
            name = with_unit(name, difference_unit(_reader_name(lead.measure, inputs.labels, inputs.language)[1]))
        options["display_names"] = {fields["estimate"]: name,
                                    **options.get("display_names", {})}
    if options.get("fit") == "linear" and "fits" in meta:
        fields["fit"] = meta["fits"][fields["x"]]
    if options.get("smoother") and "smooth" in meta:
        fields["smooth"] = meta["smooth"]
    if "by" in meta:
        options["by"] = meta["by"]
    if "influence_limits" in options.get("reference_lines", []) and "x_guide" in meta:
        options["x_reference_lines"] = [meta["x_guide"]]
    for key in ("reference_lines", "x_reference_lines"):
        if not options.get(key):
            continue
        refs = []
        for token in options[key]:
            col = f"{key}_{len(refs)}"
            unit = options.get("value_unit", "")
            if token in meta.get("reference_params", []):
                value = lead.params.get(token)
                if value is None or not np.isfinite(value):
                    return f"missing reference {token}"
                refs.append({"label": f"{token.replace('_', ' ').capitalize()} {value:.5g}", "value": value})
                formulas[col] = (f"{lead.id} parameter {token}", "")
                continue
            literal = token.get("value") if isinstance(token, dict) else token
            if isinstance(literal, (int, float)):
                if meta.get("guide_source"):
                    formulas[col] = (meta["guide_source"], unit)
                elif transform != "index":  # Index base is recorded with the transformed cells.
                    return f"{key} requires a guide_source for {literal}"
            if not isinstance(token, str) or token in config["symbolic_lines"]:
                refs.append(token)
                continue
            columns = meta.get("lines", {}).get(token)
            if columns:
                for column in columns:
                    if column not in frame or frame[column].nunique() != 1:
                        return f"missing or ambiguous reference {column}"
                    refs.append(column)
                continue
            if token in frame:
                refs.append(token)
                continue
            if token == "uniform" and options.get("bin_width"):
                refs.append(len(frame) * options["bin_width"])
                formulas[col] = ("expected count = number of p-values times uniform bin width", "count")
                continue
            kind = config["references"].get(token)
            if kind in targets:
                refs.append({"label": token.upper(), "value": targets[kind]})
                formulas[col] = (f"input target {kind} for {lead.measure}", unit)
                digits = -Decimal(str(targets[kind])).normalize().as_tuple().exponent
                options["value_decimals"] = max(options.get("value_decimals", 0), digits)
            elif token == "null_value" and "null" in meta:
                refs.append(meta["null"])
                formulas[col] = ("null value from the method table contract", unit)
            elif token == "overall" and meta.get("reference") in lead.params:
                refs.append(lead.params[meta["reference"]])
                formulas[col] = (f"{lead.id} parameter {meta['reference']}", unit)
            elif token == "majority":
                refs.append(frame[fields["value"]].sum() / 2)
                formulas[col] = (f"majority line = sum({fields['value']}) / 2", unit)
            elif kind != "target":
                return f"missing reference {token}"
        options[key] = refs
        for index, ref in enumerate(refs):
            value = ref.get("value") if isinstance(ref, dict) else ref
            if isinstance(value, (float, int)):
                frame[f"{key}_{index}"] = value
    if (contract.name in ("interval_plot", "bar") and isinstance(lead.params.get("goal"), (int, float))
            and lead.type == "F01" and lead.value.unit == "%"):
        # The goal the question states, on the same scale as the shares it is compared with.
        goal = float(lead.params["goal"])
        word = (load_text(inputs.language).get("chart_labels") or {}).get("target", "Goal")
        options["reference_lines"] = [*(options.get("reference_lines") or []), {"label": word, "value": goal}]
        frame["goal_pct"] = goal
        formulas["goal_pct"] = ("goal stated in the question", "%")
    if options.get("shaded_spans") and "flag" in meta:
        x = frame[fields["x"]]
        ordered = x.dropna().drop_duplicates().sort_values()
        spans = []
        if len(ordered) >= 2:
            half = ordered.diff().median() / 2
            for t in ordered[ordered.isin(x[frame[meta["flag"]].fillna(False)])]:
                if spans and t - half <= spans[-1]["end"]:
                    spans[-1]["end"] = t + half
                else:
                    spans.append({"start": t - half, "end": t + half})
        if "span_label" in meta:
            for span in spans:
                span["label"] = lead.params[meta["span_label"]]
        options.pop("spans", None)
        options["shaded_spans"] = bool(spans)
        if spans:
            options["spans"] = spans
    if contract.name == "waterfall" and (unit := options.get("value_unit") or lead.params.get("value_unit")):
        options["value_unit"] = "%" if unit == "pp" else unit           # its first and last bar are levels, only its steps are points
        options.setdefault("value_decimals", lead.value.display_decimals)
    if meta.get("unit_from_measure"):
        options["value_unit"] = meta.get("unit", "")
    if meta.get("value_is_measure") and lead.measure and not options.get("value_unit"):
        # The lead may be a count of periods, which has no unit, while the table holds amounts of the measure.
        options["value_unit"] = _reader_name(lead.measure, inputs.labels, inputs.language)[1]
    followed = lead.params.get("series")            # a scan over time: the table holds the levels the lead's change is about
    if ((meta.get("value_is_measure") or followed) and lead.measure and not options.get("value_unit")
            and any(_in_points(fact, lead.measure) for fact in [lead, *facts])):
        options["value_unit"] = "pp" if " minus " in str(followed) else "%"
        options.setdefault("value_decimals", load_method_registry().limits.get("display.decimals")["percent"])
    if "percent_difference_to_reference" in frame.attrs:
        options["value_unit"] = "%"
        options["transform"] = "percent_difference_to_reference"  # print the sign on positive pins
        if "favourable" not in fields:
            difference = frame[fields["value"]] * np.sign(frame[frame.attrs["percent_difference_to_reference"]])
            column = "favourable"
            while column in frame:
                column += "_derived"
            frame[column] = difference <= 0 if lead.measure in inputs.lower_is_better else difference >= 0
            fields["favourable"] = column
    elif transform == "share":
        options["value_unit"] = "%"
    elif transform in ("rank", "index"):
        options["value_unit"] = ""
    elif transform == "cumulative":
        source = next((c for c in frame if fields.get("y", "").startswith(c + "_cumulative")), None)
        options["value_unit"] = meta.get("unit", frame.attrs.get("units", {}).get(source, ""))
    if contract.name == "histogram" and "count" in semantic:
        fields["count"] = semantic["count"]
    if contract.name == "funnel" and "rate" not in fields:
        values = frame[fields["value"]].astype(float)
        previous = values.shift()
        rate = "conversion"
        while rate in frame:
            rate += "_derived"
        frame[rate] = 100 * values / previous.where(previous.ne(0))
        fields["rate"] = rate
    for option, required in (("quadrant_lines", ("x_split", "y_split")), ("operators", ("operator",))):
        if options.get(option):
            for key in required:
                if key not in semantic:
                    return f"missing field {key}"
                fields[key] = semantic[key]
    if contract.name == "small_multiples":
        if options.get("by") == "position_in_cycle" and "time" in fields and "panel" not in fields:
            from ..profile.timeaxis import describe_time
            dates = frame[fields["time"]]
            grain = describe_time(dates).grain
            if grain == "day":
                frame["weekday"] = dates.dt.day_name().str[:3]
                fields["panel"] = "weekday"
            elif grain == "quarter":
                frame["quarter"] = "Q" + dates.dt.quarter.astype(str)
                fields["panel"] = "quarter"
        aliases = {"draw": "panel", "topic": "panel", "term": "category", "weight": "y", "value": "y"}
        if options.get("panel") == "violin":
            aliases.update(gene="panel", group="category")
        for key in list(fields):
            role = key.rstrip("0123456789")
            if role in aliases:
                target = aliases[role] + key[len(role):]
                if target in fields and fields[target] != fields[key]:
                    return f"conflicting small_multiples fields for {target}"
                fields[target] = fields.pop(key)
    if contract.name == "sparkline_table" and options.get("columns"):
        for entry in options["columns"]:
            key = entry.removesuffix("_bar").removesuffix("_pin")
            if key in semantic:
                fields[key] = semantic[key]
            if key not in fields:
                return f"missing table field {key}"
    if contract.name == "waffle" and options.get("layout") == "grid":
        if frame[fields["value"]].sum() > 100 + 1e-6:  # draw.parts.draw_waffle
            return "a grid needs percentages of a single whole"
    if options.get("source") == "gridded_values":
        grid = frame[[fields[k] for k in ("latitude", "longitude", "value")]].dropna()
        counts = grid.iloc[:, :2].nunique()
        if counts.min() < 2 or len(grid.iloc[:, :2].drop_duplicates()) != counts.prod():
            return "a contour surface needs a complete grid"
    # Map renderers read polygon rows from these reserved output columns.
    for key in ("boundary_region", "boundary_x", "boundary_y", "boundary_part"):
        if key in semantic and semantic[key] != key:
            frame[key] = frame[semantic[key]]
    if ("boundary" in contract.options and options.get("geometry") != "tile_grid" and "boundary_x" not in frame
            and inputs.boundary_path and inputs.boundary_path.is_file()):
        options["boundary"] = boundary() if boundary else load_boundary(inputs.boundary_path)
    if lead.id.rsplit(".", 1)[-1] in meta.get("diagonal_facts", []):
        options["diagonal_fill"] = "scale"
    if contract.name == "bar":
        _count_and_share(frame, fields, options, lead, transform, formulas)
    if meta.get("switch_line") and "series" in fields:
        _switch_line(frame, fields, options)
    if contract.name == "box" and meta.get("group_summary") and lead.measure:
        _summary_beside_groups(frame, fields, options, lead, inputs)
    if contract.name == "strip":
        _statistic_among_points(frame, fields, options, lead, inputs)
    if (contract.name == "heatmap" and {"source", "target"} <= semantic.keys() and "value" in fields
            and (fields["row"], fields["column"]) == (semantic["source"], semantic["target"])):
        if problem := _flow_grid(frame, fields, options, inputs, size):
            return problem
    _counts_behind_a_rate(contract.name, frame, fields, options, lead, inputs, formulas)
    _author_labels(contract.name, frame, fields, options, lead, inputs, meta)
    _localize_labels(inputs.language, contract.name, frame, fields, options, lead, meta.get("value_is_measure", False),
                     inputs.labels)
    if "parts" in contract.options or "base" in contract.options:
        return _composite(panel, contract, frame, fields, options, rules, inputs.language)
    return ""


def _drawing_values(name, fields, frame, options, width):
    """Yield (sheet column, values, formula, unit) for quantities computed by drawing."""
    if name in ("mekko", "violin"):
        from ..draw.extended_compare import _xc_drawing_values
        yield from _xc_drawing_values(name, fields, frame, options)
    if name in ("sankey", "heatmap"):
        from ..draw.extended_flow import _xf_drawing_values
        yield from _xf_drawing_values(name, fields, frame, options)
    if name == "funnel" and "rate" in fields:
        value = fields["value"]
        if "stage_counts" in frame.attrs:
            yield value, frame[value], frame.attrs["stage_counts"], "count"
        yield fields["rate"], frame[fields["rate"]], f"100 * {value} / previous({value})", "%"
    for col, (formula, unit) in frame.attrs.get("drawing_formulas", {}).items():
        cells = frame[col].dropna()
        yield col, cells if col in ("top_value", "events", "n", fields.get("share")) else cells.iloc[:1], formula, unit
    if name == "scatter" and options.get("funnel_limits"):
        from ..draw.basic import SCATTER_LIMIT_LEVELS
        for index, level in enumerate(options.get("limit_levels") or SCATTER_LIMIT_LEVELS):
            yield f"limit_level_{index}", pd.Series([level]), f"scatter funnel limit_levels[{index}]", "%"
    if name == "line_band":
        # draw_line_band labels each band with its upper column by default.
        for role, upper in fields.items():
            if not role.startswith("upper"):
                continue
            lower = fields.get("lower" + role[len("upper"):])
            level = upper.removeprefix("upper_")
            if level.isdigit() and lower == f"lower_{level}":
                yield f"{role}_level", pd.Series([int(level)]), f"interval level from {lower} and {upper}", "%"
    if name == "composite_layout" and "slice_pct" in frame:
        yield "slice_pct", frame["slice_pct"].iloc[1:], "100 - supplied percentage", "%"
    if name == "surface_map" and options.get("source", "point_density") == "point_density":
        from ..draw.maps import _mp_cell_size
        coords = [fields["longitude"], fields["latitude"]]
        points = frame[coords].dropna().astype(float)
        span = (points.max() - points.min()).max()
        if span > 0:
            cell = options.get("cell_size") or _mp_cell_size(span)
            yield "cell_size", pd.Series([cell]), f"cell_size setting or _mp_cell_size(max span of {coords})", ""
    if name == "radar" and options.get("small_multiples"):
        axes = [col for key, col in fields.items() if key.rstrip("0123456789") == "value"]
        yield "axis_min", pd.Series([0]), "radar origin", ""
        yield "axis_max", pd.Series([float(frame[axes].max().max())]), "max over all profile axes", ""
    column = fields.get("value")
    if not column:
        return
    values = frame[column]
    if name == "box" and options.get("kind") == "letter_value":
        # Central coverage of each successive box in the renderer's letter-value key.
        for depth in range(1, 4):
            yield f"coverage_{depth}", pd.Series([100 * (1 - 0.5**depth)]), "100 * (1 - 2^-depth)", "%"
    elif name == "box" and options.get("kind", "box") == "box":
        from ..draw.distribution import DS_WHISKER_IQR
        yield "whisker_iqr", pd.Series([DS_WHISKER_IQR]), "Tukey whiskers in multiples of the interquartile range", ""
        if group := frame.attrs.get("summarized_group"):
            first = ~frame[group].duplicated() & frame[group].notna()
            by_group = frame.groupby(group, sort=False, observed=True)[column]
            for statistic, unit in (("mean", options.get("value_unit", "")), ("median", options.get("value_unit", "")),
                                    ("count", "count")):
                yield f"group_{statistic}", by_group.transform(statistic)[first], f"{statistic} of {column} per {group}", unit
    elif name == "strip" and options.get("summary") == "mean_with_interval":
        yield "spread_sd", pd.Series([1]), "draw_strip mean plus or minus one sample standard deviation", "count"
    elif name == "strip" and options.get("summary") in ("median", "mean") and "group" in fields:
        group, statistic = fields["group"], options["summary"]
        first = ~frame[group].duplicated() & frame[group].notna()
        yield (f"group_{statistic}", frame.groupby(group, sort=False, observed=True)[column].transform(statistic)[first],
               f"{statistic} of {column} per {group}", options.get("value_unit", ""))
    elif name == "symbol_map" and options.get("symbol") == "dot_density":
        from ..draw.maps import _mp_dot_unit
        amounts = frame.dropna(subset=[fields["location"]])[column].astype(float).fillna(0).to_numpy()
        if amounts.sum() > 0:
            amount = options.get("dot_unit") or _mp_dot_unit(amounts)
            yield "legend_dots", pd.Series([1]), "one dot in the dot-density key", "count"
            yield "dot_unit", pd.Series([amount]), f"dot_unit setting or _mp_dot_unit({column})", options.get("value_unit", "")
    elif name == "sunburst" and not frame.empty:
        from ..draw.hierarchy import _hi_totals
        levels, _, rows = _hi_totals(frame, fields, name)
        for depth in range(1, len(levels) + 1):
            keys = levels[:depth]
            grouped = rows.groupby(keys, sort=False, observed=True)
            totals = grouped[column].transform("sum")[grouped.cumcount() == 0]
            yield f"level_{depth}_total", totals, f"sum({column}) by {keys}", options.get("value_unit", "")
    elif name == "pareto" and options.get("cumulative_line", True):
        from ..draw.distribution import _ds_sorted_groups, _ds_words
        cat = fields["category"]
        rows = frame[[cat, column]].dropna()
        order = _ds_sorted_groups(list(rows[cat]), list(rows[column].astype(float)),
                                  dict(options, sort=options.get("sort", "desc")), rows[cat])
        rows = rows.iloc[order]
        if options.get("other_last"):
            other = rows[cat].astype(str) == str(options.get("other_label") or _ds_words(options)["other"])
            rows = pd.concat([rows[~other], rows[other]])
        if rows[column].sum() > 0:
            pct = rows[column].cumsum() * 100 / rows[column].sum()
            yield "pareto_pct", pct, f"100 * running sum({column}) / sum({column}) in plotted order", "%"
            share = options.get("share_line", 80)  # draw.distribution._ds_pareto_figure
            if share:
                yield "share_line_pct", pd.Series([share]), "Pareto share_line setting or drawing default", "%"
    elif name == "stacked_bar" and (options.get("stack") in ("percent", "diverging") or options.get("value_axis") == "percent"):
        category, series = fields.get("category"), fields["series"]
        grouped = category and not options.get("single_bar")
        keys = [category, series] if grouped else [series]
        rows = frame.dropna(subset=[series, column]).drop_duplicates(keys)
        total = rows.groupby(category)[column].transform("sum") if grouped else rows[column].sum()
        pct = (100 * rows[column] / total).fillna(0)
        yield "stack_pct", pct, f"100 * {column} / sum({column}) per stack", "%"
    elif name == "histogram" and "count" not in fields:
        from ..draw.distribution import DS_MIN_BAR_PX, _ds_histogram_edges
        from matplotlib.dates import date2num
        rows = frame.dropna(subset=[column])
        if rows.empty:
            return
        x = rows[column]
        if pd.api.types.is_datetime64_any_dtype(x):
            x = pd.Series(date2num(x), index=x.index)
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            edges, step = _ds_histogram_edges(frame, x.to_numpy(dtype=float), options, int(width / DS_MIN_BAR_PX))
            formula = (f"cutoff-aligned width from the density study of {column}"
                       if options.get("density_fit") == "each_side" and "bin_width" in frame else
                       f"width from _ds_bin_edges({column}, bin_width, plot width)")
            yield "bin_width", pd.Series([step]), formula, options.get("value_unit", "")
        else:
            x = pd.Series(pd.factorize(x.astype(str))[0], index=x.index)
            edges, step = np.arange(x.nunique() + 1) - 0.5, 1
        groups = x.groupby(rows[fields["group"]], sort=False, observed=True) if "group" in fields else [(None, x)]
        for group_index, (group, data) in enumerate(groups):
            counts = np.histogram(data, bins=edges)[0]
            formula = f"histogram({column}, first edge={edges[0]}, width={step}, group={group})"
            for start in range(0, len(counts), len(frame)):
                batch = slice(start, start + len(frame))
                yield f"bin_count_{group_index}_{start}", pd.Series(counts[batch]), f"{formula}, offset={start}", "count"
                if options.get("density"):
                    density = counts[batch] / (counts.sum() * step)
                    yield f"bin_density_{group_index}_{start}", pd.Series(density), f"{formula} / (n * width), offset={start}", ""


def register_values(ledger, request, view, frame, value_column, transform, options, rules, name, fields):
    """One formula-linked fact per nonmissing transformed cell, including precomputed forms."""
    lead = request.facts[0]
    ids = []
    for col, values, formula, unit in _drawing_values(name, fields, frame, options, request.size.width):
        if transform == "share" and col == "stack_pct":
            from ..draw.parts import _part_number
            decimals = options.get("value_decimals")
            supplied = frame.loc[values.index, value_column]
            if all(_part_number(x, decimals) == _part_number(y, decimals) for x, y in zip(supplied, values)):
                continue  # the share transform already records the displayed percentages
        if col not in frame:
            frame[col] = values
        elif not frame.loc[values.index, col].equals(values):
            while col in frame:
                col += "_drawn"
            frame[col] = values
        for row, number in values.dropna().items():
            fid = f"FIG.{request.chart_id}.{col}.{row}"
            ledger.facts.append(Fact(id=fid, type=lead.type, measure=lead.measure, method_id=request.method_id,
                                     definition=f"{request.chart_id} row {row} {col} = {formula}",
                                     params={"formula": formula, "source_fact": lead.id, "row": int(row), "column": col},
                                     value=FactValue(number=float(number), unit=unit, display_decimals=0 if unit == "count"
                                                     else options.get("value_decimals", lead.value.display_decimals)),
                                     code_ref="slideengine.charts.handover:_drawing_values"))
            ids.append(fid)
    if transform == "raw" or value_column is None:
        return ids
    from .shape import read_columns

    axis, series, measures = read_columns(view, rules)
    raw = view.metadata.get("raw") or next((c for c in measures if value_column.startswith(c + "_")), value_column)
    reference = next((c for c, kind in view.kinds.items() if kind == "reference"), None)
    reference = reference or next((c for r, c in (view.roles or {}).items() if r in rules.target_roles), None)
    group = f" per {series}" if series else ""
    partition = f" within {axis}" if series and axis else ""
    formula = {
        "difference": f"{raw} - {reference}" if reference else "analysis difference (comparison minus baseline)",
        "share": f"100 * {raw} / sum({raw}){partition}",
        "rank": f"descending rank({raw}, ties=min){partition}",
        "cumulative": f"cumsum({raw}){group} ordered by {axis}",
        "index": f"100 * {raw} / first({raw}){group} ordered by {axis} ({rules.handover['index_guide_source']})",
    }[transform]
    if "percent_difference_to_reference" in frame.attrs:
        reference = frame.attrs["percent_difference_to_reference"]
        formula = f"100 * ({raw} - {reference}) / {reference}"
    if transform == view.form and transform == "share" and raw == value_column:
        formula = "100 * category total / whole within each window"
    for row, number in frame[value_column].dropna().items():
        fid = f"FIG.{request.chart_id}.{value_column}.{row}"
        fact = Fact(id=fid, type=lead.type, measure=lead.measure, method_id=request.method_id,
                    definition=f"{request.chart_id} row {row} {value_column} = {formula}",
                    params={"formula": formula, "source_fact": lead.id, "row": int(row), "column": value_column},
                    value=FactValue(number=float(number), unit=options.get("value_unit", ""),
                                    display_decimals=options.get("value_decimals", lead.value.display_decimals)),
                    code_ref=lead.code_ref if view.form == transform else "slideengine.charts.select:_Decision.apply_transform")
        ledger.facts.append(fact)
        ids.append(fid)
    return ids
