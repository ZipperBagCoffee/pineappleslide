"""Deck checks against the fitted slide boxes and the selected comparison forms."""
from __future__ import annotations

import re

from .. import config
from ..charts.rules_extra import load_selection_rules
from ..charts.record_text import decisions_markdown
from ..charts.select import comparison_signature
from ..render.textfit import fit_deck
from ..specs import FigureElement, ShapeElement, TextElement, dump_spec_file
from ..story.planner import settle_records
from ..story.wording import title_errors, without_intervals

OVERLAP_PX = 0.01       # box coordinates are fractional after centering; this is float rounding only


def comparison_failures(records, charts):
    """Apply DK-1 only where the first chart is an eligible alternative."""
    rule = load_selection_rules().deck["DK-1"]
    anchors = {}
    failures = []
    specs = {chart.id: chart for chart in charts}
    for record in records:
        snapshot = record.profile_snapshot
        chart = specs[record.chart_id]
        signature = comparison_signature(record.intent, snapshot, chart.transform, rule)
        form = (record.chosen, *(chart.options.get(key) for key in rule.inherit_options))
        first, original = anchors.setdefault(signature, (record.chart_id, form))
        candidates = getattr(record, "candidates", ())
        if candidates and original[0] != record.chosen and not any(
                c.registry_id == original[0] and c.passed_hard_rules for c in candidates):
            continue
        if original != form:
            failures.append(f"{record.slide_id}: {first} and {record.chart_id} use different forms "
                            f"for the same comparison ({original} vs {form})")
    return failures


def _overlap(a, b):
    return (min(a.x + a.width, b.x + b.width) - max(a.x, b.x) > OVERLAP_PX
            and min(a.y + a.height, b.y + b.height) - max(a.y, b.y) > OVERLAP_PX)


def _inside(outer, inner):
    return (outer.x <= inner.x + OVERLAP_PX and outer.y <= inner.y + OVERLAP_PX
            and outer.x + outer.width >= inner.x + inner.width - OVERLAP_PX
            and outer.y + outer.height >= inner.y + inner.height - OVERLAP_PX)


def collisions(slide):
    """Texts and pictures never share space. A shape may only lie fully behind one of them."""
    found = []
    content = [e for e in slide.elements if not isinstance(e, ShapeElement)]
    for i, first in enumerate(content):
        for other in content[i + 1:]:
            if _overlap(first.box, other.box):
                found.append(f"{slide.id}: {first.id} overlaps {other.id}")
        for shape in slide.elements:
            if isinstance(shape, ShapeElement) and _overlap(first.box, shape.box) and not (
                    shape.shape == "rect" and _inside(shape.box, first.box)):
                found.append(f"{slide.id}: {first.id} overlaps {shape.id}")
    return found


def _bullet_failures(slide, texts, limits):
    """Bullets per slide, or per panel where a slide has two."""
    counts, most = {e.id: len(e.paragraph_starts) for e in texts if e.bullet}, limits["bullets"]["max_items"]
    if slide.layout == "decision_and_limits":
        return [f"{slide.id}: too many bullets in {name} ({n})" for name, n in counts.items() if n > most]
    failures, bullets = [], sum(counts.values())
    if bullets > most:
        failures.append(f"{slide.id}: too many bullets ({bullets})")
    # The takeaway rows of an executive summary are its supporting points.
    points = bullets + sum(e.role in ("body", "action") for e in texts if slide.layout == "executive_summary")
    if slide.kind == "conclusion" and points > limits["conclusion"]["max_points"]:
        failures.append(f"{slide.id}: too many supporting points")
    return failures


# Word and character counts guide the writing of a title (story/wording.py applies them there). On a finished slide the
# drawn text is known, so its lines and its box decide, also for a longer title that the author wrote.
WRITING_GUIDES = {f"title exceeds {limit}" for limit in ("max_words", "max_chars")}


def lint_deck(deck, records=(), charts=(), *, purpose="present", details=None):
    limits = config.load_limits()
    rule = limits["evidence_slide"]
    text_limits = limits["text_fit"]
    fitted, fits = fit_deck(deck, purpose)
    failures = [f"{f.slide_id}/{f.element_id}: {p}" for f in fits for p in f.problems]
    count = pictures = 0
    kinds = {s.kind for s in deck.slides}
    for kind in ("checks", "limits"):
        if kind not in kinds:
            failures.append(f"Missing {kind} slide")
    for s in fitted.slides:
        texts = [e for e in s.elements if isinstance(e, TextElement) and e.role != "page_number"]
        figures = [e for e in s.elements if isinstance(e, FigureElement)]
        failures.extend(collisions(s))
        if purpose == "present":
            failures.extend(f"{s.id}/{e.id}: {e.font_size_pt:g} pt is below the {text_limits['presenting_min_pt']} pt minimum"
                            for e in texts if e.role not in text_limits["exempt_roles"]
                            and e.font_size_pt < text_limits["presenting_min_pt"])
        if s.kind not in ("cover", "appendix") and s.layout not in limits["deck"]["uncounted_layouts"]:
            count += 1
            pictures += bool(figures)
        for reason in title_errors(s.title_text(), deck.language, claim=s.kind in ("conclusion", "evidence")):
            if reason not in WRITING_GUIDES:
                failures.append(f"{s.id}: {reason}")
        for e in texts:
            if e.role in ("title", "cover_title") and len(e.lines) > limits["title"]["max_lines"]:
                failures.append(f"{s.id}: title uses too many lines")
        failures.extend(_bullet_failures(s, texts, limits))
        if s.kind != "evidence":
            continue
        slots = config.load_layouts()["layouts"][s.layout]["slots"]
        expected = sum(name.startswith("figure") for name in slots)
        if len(figures) != expected:
            wanted = "one figure" if expected == 1 else f"{expected} figures"
            failures.append(f"{s.id}: expected {wanted}, found {len(figures)}")
        else:
            # The body includes the gutters between pictures and annotation.
            boxes = [config.slot(s.layout, name) for name in slots]
            width = max(b.x + b.width for b in boxes) - min(b.x for b in boxes)
            height = max(b.y + b.height for b in boxes) - min(b.y for b in boxes)
            share = sum(f.box.width * f.box.height for f in figures) / (width * height)
            if share < rule["min_figure_share"]:
                failures.append(f"{s.id}: figure covers only {share:.1%} of the body")
        notes = sum(len(e.paragraph_starts) for e in texts if e.role == "annotation")
        if notes > rule["max_annotations"]:
            failures.append(f"{s.id}: too many notes ({notes})")
        counted = [e for e in texts if e.role not in rule["uncounted_roles"]]
        outside = without_intervals(" ".join(e.text for e in counted), deck.language)
        # The counts estimate how much a reader has to take in. Drawn text that keeps every item on one line is short,
        # whatever its count says: names and amounts in Latin letters are narrow in a Korean line.
        short = all(len(e.lines) == e.text.count("\n") + 1 for e in counted)
        for unit, amount in (("words", len(outside.split())), ("chars", len(outside))):
            cap = rule[f"max_{unit}_outside_figure"].get(deck.language)
            if cap and amount > cap and short:
                if details is not None:
                    details.append(f"{s.id}: {amount} {unit} outside the figure are over the guide of {cap}. Accepted: every "
                                   "item stands on one line.")
            elif cap and amount > cap:
                failures.append(f"{s.id}: {amount} {unit} outside the figure, limit {cap}")
    minimum = limits["deck"]["min_share_of_figure_slides"]
    summary = f"{pictures} of {count} content slides have a figure. Minimum share {minimum:.0%}."
    if details is not None:
        details.append(summary)
    if not count or pictures / count < minimum:
        failures.append("Figure share too low. " + summary)
    # A chart that another one stands for has no picture to compare.
    return failures + comparison_failures([r for r in records if not getattr(r, "merged_into", None)], charts)


def misfiled(deck):
    """Appendix slides that stand before the end of the main part. They would be missing from its count of pictures."""
    main = [i for i, s in enumerate(deck.slides) if s.kind in ("evidence", "limits")]
    return [f"{s.id}: is filed under the appendix and stands in the main part"
            for s in deck.slides[:max(main, default=0)] if s.kind == "appendix"]


SLIDE_LINE = re.compile(r"(?:^|: )S\d{2,}/\w+ \(([^()]*)\) — (.*)$")      # a line of text as story/deck.py logs it


def wording(deck, paths):
    """(every line of text on the finished slides with where its words came from, how the claims were written). The log of a
    section names the slides of its own draft. What it does not hold was set when the report was put together."""
    logged = [(line, SLIDE_LINE.search(line)) for line in paths]
    origins = {}
    for _, found in logged:
        if found:
            origins.setdefault(found[2], found[1])
    final = [f"{s.id}/{e.id} ({origins.get(line, 'report assembly')}) — {line}" for s in deck.slides for e in s.elements
             if isinstance(e, TextElement) and e.role not in ("page_number", "source") for line in e.text.splitlines()]
    return final, [line for line, found in logged if not found]


def verification(deck, report, record, purpose, questions=()):
    """Return all findings for the run and save a reader-facing check record. `questions`: where the finished deck answers
    each question, one line each."""
    record.mkdir(parents=True, exist_ok=True)
    report.decisions.records[:] = settle_records(deck, report.decisions.records, report.audit.figures)
    dump_spec_file(report.decisions, record / "decisions.json")
    decisions = decisions_markdown(report.decisions)
    (record / "decisions.md").write_text(decisions, encoding="utf-8")
    details = [
        "Checked claim titles and their fitted lines, bullet counts, data checks and limits.",
        "Checked each evidence slide for its picture or pair of pictures, body coverage, notes and text length.",
        "Checked that no text, picture or shape on a slide runs into another and that text keeps the minimum size.",
        "Compared chart forms, orientation and sorting for matching comparisons under DK-1.",
        "Checked slide text, annotations, value labels and diagrams against the ledger and each picture's table. "
        "Page numbers, recorded profile dates and years, the dates printed on the cover, and axis tick labels are excluded.",
        "Direction words are checked against the fact attached to the claim.",
    ]
    if deck.names:
        details.append(f"Read as names the author declared, not as numbers: {', '.join(deck.names)}.")
    failures = lint_deck(deck, report.decisions.records, report.charts, purpose=purpose, details=details)
    failures += misfiled(deck) + report.audit.failures
    final, drafting = wording(deck, report.paths)
    sections = {"Checks": details, "Failed checks": failures, **({"Questions": list(questions)} if questions else {}), "Pictures omitted": report.omitted,
                "Replacements": report.audit.replacements, "Other items to review": report.issues,
                "Wording": final, "How the claims were written": drafting}
    lines = ["# Report verification"]
    for heading, items in sections.items():
        lines += ["", "## " + heading, "", *([f"- {line}" for line in items] or ["None."])]
    (record / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [*failures, *report.omitted, *report.audit.replacements, *report.issues]
