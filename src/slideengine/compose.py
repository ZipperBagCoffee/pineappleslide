"""Several questions on several tables in one deck: `slideengine inspect` and `slideengine compose report.yaml`.

Each section runs through the same stages as `slideengine run`, on its own table and with its own ledger. The
numbers of a section's slides are checked against that ledger only, BEFORE the sections are merged: a merged
ledger holds so many numbers that a wrong one is likely to match some other section's fact by chance.
Merging then renames ids per section ("s1:<fact>", "s1_C01", "@rows_in_file.s1") and never changes a number.
Text the author writes (given sections, the summary, next steps) is checked against the facts it refers to, and no
others. After merging, the final slides are read together once more for statements that contradict each other.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import pandas as pd

from . import config, draw, pipeline
from .analysis.context import dated_levels
from .analysis.methods.describe import LEAVES_DECISION_OPEN
from .analysis.registry import load_method_registry
from .charts.rules_extra import load_selection_rules
from .config import read_registry_yaml
from .diagrams.build import DiagramPlan, PlannedDiagram
from .diagrams.build import _build as build_grounded
from .diagrams.decide import decide_explanation
from .diagrams.ground import GroundingError, normalise
from .diagrams.propose import Explanation, propose_explanations
from .diagrams.registry import load_grounding, wording
from .profile import profile_data
from .profile.reader import read_table
from .question import LlmError, build_question_spec, client_for
from .question.spec import as_asked
from .question.inspect import inspect_data, inspection_text       # noqa: F401  (part of this module's interface)
from .render.export import BUNDLE_DIR, RECORD_DIR, Attention, Bundle, ExportResult, export_deck, save_bundle
from .report_plan import (PAIR_LAYOUT, Evidence, Panel, Spot, explanation_places, plan_report, read_evidence,
                          restated_measures, ways_apart)
from .render.script import figure_entries
from .render.style import make_style
from .specs import (Box, ChartDecisionRecord, ChartSpec, DataProfile, DatasetRef, DeckSpec, DiagramScene, Fact,
                    FactLedger, FieldValue, GivenChart, QuestionSpec, ReportSpec, RunInputs, SectionSpec, Size, Slide, SpecError,
                    dump_spec_file, load_spec, load_spec_file)
from .specs.deck import NumberSpan
from .specs.report import FACT_REFERENCE
from .story import deck as story
from .story import slides
from .story.material import StoryReport, excluded_line, population_line, scoped_id, size, unit_line
from .story.planner import (answers_question, asked_by, asks_by_period, asks_row_count, asks_rows_of_each, asks_share_of, categories_told,
                            counts_rows_by, decision_note, draws_period, left_open, mark_switched, missing_categories, on_topic, open_questions, part_shown, prints_row_count,
                            same_rows, splits_between, splits_drawn, splits_of, stems, tells_period)
from .story.wording import (ascii_minus, by_period, claim_kind, counted_as, counted_rows, fact_context, foreign, interval, label_for, local_label, match_rule, missing_question, number, pack, phrase, row_level_only, share_counts,
                            separated, stretch_limit, template, title_errors, with_interval)
from .verify.lint import verification
from .verify.numbers import (Audit, _dates, bind_numbers, check_figure, check_numbers, cover_dates, is_quantity, problems, question_names,
                             span_problems, without_schedule)
from .verify.semantic import Scope, SemanticIssue, SemanticReport, check_semantic, issue_line

AGENDA_WINDOW = 5           # engine default: parts named on a divider; more leave too little width for a title
PAGE_LAYOUT = "evidence_full"  # a drawing on a slide of its own (registry/layouts.yaml)
TEXT_LAYOUT = "conclusion_with_figure"      # a picture beside the author's points
NOTE_LAYOUT = "evidence_note"  # one picture across the slide with a short note below it (registry/layouts.yaml)
# Limits in registry/story/*.yaml that tell how a method coped with the data, not what its result can mean.
_INTERNAL_LIMITS = ("skew", "correlated", "autocorrelation", "abnormal", "ordered", "imputation", "training", "spikes")
# What a question in free words asks for (`_Assembly.question_states`): how many units moved, or which way they moved.
ASKS_HOW_MANY = r"\b(how many|(what|which) (share|proportion|percentage|fraction))\b|몇|비율|비중"
ASKS_WHICH_WAY = (r"\b(rise|rose|risen|fall|fell|fallen|improv\w*|worse\w*|increas\w*|decreas\w*|declin\w*|gain\w*|lost|better)\b"
                  r"|늘|줄|오르|올라|올랐|내리|내려|내렸|증가|감소|개선|악화|나빠|좋아")
PANEL_LABEL = 40            # engine default, px: the name above each of two pictures, one line of 18 pt
SAME_STEP = 0.8             # engine default: share of words two actions have in common, in order, to be one action


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


# ================================================================ one section

@dataclass
class SectionRun:
    """An analysed section with its own deck, ledger and record, before anything is merged."""

    spec: SectionSpec
    inputs: RunInputs
    profile: DataProfile
    question: QuestionSpec
    analysis: Any
    plan: Any
    deck: DeckSpec
    story: StoryReport
    restated: frozenset[str] = frozenset()      # measures from which the groups of the question were made

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def ledger(self) -> FactLedger:
        return self.plan.ledger

    def answer_slide(self) -> Slide:
        return next(slide for slide in self.deck.slides if slide.kind == "conclusion")


def expand_sections(report: ReportSpec, out_dir: Path) -> list[tuple[SectionSpec, RunInputs | None]]:
    """The run inputs of every section, in order. A given section has none. Each keeps its record apart."""
    expanded: list[tuple[SectionSpec, RunInputs | None]] = []
    for section in report.sections:
        if section.kind == "given":
            expanded.append((section, None))
            continue
        table, options = report.tables[section.table], section.run_options()
        options.setdefault("row_meaning", table.row_meaning)
        options.setdefault("llm", "none" if section.question_spec_path else "auto")
        for pair in options.get("pairs", []):
            pair["label"] = pair["label"] or report.labels.get(pair["after"], "")
        options.update(question=section.question, data_path=table.path, language=report.language, labels=report.labels,
                       audience=report.audience, purpose=report.purpose,
                       out_dir=Path(out_dir) / RECORD_DIR / "sections" / section.id)
        expanded.append((section, load_spec(RunInputs, options, f"section {section.id}")))
    return expanded


@dataclass
class ReadSection:
    """The table and the question of a section, understood and not analysed yet."""

    client: Any
    frame: pd.DataFrame
    profile: DataProfile
    question: QuestionSpec
    inputs: RunInputs           # with the pair of columns the question compares, where the reading found one


def read_section(inputs: RunInputs, table: DatasetRef, labels: dict[str, str] | None = None, llm=None) -> ReadSection:
    client = llm if llm is not None else client_for(inputs)
    frame, profile = _read_dataset(table, inputs)
    question = build_question_spec(inputs, profile, client)
    if (known := as_asked(inputs, question, profile)) is not inputs:
        inputs = known
        frame, profile = _read_dataset(table, inputs)
    return ReadSection(client, frame, profile, _labelled(question, labels or {}), inputs)


def share_contrasts(sections: list[tuple[SectionSpec, RunInputs]], read: list[ReadSection]) -> None:
    """Questions on one table that compare the same two groups take their difference the same way round. Where one of them
    says which group it is about ("later with four weeks than with three?"), the others follow it, unless they name a group
    themselves, a value is a known baseline, the groups follow each other in time, or two questions disagree. Only the
    analysis sees this: what was asked, and what a model was asked about it, stays as it was."""
    known = load_method_registry().limits.get("structure.baseline_labels")
    columns = [next((column for column, role in inputs.column_roles.items() if role == "group"),
                    next((b.field for b in item.question.breakdowns), None)) for (_, inputs), item in zip(sections, read)]
    stated: dict[tuple[str, str], set[str]] = {}
    for (section, _), item, column in zip(sections, read, columns):
        own = [f.value for f in item.question.focus if f.field == column]
        if len(own) == 1:
            stated.setdefault((section.table, column), set()).add(own[0])
    for (section, _), item, column in zip(sections, read, columns):
        shared = stated.get((section.table, column), set())
        if len(shared) != 1 or any(f.field == column for f in item.question.focus) or column not in item.frame:
            continue
        levels = {str(value) for value in item.frame[column].dropna().unique()}
        if len(levels) != 2 or not shared <= levels or any(level.casefold() in known for level in levels) or dated_levels(
                item.frame, column):
            continue
        item.question = item.question.model_copy(update={"focus": [*item.question.focus, FieldValue(field=column, value=min(shared))]})


def run_section(section: SectionSpec, inputs: RunInputs, table: DatasetRef, labels: dict[str, str] | None = None,
                llm=None, names: Iterable[str] = (), read: ReadSection | None = None) -> SectionRun:
    """The stages of `pipeline.run` up to the finished slides, for one section. `names`: names with digits that the author
    of the report declared. They join the display names that the section knows from its own inputs. `read`: its table and
    question, where they are known already."""
    read = read or read_section(inputs, table, labels, llm)
    client, frame, profile, question, inputs = read.client, read.frame, read.profile, read.question, read.inputs
    analysis = pipeline.run_analysis(frame, profile, question, inputs)
    plan = pipeline.plan_figures(analysis, question, profile, inputs, size("evidence"), frame=frame, client=client)
    mark_switched(plan.ledger, frame)
    pipeline._bind_evidence(plan, inputs.language)
    diagrams = pipeline._diagrams(inputs, profile, plan.ledger, client)
    report = StoryReport()
    deck = pipeline.build_deck(inputs, question, profile, analysis, plan, diagrams, client, report=report)
    if declared := [name for name in names if name not in deck.names and not is_quantity(name)]:
        deck.names = [*deck.names, *declared]
        again = check_numbers(deck.model_copy(deep=True), plan.ledger, profile)     # its slides were checked without them
        report.audit.failures[:] = [*(text for text in report.audit.failures if not re.match(r"S\d{2,}/", text)),
                                    *again.failures]
    pipeline._record_inputs(inputs.out_dir, profile, question, plan, report, inputs.language)
    outcomes = [column for column, role in inputs.column_roles.items() if role == "outcome"]
    restated = restated_measures(frame, [b.field for b in question.breakdowns],
                                 dict.fromkeys([*(m.field for m in question.measures), *outcomes]))
    return SectionRun(section, inputs, profile, question, analysis, plan, deck, report, restated)


def run_sections(report: ReportSpec, out_dir: Path, llm=None) -> list[SectionRun]:
    """Every section that has data, analysed once all questions are understood."""
    asked = [(section, inputs) for section, inputs in expand_sections(report, out_dir) if inputs is not None]
    read = [read_section(inputs, report.tables[section.table], report.labels, llm) for section, inputs in asked]
    share_contrasts(asked, read)
    runs = []
    for i, (section, inputs) in enumerate(asked):       # a table is let go as soon as its section is done
        item, read[i] = read[i], None
        runs.append(run_section(section, inputs, report.tables[section.table], report.labels, llm, report.names, item))
    return runs


def _read_dataset(table: DatasetRef, inputs: RunInputs) -> tuple[pd.DataFrame, DataProfile]:
    """Read and profile a table. `profile_data` opens a UTF-8 csv or the first sheet of a workbook, so another
    sheet or encoding is first read here and handed over as a temporary copy that holds only that table."""
    if table.sheet is None and table.encoding is None:
        return profile_data(table.path, inputs)
    default = read_registry_yaml("question", "profile_rules.yaml")["reading"]["csv_encoding"]
    try:
        raw, source = read_table(table.path, table.encoding or default, table.sheet)
    except LookupError:
        raise SpecError(f"{table.path.name}: unknown encoding {table.encoding!r}") from None
    with tempfile.TemporaryDirectory(prefix="slideengine_table_") as folder:
        copy = Path(folder) / table.path.name
        if copy.suffix.lower() == ".csv":
            raw.to_csv(copy, index=False, encoding=default)
        else:
            with pd.ExcelWriter(copy, engine="xlsxwriter",
                                engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}}) as book:
                raw.to_excel(book, index=False)
        frame, profile = profile_data(copy, inputs)
    return frame, profile.model_copy(update={"source": source})


def _labelled(question: QuestionSpec, labels: dict[str, str]) -> QuestionSpec:
    """The report's display names become the words the slides use for these columns."""
    def named(items):
        return [item.model_copy(update={"evidence_span": labels[item.field]}) if item.field in labels else item
                for item in items]

    return question.model_copy(update={"measures": named(question.measures), "breakdowns": named(question.breakdowns)})


def audit_section(run: SectionRun) -> list[str]:
    """Numbers on the section's published slides that its OWN ledger does not hold. Call it before merging."""
    # Compose discards each section's cover (S01) and uses the report cover and section dividers instead.
    deck = run.deck.model_copy(update={"slides": [s for s in run.deck.slides if s.kind != "cover"]}, deep=True)
    audit = check_numbers(deck, run.ledger, run.profile)
    return [*audit.failures, *audit.replacements]


# ================================================================ merging

def _scoped(node: Any, section: str, key: str = "") -> Any:
    """Plain data of a spec with every reference to a fact, a figure or a sub-question renamed for its section.

    Fields are found by name, so a new field that ends in fact_id or fact_ids is renamed too.
    """
    if isinstance(node, dict):
        return {name: _scoped(value, section, name) for name, value in node.items()}
    if isinstance(node, (list, tuple)):
        return type(node)(_scoped(value, section, key) for value in node)
    if isinstance(node, str):
        if key.endswith(("fact_id", "fact_ids")) or key in ("source_fact", "cross_checks"):
            return scoped_id(node, section)
        if key in ("figure_id", "chart_id", "rendered", "merged_into"):
            return f"{section}_{node}"
        if key in ("sub_question_id", "answers"):
            return f"{section}:{node}"
    return node


@dataclass
class Part:
    """An analysed section under the ids it has in the merged report."""

    run: SectionRun
    slides: list[Slide]
    charts: list[ChartSpec]
    tables: dict[str, pd.DataFrame]
    scenes: list[DiagramScene]
    ledger: FactLedger
    decisions: list[ChartDecisionRecord]
    methods: list[tuple[str, str, str]]

    @property
    def title(self) -> str:
        return self.run.spec.title

    def answer(self) -> Slide:
        return next(slide for slide in self.slides if slide.kind == "conclusion")


def scope_section(run: SectionRun) -> Part:
    s = run.id

    def renamed(spec, **ids):
        return type(spec).model_validate({**_scoped(spec.model_dump(), s), **ids})

    methods = story._methods(run.analysis, run.ledger, run.profile, run.inputs.language)
    return Part(
        run=run,
        slides=[renamed(slide) for slide in run.deck.slides],
        charts=[renamed(chart, id=f"{s}_{chart.id}") for chart in run.story.charts],
        tables={f"{s}_{name}": table for name, table in run.story.tables.items()},
        scenes=[scene.model_copy(update={"id": f"{s}_{scene.id}"}) for scene in run.story.scenes],
        ledger=FactLedger(
            facts=[renamed(fact, id=scoped_id(fact.id, s)) for fact in run.ledger.facts],
            trust_checks=[c.model_copy(update={"id": f"{s}:{c.id}"}) for c in run.ledger.trust_checks],
            assumptions=[f"{run.spec.title}: {text}" for text in run.ledger.assumptions]),
        decisions=[renamed(record) for record in run.story.decisions.records],
        methods=methods)


def merge_ledgers(parts: list[Part]) -> FactLedger:
    """The results of all sections. A trend that is clear by row only is there a second time, with every period as one case:
    a slide that calls it unclear gives that interval."""
    merged = {name: [item for part in parts for item in getattr(part.ledger, name)] for name in ("facts", "trust_checks", "assumptions")}
    merged["facts"] += [other for fact in merged["facts"] if (other := by_period(fact))]
    return FactLedger(**merged)


def _merge_profiles(parts: list[Part], source: str) -> DataProfile:
    """One profile that holds every date the slides may state."""
    profiles = [part.run.profile for part in parts]
    return DataProfile(
        source=source, n_rows=sum(p.n_rows for p in profiles), n_cols=sum(p.n_cols for p in profiles),
        n_rows_in_file=sum(p.n_rows if p.n_rows_in_file is None else p.n_rows_in_file for p in profiles),
        columns=[c.model_copy(update={"name": f"{part.run.id}:{c.name}"})
                 for part in parts for c in part.run.profile.columns])


def _declared_names(report: ReportSpec, parts: list[Part]) -> list[str]:
    """The names with digits on the merged slides that state no value: those the author lists, and the display names of
    the columns ("Finished within 24 hours") as the sections print them, and as they read inside a sentence or a title of
    the author ("Repairs finished within 24 hours"). A name the author lists is kept in its own letter case."""
    printed = [name for part in parts for name in part.run.deck.names if name not in report.names]
    inside = [name[:1].lower() + name[1:] for name in printed if " " in name]
    return list(dict.fromkeys([*report.names, *printed, *inside]))


def _title_names(titles: Iterable[str], language: str) -> list[str]:
    """The section titles with digits that are names. A title labels the rows and slides of its section, so its time windows
    and dates state no value. One with any other number may state a result and stays checked."""
    return [title for title in titles if re.search(r"\d", title)
            and not re.search(r"\d", _without_all(title, question_names(title, language)))]


def _without_units(text: str) -> str:
    """The text without what stands in brackets: a label with its unit and one without it name the same measure."""
    return re.sub(r"\s*\([^()]*\)", "", text)


def _without_all(text: str, pieces: Iterable[str]) -> str:
    """The text without these pieces, the longest first."""
    for piece in sorted(pieces, key=len, reverse=True):
        text = text.replace(piece, "")
    return text


def _merge_colors(parts: list[Part]) -> dict[str, dict[str, str]]:
    """One color per group of a column in the whole deck: the first section that shows the group sets it."""
    palette = config.load_theme()["colors"]["categorical"]
    merged: dict[str, dict[str, str]] = {}
    for part in parts:
        for column, groups in part.run.plan.group_colors.items():
            known = merged.setdefault(column, {})
            for group, color in groups.items():
                if group not in known:
                    known[group] = (color if color not in known.values() else
                                    next((c for c in palette if c not in known.values()), color))
    return merged


# ================================================================ author text

@dataclass
class Line:
    """A text of the merged deck with the facts it states and the place of each one's number in it."""

    text: str
    fact_ids: list[str] = field(default_factory=list)
    spans: list[NumberSpan] = field(default_factory=list)

    @classmethod
    def of(cls, element) -> "Line":
        """The text of a slide that is taken over with everything known about it."""
        return cls(element.text, list(element.fact_ids), list(element.spans))

    def then(self, separator: str, other: "Line") -> "Line":
        start = len(self.text) + len(separator)
        return Line(self.text + separator + other.text, list(dict.fromkeys([*self.fact_ids, *other.fact_ids])),
                    [*self.spans, *_shifted(other.spans, start)])


def _shifted(spans: list[NumberSpan], by: int) -> list[NumberSpan]:
    return [span.model_copy(update={"start": span.start + by, "end": span.end + by}) for span in spans]


class _Author:
    """Turns the author's texts into slide text: every number comes from a fact the text refers to."""

    def __init__(self, ledger: FactLedger, dates: set[str], language: str, names: list[str] | tuple[str, ...] = ()):
        self.facts = {fact.id: fact for fact in ledger.facts}
        self.dates, self.language, self.names = dates, language, names

    @classmethod
    def of(cls, report: ReportSpec, ledger: FactLedger, profile: DataProfile, names: list[str] | None = None) -> "_Author":
        """The author of a report may repeat the dates of its cover, the names it declares and the display names (`names`)."""
        return cls(ledger, _dates(profile) | cover_dates(report.title, report.subtitle), report.language,
                   report.names if names is None else names)

    def read(self, text: str, where: str, *, strict: bool = True) -> tuple[str, list[str]]:
        """(text with its numbers, ids of the facts it states). `strict` refuses a number typed by hand."""
        line = self.line(text, where, strict=strict)
        return line.text, line.fact_ids

    def line(self, text: str, where: str, *, strict: bool = True, action: bool = False) -> Line:
        """The text with its numbers, each bound to its fact.

        A number typed by hand and a verb that contradicts the fact of its own clause stop the report. An `action`
        makes no claim, so its verbs are free, and it may say when it is due (Q3, Phase 2, within 30 days).
        """
        ids, spans, result, end = [], [], "", 0
        for match in FACT_REFERENCE.finditer(text):
            fact = self._fact(*match.groups(), where)
            shown = ascii_minus(number(fact, self.language))
            result += ascii_minus(text[end:match.start()])
            spans.append(NumberSpan(start=len(result), end=len(result) + len(shown), fact_id=fact.id))
            result += shown
            end = match.end()
            # The value carries its unit already: "{fact:s1/x} pp" does not say it twice.
            if fact.value.unit and (unit := re.match(rf"\s*{re.escape(fact.value.unit)}(?!\w)", text[end:])):
                end += unit.end()
            ids.append(fact.id)
        result += ascii_minus(text[end:])
        cut = len(result) - len(result.lstrip())
        line = Line(result.strip(), list(dict.fromkeys(ids)), _shifted(spans, -cut))
        if strict and (found := self._errors(line, action)):
            raise SpecError(f"{where}: {line.text!r} ({', '.join(found)}). Write a number as "
                            "{fact:<section id>/<fact id>}; `compose --plan` lists the ids in plan.json")
        return line

    def _errors(self, line: Line, action: bool) -> list[str]:
        stated = [self.facts[fid] for fid in line.fact_ids]
        ledger, text = FactLedger(facts=stated), without_schedule(line.text) if action else line.text
        found = []
        if len(stated) < 2 and not (action and stated):         # the words around one fact are known: its labels, its verbs
            found = problems(text, ledger, None, stated[0] if stated else None, self.language, dates=self.dates,
                             names=self.names)
        if line.spans and not found:
            found = span_problems(Line(text, line.fact_ids, line.spans), ledger, None, self.language, dates=self.dates,
                                  claims=not action, names=self.names)
        return found

    def _fact(self, section: str, fact_id: str, where: str) -> Fact:
        wanted = scoped_id(fact_id, section)
        if wanted in self.facts:
            return self.facts[wanted]
        own = [fid for fid in self.facts if fid.startswith(f"{section}:") or fid.endswith(f".{section}")]
        near = [_reference(fid, section) for fid in difflib.get_close_matches(wanted, own)]
        raise SpecError(f"{where}: section {section} has no fact {fact_id!r}"
                        + (f" (close: {', '.join(near)})" if near else "") + "; `compose --plan` lists them in plan.json")


def _reference(scoped: str, section: str) -> str:
    """The way an author names a fact: "<section>/<fact id>"."""
    own = scoped.removesuffix(f".{section}") if scoped.startswith("@") else scoped.removeprefix(f"{section}:")
    return f"{section}/{own}"


def _bind(element, lines: list[Line]) -> None:
    """Bind the numbers of a text to their facts. `lines` are its lines, in order; the element names each fact once,
    or one per line where every line states exactly one."""
    if element.text != "\n".join(line.text for line in lines):
        raise ValueError(f"{element.id}: the text on the slide is not the text its numbers were bound in")
    start, element.spans = 0, []
    for line in lines:
        element.spans += _shifted(line.spans, start)
        start += len(line.text) + 1
    every = _facts_of(lines)
    if all(len(line.fact_ids) == 1 for line in lines):
        element.fact_ids = [line.fact_ids[0] for line in lines]
    elif len(lines) == 1 or (element.spans and len(every) != len(lines)):
        element.fact_ids = every
    else:                       # as many facts as lines would read as one per line
        element.fact_ids = []


def _bind_text(element, line: Line) -> None:
    element.text = line.text
    _bind(element, [line])


def _lines_of(element) -> list[Line]:
    """The lines of a list on a section's slide, each with its own facts where the element says which are whose."""
    texts, lines, start = element.text.split("\n"), [], 0
    for i, text in enumerate(texts):
        end = start + len(text)
        spans = _shifted([s for s in element.spans if start <= s.start and s.end <= end], -start)
        ids = [element.fact_ids[i]] if len(element.fact_ids) == len(texts) else []
        lines.append(Line(text, list(dict.fromkeys([*(fid for fid in ids if fid), *(s.fact_id for s in spans)])), spans))
        start = end + 1
    return lines


def _facts_of(lines: list[Line]) -> list[str]:
    return list(dict.fromkeys(fid for line in lines for fid in line.fact_ids))


def _element(slide: Slide, name: str):
    return next(e for e in slide.elements if e.id == name)


def _same_step(step: Line, own: Line) -> bool:
    """Does the engine's own action repeat a step the author wrote: nearly the same words, or the same result?"""
    def words(text):
        return re.findall(r"\w+", text.casefold())

    alike = difflib.SequenceMatcher(None, words(step.text), words(own.text)).ratio() >= SAME_STEP
    printed = {step.text[span.start:span.end] for span in step.spans}
    # One or two digits ("3 groups") can be the same by chance. A longer number is the same result.
    return alike or bool(set(step.fact_ids) & set(own.fact_ids)) or any(
        len(re.findall(r"\d", shown)) > 2 and shown in own.text for shown in printed)


# ================================================================ drawings that explain

def report_words(report: ReportSpec, author: _Author) -> str:
    """Everything the author wrote about the report, with its numbers, the way a drawing may quote it."""
    def said(text: str) -> str:
        return author.line(text, "report", strict=False).text

    lines = [report.title, *filter(None, [report.subtitle]), "", "What one row of each table is:"]
    lines += [f"- {name}: {table.row_meaning}" for name, table in report.tables.items() if table.row_meaning]
    lines += ["", "What is measured:", *(f"- {label}" for label in dict.fromkeys(report.labels.values()))] if report.labels else []
    for section in report.sections:
        lines += ["", f"[{section.id}] {section.title}"]
        lines += [said(section.headline), *(f"- {said(text)}" for text in section.points)] if section.kind == "given" else [
            section.question, *filter(None, [section.row_meaning])]
    if report.summary:
        lines += ["", "Summary:", said(report.summary.headline), *(f"- {said(text)}" for text in report.summary.points)]
    if report.next_steps:
        lines += ["", "Next steps:", *(f"- {said(step.action)}" + (f", because {said(step.because)}" if step.because else "")
                                       for step in report.next_steps)]
    return "\n".join(lines)


def ask_explanations(report: ReportSpec, parts: list[Part], author: _Author, llm=None) -> tuple[list[Explanation], list[str]]:
    """(drawings that would explain a relation better than the words do, why there is none or not every one). The model is
    asked once, with the whole report before it. Its answer is recorded with those of the first section that uses a model,
    so that a plan or a replay finds it there. A report whose sections use no model gets no such drawing."""
    client = llm
    if client is None:
        inputs = next((part.run.inputs for part in parts if part.run.inputs.llm != "none"), None)
        if inputs is None:
            return [], []
        client = client_for(inputs)
    registry = load_selection_rules().registry
    drawn = {chart.id: registry.get(chart.registry_id).name_en for part in parts for chart in part.charts}
    shown = [f"{part.run.id}: {drawn.get(e.figure_id, 'diagram')}, \"{slide.title_text()}\"" for part in parts for slide in part.slides
             if slide.kind == "evidence" for e in slide.elements if e.kind == "figure"]
    last = report.sections[-1]
    places = {}
    for section in report.sections:
        if section.kind != "given":
            places[section.id] = "a chart of its result, with room for a drawing beside it"
        elif not section.chart_path:
            places[section.id] = "words only" + (", on the closing slide beside the decision; a drawing here takes one more slide and "
                                                 "parts the conclusion from the decision" if section is last and len(report.sections) > 1 else "")
    try:
        return propose_explanations(report_words(report, author), shown, places, client, report.max_slides)
    except LlmError as exc:
        return [], [str(exc).splitlines()[0]]


@dataclass
class Drawing:
    """An explanation with its placed picture and the slide it stands on, as far as that can be made ahead."""

    item: Explanation
    spot: Spot
    planned: PlannedDiagram
    texts: list[str]                        # what the picture says
    slide: Slide | None = None
    chart: tuple[ChartSpec, list[str]] | None = None        # the chart beside it, at the size it has there
    below: Line | None = None               # what the words below say in place of the picture

    @property
    def id(self) -> str:
        return self.planned.scene.id


# ================================================================ the merged deck

class _Assembly:
    """Builds the unified deck: cover, summary, what was checked, the results, what follows from them, appendix.

    Which results get a slide is planned over all sections at once (report_plan.py). What has none is in `self.record`,
    which `compose_report` writes to record/story_plan.json."""

    def __init__(self, report: ReportSpec, parts: list[Part], ledger: FactLedger, profile: DataProfile,
                 colors: dict[str, dict[str, str]], explanations: Iterable[Explanation] = ()):
        self.report, self.parts, self.ledger, self.profile, self.colors = report, parts, ledger, profile, colors
        self.language = report.language
        self.names = list(dict.fromkeys([*_declared_names(report, parts),
                                         *_title_names((part.title for part in parts), report.language)]))
        self.author = _Author.of(report, ledger, profile, self.names)
        self.merged = StoryReport(group_colors=colors)
        self.entries: list[tuple[Slide, list[tuple[str, str]]]] = []    # slide, (section, slide id) of what it is made from
        self.numbers: dict[tuple[str, str], str] = {}           # (section, its own slide id) -> id in this deck
        self.part_of = {part.run.id: part for part in parts}
        self.combined = report.checks == "combined" and len(parts) > 1
        self.stand_in: dict[str, str] = {}                      # chart without a slide -> chart that shows its numbers
        self.reasons: dict[str, str] = {}                       # chart without a slide -> why
        self.record: dict[str, Any] = {"assumptions": [], "further_questions": []}
        self.redrawn: dict[str, list[str]] = {}                 # chart drawn at another size -> the texts in it
        self.explanations = list(explanations)
        self.drawings: list[Drawing] = []                       # those that have a place
        self.room: int | None = None                            # slides a drawing may still add
        self.vital: set[str] = set()                            # limits without which the results are misread (limits)
        self.doubted: dict[str, str] = {}                       # step on an uncertain trend -> the limit it says (with_doubt)
        self.pictured: set[str] = set()                        # facts a reader finds in the pictures of the main part
        self.drawn_facts: dict[str, frozenset[str]] = {}        # chart -> facts whose number a reader finds in it
        self.general: dict[str, set[str]] = {}                  # limits of a method or of any recorded data -> sections (workings)
        self.pressing = 0                                       # steps of the engine that stand in the way of the decision (actions)
        self.unsaid: dict[str, str] = {}                     # step -> the same step with its reason, which a slide gives already
        self.results: list[Slide] | None = None                 # the slides before the closing one, once they are laid out
        self.diagrams = DiagramPlan()                           # every attempt, with its evidence

    def add(self, slide: Slide, *sections: str) -> Slide:
        self.entries.append((slide, [(section, slide.id) for section in sections]))
        return slide

    def content(self, layout: str, title: str, points: list[str], **kwargs) -> Slide:
        slide = slides.content_slide("S00", layout, self.language, title=title, page=1, points=points, **kwargs)
        slides.fit_body(slide, self.language)
        return slide

    def build(self) -> DeckSpec:
        self.name_units()
        self.cover()
        summary = self.summary()
        checks = self.checks_slides() if self.combined else []
        folded = self.last_words()
        summed = [line for e in summary.elements if e.kind == "text" for line in _lines_of(e)]
        closing = self.decision(folded, summed)
        if closing is None:
            folded, closing = None, self.decision(None, [])
        given = [s for s in self.report.sections if s.kind == "given" and s is not folded]

        cited = {scoped_id(name, section) for _, text in self.report.author_texts()
                 for section, name in FACT_REFERENCE.findall(text)}
        evidence: list[Evidence] = []
        for part in self.parts:
            evidence += read_evidence(part, cited, len(evidence))
        self.drawn_facts = {e.figure_id: e.facts for e in evidence}
        drawn = {e.section for e in evidence}
        told = cited | set(summary.fact_ids) | {fid for e in evidence for fid in e.facts}
        answers = {part.run.id: part.answer() for part in self.parts if len(self.parts) > 1 and not (
            set(part.answer().fact_ids) <= told if part.answer().fact_ids else part.run.id in drawn)}
        own_checks = [slide for part in self.parts for slide in self.own_checks(part)] if not self.combined else []
        opened = [s for s in self.report.sections if self.divided()]
        others = len(self.entries) + len(checks) + len(own_checks) + len(given) + len(answers) + len(opened) + 1
        plan = plan_report(evidence, max_slides=self.report.max_slides, other_slides=others)
        self.stand_in = {left.evidence.figure_id: left.shown_by for left in plan.left if left.shown_by}
        self.reasons = {left.evidence.figure_id: left.reason for left in plan.left}
        self.explain(plan.panels, given, folded, self.report.max_slides and self.report.max_slides - plan.needed)
        # The results a reader finds in the pictures of the main part, so that a note does not repeat one (needed_notes).
        self.pictured = self.twins(fid for panel in plan.panels if not panel.appendix for e in panel.pictures for fid in e.facts)
        whole = closing, dict(self.record), folded
        if folded and self.drawing("text", folded.id):          # its words need a slide of their own beside the drawing
            folded, closing = None, self.decision(None, [])

        for slide in checks:
            self.add(slide)
        for index, section in enumerate(self.report.sections):
            part = self.part_of.get(section.id)
            if self.divided():
                self.divider(index, section, part)
            if part is None:
                if section is not folded:
                    self.given(section)
                continue
            for slide in self.own_checks(part) if not self.combined else ():
                self.add(slide, section.id)
            if section.id in answers:           # a result that no picture shows and no text of the author states
                self.add(self.named(answers[section.id], section.title), section.id)
            for panel in list(plan.panels):
                if panel.pictures[0].section == section.id and not panel.appendix:
                    for drawing in [d for d in self.drawings if d.spot.how == "page" and d.spot.panel is panel]:
                        self.add(self.named(drawing.slide, section.title))
                    at, made = plan.panels.index(panel), self.evidence(panel)
                    plan.panels[at:at + 1] = made
                    drawn_now = {e.figure_id for p in made for e in p.pictures}
                    plan.left = [left for left in plan.left if left.evidence.figure_id not in drawn_now]
        self.add(closing)
        self.appendix([panel for panel in plan.panels if panel.appendix])
        most = self.report.max_slides
        # Only now is it known how many slides the results took: two that were to stand side by side may not have fitted.
        for drawing in [d for d in reversed(self.drawings) if d.spot.pages]:
            if most and len(self.entries) > most:
                self.entries[:] = [entry for entry in self.entries if entry[0] is not drawing.slide]
                self.withdraw(drawing, [self.no_room()])
                if drawing.spot.how == "text":              # the conclusion goes back to the closing slide
                    self.entries[:] = [(whole[0], made_of) if slide is closing else (slide, made_of) for slide, made_of in self.entries]
                    self.record.update({name: whole[1][name] for name in ("further_actions", "further_limits")})
                    closing, folded = whole[0], whole[2]
        self.keep_differences({e.figure_id: e for e in evidence})
        for left in plan.left:                      # what the laid out slide says of it
            left.reason = self.reasons.get(left.evidence.figure_id, left.reason)
        for slide, _ in self.entries:
            self.own_intervals(slide)
            self.own_readings(slide)
        self.prove_steps(closing, folded, summed)
        unpaired = phrase(self.language, "unpaired") if "unpaired" in pack(self.language)["templates"] else None
        self.merged.issues += [f"closing slide: no room for a limit that the results depend on: {text}"
                               for text in self.record["further_limits"] if text in self.vital or text == unpaired]
        plan.needed = len(self.entries)
        plan.over = max(0, plan.needed - most) if most else 0
        if plan.over:
            self.merged.issues.append(f"max_slides is {most}, but the report needs {plan.needed} slides: each of them answers a "
                                      "question, was asked for by name, was written by the author or tells what was checked")
        shown = {e.section for panel in plan.panels for e in (*panel.pictures, *panel.stated)} | set(answers)
        self.record = {**plan.as_record(), "sections_without_a_slide": [
            {"section": part.run.id, "answer": part.answer().title_text(), "facts": list(part.answer().fact_ids),
             "shown_by": sorted({self.stand_in[e.figure_id] for e in evidence
                                 if e.section == part.run.id and e.figure_id in self.stand_in})}
            for part in self.parts if part.run.id not in shown], **self.record}
        return self.finish()

    def name_units(self) -> None:
        """Say what counts once in a mean change of the same units ("each station"), where the author named them."""
        words = pack(self.language)["templates"]
        if not {"pair_equal_weight", "pair_equal_weight_named"} <= set(words):
            return
        general = phrase(self.language, "pair_equal_weight")
        for part in self.parts:
            unit = next((unit["one"] for fact in part.ledger.facts if claim_kind(fact) == "pair_change" and (unit := fact.params.get("row_unit"))), None)
            if unit is None or foreign(unit, self.language):
                continue
            named = ascii_minus(phrase(self.language, "pair_equal_weight_named", unit=unit))
            found = [(slide, e) for slide in part.slides for e in slide.elements if e.kind == "text" and general in e.text]
            # The closing slide knows a limit again by its words, so the general ones stay everywhere where one line has no room.
            if all(not e.spans and (e.id != "source" or slides.fits_one_line("source", config.slot(slide.layout, "source"), e.text.replace(
                    general, named), self.language)) for slide, e in found):
                for _, element in found:
                    element.text = element.text.replace(general, named)

    def prove_steps(self, closing: Slide, folded: SectionSpec | None, summed: list[Line]) -> None:
        """Make the closing slide again now that the slides before it are laid out. A step gets the number of the group it names
        where none of them gives it, and what one of them says already goes to the notes (`told_before`)."""
        self.results = [slide for slide, _ in self.entries if slide is not closing and slide.kind != "appendix"]
        again = self.decision(folded, summed)
        if again is None:
            if not self.steps() and any(self.proven(line) is not line for line in self.actions(prove=False)):
                self.merged.issues.append("closing slide: a step names a group, and there is no room for the number behind it")
            return
        self.entries[:] = [(again if slide is closing else slide, made_of) for slide, made_of in self.entries]

    def told_before(self, line: Line) -> bool:
        """Does one slide before the closing one say this already: its results, printed there or in a picture there, and its
        words? Each slide is taken alone, since the words of all of them together hold almost any sentence. A line that only
        gives results needs no words of its own to be told, and one without a result has to be in the sentences of the slide:
        the words of a chart or a source line say nothing about it."""
        for slide in self.results or ():
            if slide.kind not in ("conclusion", "evidence"):
                continue
            texts, known = self.shown_on(slide)
            if not line.fact_ids:
                texts = [e.text for e in slide.elements if e.kind == "text" and e.id not in ("page_number", "kicker", "source")]
            facts = [self.author.facts[fid] for fid in line.fact_ids if fid in self.author.facts]
            if not set(line.fact_ids) <= known or not all(_prints(texts, ascii_minus(number(fact, self.language))) for fact in facts):
                continue
            if not _new_words(line, [Line(text) for text in texts]) or _restates(line, [Line("", list(known))]):
                return True
        return False

    def titled_before(self, line: Line, title: Line) -> bool:
        """Is the number of this line, which this `title` does not give, what one slide of the results has as its own title?"""
        stated = [self.author.facts.get(fid) for fid in line.fact_ids]
        if not stated or None in stated or self.twins(line.fact_ids) & set(title.fact_ids):
            return False
        heads = [_element(slide, "title") for slide in self.results or () if slide.kind == "evidence"]
        return all(any(self.twins([fact.id]) & set(head.fact_ids) and _prints([head.text], ascii_minus(number(fact, self.language)))
                       for head in heads) for fact in stated)

    def shown_on(self, slide: Slide) -> tuple[list[str], set[str]]:
        """(the texts a reader finds on this slide and in its pictures, the facts it states, whichever section found them)."""
        texts, known = [], set(slide.fact_ids)
        for element in slide.elements:
            if element.kind == "text" and element.id != "page_number":
                texts.append(element.text)
                known |= set(element.fact_ids)
            elif element.kind == "figure":
                texts += self.printed_in(element.figure_id)
                known |= self.drawn_facts.get(element.figure_id, frozenset())
        return texts, self.twins(known)

    def printed_in(self, figure_id: str) -> list[str]:
        """The texts of a chart at the size it has in this deck."""
        own = (part.run.story.audit.figures.get(figure_id.removeprefix(f"{part.run.id}_")) for part in self.parts
               if figure_id.startswith(f"{part.run.id}_"))
        return list(self.redrawn.get(figure_id) or next(filter(None, own), ()))

    def proven(self, step: Line) -> Line:
        """The step with the value and the interval of the group it says to start with, unless a slide before it or a picture
        there gives both."""
        for fact in filter(None, map(self.author.facts.get, step.fact_ids)):
            part = self.part_of.get(fact.id.partition(":")[0])
            found = story._leading_group(fact, part.ledger) if part else None
            if not found or found[0].id in self.pictured:
                continue
            lead = found[0]
            segment, shown = ascii_minus(fact_context(lead, self.language)["segment"]), ascii_minus(number(lead, self.language))
            margin = ascii_minus(interval(lead, self.language, with_unit=False))
            # A note whose lines are not bound to their facts one by one leaves them to its slide.
            if segment not in step.text or any(lead.id in {*e.fact_ids, *getattr(slide, "fact_ids", ())} and shown in e.text and margin in e.text
                                               for slide in self.results or () for e in slide.elements if e.kind == "text"):
                continue
            at = step.text.rindex(segment) + len(segment)
            added = f" ({', '.join(filter(None, (shown, ascii_minus(interval(lead, self.language)))))})"
            # Without places for its numbers, like every step of a section: its facts vouch for them.
            return Line(step.text[:at] + added + step.text[at:], list(dict.fromkeys([*step.fact_ids, lead.id])))
        return step

    def divided(self) -> bool:
        return self.report.dividers and len(self.report.sections) > 1

    def named(self, slide: Slide, title: str) -> Slide:
        """Put the section's title above the claim, so that a reader knows which part of the report this is."""
        kicker = _element(slide, "kicker")
        if len(self.report.sections) > 1 and slides.fits_one_line("kicker", config.slot(slide.layout, "kicker"), title,
                                                                  self.language, bold=True):
            kicker.text = ascii_minus(title)
        return slide

    # ------------------------------------------------------------ front

    def sources(self, parts: list[Part]) -> str:
        """The names of the tables, in one line. Like a single run, a name with other digits is not printed."""
        names = " · ".join(dict.fromkeys(part.run.profile.source for part in parts))
        fits = slides.fits_one_line("source", config.slot("evidence", "source"),
                                    config.phrase(self.language, "deck", "source", source=names), self.language)
        if fits and not problems(names, self.ledger, self.profile):
            return names
        return phrase(self.language, "source")

    def cover(self) -> None:
        subtitle = self.report.subtitle
        if subtitle is None:
            times = [part.run.profile.column(part.run.profile.time_field) for part in self.parts
                     if part.run.profile.time_field]
            starts, ends = [c.time_start for c in times if c.time_start], [c.time_end for c in times if c.time_end]
            period = config.phrase(self.language, "deck", "period", start=min(starts)[:10],
                                   end=max(ends)[:10]) if starts and ends else None
            subtitle = " · ".join(filter(None, (period, self.sources(self.parts))))
        self.add(slides.cover_slide("S00", ascii_minus(self.report.title), subtitle=ascii_minus(subtitle)))

    def tag(self, title: str) -> str:
        """A section's title in front of a summary row, or a plain label when it is too long for that column."""
        box = Box(x=0, y=0, width=slides.TAG_WIDTH - 16, height=30)
        fits = slides.fits_one_line("label", box, title, self.language, bold=True)
        return title if fits else config.phrase(self.language, "summary", "finding")

    @staticmethod
    def metric(part: Part, told: set[str]) -> slides.Metric | None:
        """The first card of a section's own summary whose number is a result and is not told already."""
        texts = {e.id: e for e in part.answer().elements if e.kind == "text"}
        for i in range(1, sum(name.endswith("_value") for name in texts) + 1):
            name, value, context = (texts.get(f"card_{i}_{row}") for row in ("name", "value", "context"))
            if value is not None and value.fact_ids[0] not in told and not value.fact_ids[0].startswith("@"):
                return slides.Metric(name.text, value.text, [context.text] if context else [""], value.fact_ids[0],
                                     context.fact_ids[0] if context and context.fact_ids else None)
        return None

    def twins(self, fact_ids: Iterable[str]) -> set[str]:
        """These facts and every fact that states the same result in another section: the rate both of them start from, or
        one difference taken the other way round."""
        known = set(fact_ids)
        keys = {key for part in self.parts for fact in part.ledger.facts if fact.id in known and (key := _result_key(part, fact))}
        return known | {fact.id for part in self.parts for fact in part.ledger.facts if _result_key(part, fact) in keys}

    def compared_metric(self, part: Part, seen: set[str]) -> slides.Metric | None:
        """The card of a section: its comparison, where the question compares two groups, else its own first card."""
        line = _compared(part)
        if line.fact_ids == _element(part.answer(), "title").fact_ids:
            return self.metric(part, seen)
        if line.fact_ids[0] in seen:
            return None
        ledger = FactLedger(facts=list(part.ledger.facts))
        return story._metric(line.text, ledger.get(line.fact_ids[0]), part.run.question, self.language, ledger=ledger)

    def opposite_groups(self) -> tuple[str, Line] | None:
        """(section title, the largest difference in the direction of the whole and the largest against it) when a question
        asks for a breakdown in which both hold: the first is certain, the second is certain or surely differs from the
        whole. The difference over all rows hides that."""
        for part in self.parts:
            whole = _overall(part, _compared(part).fact_ids)
            if whole is None or not whole.value.number:
                continue
            for other in self.parts:
                if other.run.spec.table != part.run.spec.table:
                    continue
                for column in (b.field for b in other.run.question.breakdowns if b.field != whole.focus[0].field):
                    inside = _effects(part, whole, column)
                    along = [f for f in inside if f.value.number * whole.value.number > 0 and _is_clear(f)]
                    against = [f for f in inside if f.value.number * whole.value.number < 0 and (_is_clear(f) or _departs(f, whole))]
                    if along and against:
                        shown = [max(way, key=lambda f: abs(f.value.number)) for way in (along, against)]
                        return other.title, _effects_line(part, whole, column, shown, self.report.labels, self.language)
        return None

    def carried(self, part: Part) -> Line | None:
        """The answer to "in which groups does it differ?" where only a few surely do: the largest of them beside the largest
        of the unclear ones. How many point the same way says less."""
        lead = next((f for f in part.ledger.facts if f.id in _compared(part).fact_ids[:1] and f.type == "F18"), None)
        parted = self.parted_groups(part, lead) if lead else None
        whole = _overall(part, [f.id for f in part.ledger.facts if f.type == "F02" and f.measure == lead.measure]) if parted else None
        if whole is None:
            return None
        along, against, uncertain = parted
        columns = {f.subspace[0].field for side in parted for f in side}
        if against or not along or len(uncertain) < len(along) or len(columns) != 1:
            return None
        return _effects_line(part, whole, columns.pop(), [along[0], uncertain[0]], self.report.labels, self.language)

    def tradeoff(self) -> Line | None:
        """The title of a summary nobody wrote, where the first question gains and another comparison of the same two groups
        loses. "Better" and "worse" need a direction the author stated; without it the title says which way each one moved."""
        def result(part: Part) -> Fact | None:
            fact = _overall(part, _compared(part).fact_ids[:1])
            return fact if fact and _is_clear(fact) else None

        def named(fact: Fact, asked: QuestionSpec) -> str:
            return re.sub(r"\s*\([^()]*\)$", "", local_label(label_for(fact, asked), self.language))

        first = self.parts[0]
        lead = result(first)
        if lead is None:
            return None
        gains = _stated_verdict(first, lead)
        for part in self.parts[1:]:
            other = result(part)
            if other is None or other.measure == lead.measure or (other.focus, other.params["baseline"]) != (
                    lead.focus, lead.params["baseline"]):
                continue
            too = _stated_verdict(part, other)
            if None not in (gains, too) and gains is too:
                continue                                # both better or both worse: nothing is traded
            keys = ("tradeoff_moves", "tradeoff_moves_brief") if None in (gains, too) else ("tradeoff", "tradeoff_brief")
            pair = [(lead, first), (other, part)]
            if gains is False and too:
                pair.reverse()                          # what got better comes first
            moves = ["increase" if fact.value.number > 0 else "decrease" for fact, _ in pair]
            words = {"subject": local_label(lead.focus[0].value, self.language), "label": named(pair[0][0], pair[0][1].run.question),
                     "other": named(pair[1][0], pair[1][1].run.question)}
            known = pack(self.language)["templates"]
            if None in (gains, too):
                if any(key not in known for key in (f"move_{moves[0]}", f"other_move_{moves[1]}")):
                    return None
                words |= {"move": phrase(self.language, f"move_{moves[0]}"), "other_move": phrase(self.language, f"other_move_{moves[1]}")}
            texts = [ascii_minus(phrase(self.language, key, **words)) for key in keys if key in known]
            text = next((text for text in texts if not title_errors(text, self.language)), None)
            return Line(text, [fact.id for fact, _ in pair]) if text else None
        return None

    def headline_metrics(self, title: Line, told: set[str]) -> list[slides.Metric]:
        """A card for every result the author's headline states: these are the numbers a reader should leave with."""
        metrics = []
        for fact_id in dict.fromkeys(span.fact_id for span in title.spans):
            part = next((p for p in self.parts if any(f.id == fact_id for f in p.ledger.facts)), None)
            if part is None or fact_id in told or fact_id.startswith("@"):
                continue
            fact, question = self.author.facts[fact_id], part.run.question
            claim = title.text if len(title.spans) == 1 else template(fact, self.language, question)
            ledger = FactLedger(facts=list(part.ledger.facts))
            metrics.append(story._metric(claim, fact, question, self.language, ledger=ledger))
            for added in ledger.facts[len(part.ledger.facts):]:                 # the sample a card names can be a new sum
                self.ledger.add(added)
        return metrics

    def summary(self) -> Slide:
        """The answer, the numbers that carry it, and rows that add to them. A result is on a card or in a row, never both."""
        summary, most = self.report.summary, config.load_limits()["conclusion"]["max_points"]
        if summary is None and len(self.parts) == 1:
            return self.add(self.parts[0].answer(), self.parts[0].run.id)        # one analysis: its own summary says it all
        if summary:
            title = self.author.line(summary.headline, "summary: headline")
            rows = self.author_rows(summary.points)
            told = set(_facts_of([line for _, line, _ in rows]))
            metrics = self.headline_metrics(title, told)
            # The author chose what matters. Results of other sections stand in only when the headline states no number.
            metrics = metrics or [metric for part in self.parts if (metric := self.metric(part, told))]
            metrics = [*metrics, *self.goal_metrics(told | {m.fact_id for m in metrics})][:most]
        else:
            title, metrics, seen = self.tradeoff() or _compared(self.parts[0]), [], set()
            self.merged.issues.append(_default_headline(self.parts[0], title.text))
            opposite = self.opposite_groups()
            for part in self.parts:
                if metrics and len(metrics) < most:         # after the answer: does it reach the goal of the question?
                    goals = self.goal_metrics(seen)[:most - len(metrics)]
                    metrics += goals
                    seen |= self.twins([m.fact_id for m in goals])
                if opposite and part.title == opposite[0]:  # its row names the groups, a card would only count them
                    continue
                if metrics and not self.is_certain(part):   # a sentence can say that nothing is clear, a large number cannot
                    continue
                if metrics and any(claim_kind(f) == "stretch_jump" for f in map(self.author.facts.get, _compared(part).fact_ids) if f):
                    continue                                # its row has the trends on both sides of the date as well
                metric = self.compared_metric(part, seen)
                if metric and len(metrics) < most:
                    metrics.append(metric)
                    seen |= self.twins([metric.fact_id])
            rows = self.default_rows(metrics, title, most)
        if metrics:
            def drawn(rows):
                return slides.executive_slide(
                    "S00", self.language, title=title.text, page=1, metrics=metrics, fact_ids=title.fact_ids,
                    takeaways=[slides.Takeaway(tag or " ", line.text, role=role) for tag, line, role in rows],
                    source=self.sources(self.parts))

            slide = drawn(rows)
            shown = sum(e.id.endswith("_value") for e in slide.elements)
            if summary is None and rows and (goals := self.goals_without_a_card(metrics, title, shown)):
                first, _, role = rows[0]
                rows = [(first, goals[0], role), *(("" if tag == first else tag, *rest) for tag, *rest in rows)][:most]
                slide = drawn(rows)
            if shown < len(metrics):
                self.merged.issues.append(f"summary: {shown} of {len(metrics)} number cards fit")
            for i, (_, line, _) in enumerate(rows, 1):
                _bind(_element(slide, f"takeaway_{i}_text"), [line])
        else:
            slide = self.content("conclusion", title.text, [line.text for _, line, _ in rows], fact_ids=title.fact_ids,
                                 source=self.sources(self.parts))
            _bind(_element(slide, "body"), [line for _, line, _ in rows])
        slide.elements[:] = [e for e in slide.elements if getattr(e, "text", "") != " "]
        _bind(_element(slide, "title"), [title])
        slide.fact_ids = _facts_of([title, *(line for _, line, _ in rows)])
        self.state_basis(slide, [title, *(line for _, line, _ in rows)])
        return self.add(slide)

    def is_certain(self, part: Part) -> bool:
        """Is the answer of this section told apart from no effect, as far as it has an interval that could say so?"""
        value = next((f.value for f in part.ledger.facts if f.id in _compared(part).fact_ids[:1]), None)
        null = None if value is None or None in (value.ci_low, value.ci_high) or value.unit == "%" else 0
        return null is None or not value.ci_low <= null <= value.ci_high

    def goal_gaps(self) -> list[tuple[Part, Fact]]:
        """How far a result is from the goal its question states, each once."""
        found, seen = [], set()
        for part in self.parts:
            for fact in part.ledger.facts:
                if fact.type == "F03" and fact.params.get("goal") is not None and not fact.subspace and fact.id not in seen:
                    seen |= self.twins([fact.id])
                    found.append((part, fact))
        return found

    def goal_metrics(self, told: set[str]) -> list[slides.Metric]:
        return [story._metric(template(fact, self.language, part.run.question), fact, part.run.question, self.language,
                              ledger=FactLedger(facts=list(part.ledger.facts)))
                for part, fact in self.goal_gaps() if fact.id not in told]

    def goals_without_a_card(self, metrics: list[slides.Metric], title: Line, shown: int) -> list[Line]:
        """How far a goal is, in words, where its card found no room. The cards of the title's own results come first."""
        cards = sorted(metrics, key=lambda metric: metric.fact_id not in title.fact_ids)
        dropped = {metric.fact_id for metric in cards[shown:]}
        return [self.sentence(part, fact) for part, fact in self.goal_gaps() if fact.id in dropped]

    def sentence(self, part: Part, fact: Fact) -> Line:
        """A fact in the words of the slide that leads with it, else in the engine's own sentence."""
        pages = (Line.of(_element(slide, "title")) for slide in part.slides if slide.kind in ("evidence", "appendix"))
        if own := next((line for line in pages if line.fact_ids[:1] == [fact.id]), None):
            return own
        text = ascii_minus(template(fact, self.language, part.run.question))
        # A sentence on a goal states the goal and the size of the gap as well: all of them come from its one fact.
        alone = fact.params.get("goal") is not None or text.count(ascii_minus(number(fact, self.language))) != 1
        return Line(text, [fact.id]) if alone else _printed(text, [fact], self.language)

    def state_basis(self, slide: Slide, lines: list[Line]) -> None:
        """Say in the source line what each share on a slide without a picture is a share of ("45.0% (180 of 400)"). A share
        of the cases that went on is else read as a share of all of them. As many sentences as the line has room for, in their
        order: one sentence that compares two shares gets the basis of both or of none. The names of the files make room."""
        told, printed = [], set()                   # what each sentence needs
        for line in lines:
            shares = []
            for fact in (self.author.facts[fid] for fid in line.fact_ids if fid in self.author.facts):
                shown, counts = ascii_minus(number(fact, self.language)), share_counts(fact)
                # The moves between two states count their cases, which are all rows of their section.
                rows = self.author.facts.get(f"@rows_analysed.{fact.id.partition(':')[0]}") if "cases" in fact.params else None
                every = rows is not None and fact.value.unit == "%" and rows.value.number == fact.value.n
                if not (counts or every) or shown not in line.text or shown in printed:
                    continue
                whole = f"{counts[1] if counts else fact.value.n:,}"
                if not _prints([other.text for other in lines], whole):
                    printed.add(shown)
                    basis = (phrase(self.language, "basis_counts", part=f"{counts[0]:,}", whole=whole) if counts else
                             f"({config.phrase(self.language, 'deck', 'sample_size', n=whole)})")
                    shares.append(_printed(f"{shown} {basis}", [fact] if counts else [fact, rows], self.language))
            if shares:
                told.append(shares)
        element = next((e for e in slide.elements if e.id == "source"), None)
        slot = config.slot(slide.layout, "source")
        plain = Line(config.phrase(self.language, "deck", "source", source=phrase(self.language, "source")))
        heads = [[Line.of(element)], [plain]] if element else [[]]
        for count, head in product(range(len(told), 0, -1), heads):
            line, *others = [*head, *(share for shares in told[:count] for share in shares)]
            for share in others:
                line = line.then(" · ", share)
            if slides.fits_one_line("source", slot, line.text, self.language):
                if element is None:
                    element = slides._text("source", "source", slot, line.text, color=config.color("text_secondary"))
                    slide.elements.append(element)
                elif head == [plain] and element.text != plain.text:
                    slide.notes = "\n".join(filter(None, [slide.notes, element.text]))
                element.text = line.text
                _bind(element, [line])
                return

    def author_rows(self, points: list[str]) -> list[tuple[str, Line, str]]:
        """(tag, line, role) of each point the author wrote, under the title of the first section it refers to. A point
        that refers to no result can be a condition as well as a reason, so it gets no name."""
        titles, rows = {part.run.id: part.title for part in self.parts}, []
        for i, text in enumerate(points, 1):
            named = FACT_REFERENCE.search(text)
            rows.append((self.tag(titles[named.group(1)]) if named else "", self.author.line(text, f"summary: point {i}"), "body"))
        return rows

    def default_rows(self, metrics: list[slides.Metric], title: Line, most: int) -> list[tuple[str, Line, str]]:
        """What the cards do not say: answers without a card, then other evidence, the next decision and a caveat."""
        told = self.twins([*title.fact_ids, *(fid for m in metrics for fid in (m.fact_id, m.context_fact_id) if fid)])
        rows: list[tuple[str, Line, str]] = []
        if opposite := self.opposite_groups():
            rows.append((self.tag(opposite[0]), opposite[1], "body"))
            told |= self.twins(opposite[1].fact_ids)
        for part in self.parts:
            answer = _compared(part)
            if opposite and part.title == opposite[0]:
                continue
            if not answer.fact_ids or set(answer.fact_ids) & told:
                continue
            if len(rows) == most:
                self.merged.issues.append(f"{part.title}: the summary has no room for its answer")
                continue
            told |= self.twins(answer.fact_ids)
            lead = self.author.facts.get(answer.fact_ids[0])
            answer = self.carried(part) or answer
            periods = _other_periods(part, lead) if lead else []
            if len(periods) == 2 and claim_kind(lead) == "stretch_jump":
                answer, periods = answer.then(" · ", _both_sides(periods, self.language, self.author.facts, "period")), []
                told |= self.twins(answer.fact_ids)
            for other in periods:                    # "until June nothing clear, from July a fall"
                name = _without_units(local_label(label_for(other, part.run.question), self.language))
                said = _with_period(self.sentence(part, other), self.author.facts, self.language)
                answer = answer.then(" · ", _unnamed(said, name) if name.casefold() in answer.text.casefold() else said)
                told |= self.twins([other.id])
            rows.append((self.tag(part.title), answer, "body"))
        closing = [("decision", line, "action") for line in self.actions()[:1]]
        closing += [("caveat", line, "body") for line in self.limits()
                    if not re.search(r"\d", line.text)][:1]
        for part in self.parts:                      # one more result per section, while the decision and the caveat still fit
            line = next((line for line in self.evidence_lines(part) if not set(line.fact_ids) & told), None)
            if line is not None and len(rows) + len(closing) < most:
                told |= set(line.fact_ids)
                rows.append((self.tag(part.title), line, "body"))
        return [*rows, *((config.phrase(self.language, "summary", key), line, role) for key, line, role in closing)][:most]

    @staticmethod
    def evidence_lines(part: Part) -> list[Line]:
        """The results of a section after its answer, best first: the rows of its own summary, then its slide titles."""
        rows = [e for e in part.answer().elements if re.fullmatch(r"takeaway_\d+_text", e.id) and e.role != "action"]
        pages = [_element(slide, "title") for slide in part.slides if slide.kind == "evidence"]
        return [Line.of(e) for e in (*rows, *pages) if e.fact_ids]

    # ------------------------------------------------------------ sections

    def divider(self, index: int, section: SectionSpec, part: Part | None) -> None:
        if part:
            answer = Line.of(_element(part.answer(), "title"))
            answer = answer if answer.fact_ids else Line(section.question)
        else:
            answer = self.author.line(section.headline, f"section {section.id}: headline")
        names = [s.title for s in self.report.sections]
        first = max(0, min(index - AGENDA_WINDOW // 2, len(names) - AGENDA_WINDOW))
        slide = self.add(slides.section_slide(
            "S00", self.language, badge=f"{index + 1} / {len(names)}", title=ascii_minus(section.title), page=1,
            answer=answer.text, agenda=names[first:first + AGENDA_WINDOW], current=index - first, fact_ids=answer.fact_ids))
        _bind(_element(slide, "answer"), [answer])

    def checks_slides(self) -> list[Slide]:
        """What every result rests on, before the first one: a row for the sections that ran the same tests on one table, with
        those tests, their checks and rows. Where that takes one more page, a table has one row and each test names its sections.
        A check or a count that holds for all sections of a row, or for most, is said once, and a section is named only for
        what is its own.
        The rows are those with a value of the outcome the answer is about, a method that covers several tests is called by
        the one that was run, and a warning about a small group says which group and how small. A method that only describes
        the rows is in the notes."""
        fixed = partial(config.phrase, self.language, "deck")
        words = partial(config.phrase, self.language, "methods_table")
        table_words = partial(config.phrase, self.language, "checks_slide")
        header = (words("section"), table_words("method"), fixed("data_and_checks"),
                  config.phrase(self.language, "summary", "rows_label"))

        def cases(name: str, fact: Fact) -> Line:           # "Front Two n = 260", bound to the n of the fact
            shown = f"{fact.value.n:,}"
            text = f"{ascii_minus(local_label(name, self.language))} {fixed('sample_size', n=shown)}"
            start = text.rindex(shown)
            return Line(text, [fact.id], [NumberSpan(start=start, end=start + len(shown), fact_id=fact.id, field="n")])

        def counted(part: Part) -> Line:
            received, analysed = (self.author.facts[f"@rows_{kind}.{part.run.id}"] for kind in ("in_file", "analysed"))
            raw, used = number(received, self.language), number(analysed, self.language)
            lead = next((f for fid in _element(part.answer(), "title").fact_ids
                         if (f := self.author.facts[fid]).method_id and f.measure), None)
            missing = lead.params.get("dropped_missing") if lead else None
            valid = next((f for f in part.ledger.facts if missing and f.measure == lead.measure and f.method_id
                          and f.value.n == analysed.value.number - missing), None)
            if valid is not None:                           # rows without the outcome are in the table, not in the result
                used = f"{valid.value.n:,}"
                text = phrase(self.language, "rows", raw=raw, used=used)
                start, end = text.index(raw), text.index(used, text.index(raw) + len(raw))
                line = Line(text, [received.id, valid.id], [
                    NumberSpan(start=start, end=start + len(raw), fact_id=received.id),
                    NumberSpan(start=end, end=end + len(used), fact_id=valid.id, field="n")])
            elif raw == used and (units := population_line(part.ledger, part.run.profile, self.language, part.run.id)):
                line = _printed(*units, self.language)      # "40 branches in 80 rows": a row is no unit of its own here
            elif raw == used:                               # "24 branches", where the author said what a row is
                named = next((f for f in (lead, *part.ledger.facts) if f and f.params.get("row_unit")), None)
                known = named is not None and not foreign(named.params["row_unit"]["many"], self.language)
                line = _printed(counted_rows(named, used, self.language) if known else used, [analysed], self.language)
            else:
                line = _printed(phrase(self.language, "rows", raw=raw, used=used), [received, analysed], self.language)
            if lead and lead.type == "F18":                 # the parts leave out the rows that belong to none
                for column, split in (lead.params.get("denominator") or {}).get("split", {}).items():
                    inside = self.author.facts.get(scoped_id(f"@used.{lead.measure}.{column}", part.run.id))
                    if split["without_category"] and inside is not None:            # the total the groups add up to
                        line = line.then(" · ", _printed(config.phrase(
                            self.language, "samples", "of_these_by", used=number(inside, self.language),
                            field=local_label(column.replace("_", " "), self.language)), [inside], self.language))
                    empty = self.author.facts.get(scoped_id(f"@no_category.{column}", part.run.id))
                    if split["without_category"] and empty is not None:
                        line = line.then(" · ", _printed(phrase(
                            self.language, "no_category", field=local_label(column.replace("_", " "), self.language),
                            value=number(empty, self.language)), [empty], self.language))
            if lead and lead.focus and any(c.id == "row_independence" for c in part.run.ledger.trust_checks):
                sizes, ids = _group_sizes(part, lead)       # the same cases stand under each group: the rows are no cases
                own = {str(f.focus[0].value): f for f in map(self.author.facts.get, ids)
                       if len(f.focus) == 1 and f.value.n == sizes.get(str(f.focus[0].value))}
                if set(own) == set(sizes):
                    for name in sizes:
                        line = line.then(" · ", cases(name, own[name]))
            return line

        def flagged(part: Part) -> dict[str, Line]:
            labels: dict[str, Line] = {}
            for check in (*part.run.profile.quality_checks, *part.run.ledger.trust_checks):
                if check.status != "attention":
                    continue
                label = Line(story._check_label(check, self.language))
                small = next((f for f in part.ledger.facts if check.id == "sample_size" and len(f.focus) == 1 and not f.subspace
                              and f"{f.focus[0].field}: {f.focus[0].value} with {f.value.n} rows (" in check.detail), None)
                if small is not None:
                    label = label.then(" (", cases(str(small.focus[0].value), small)).then(")", Line(""))
                labels.setdefault(label.text, label)
            return labels

        def by_section(own: dict[str, list[Line]], separator: str) -> list[Line]:
            """What single sections (`own`: by id) add, under their titles: sections that add the same share one entry."""
            alike: dict[tuple[str, ...], list[str]] = {}
            for section, lines in own.items():
                if lines:
                    alike.setdefault(tuple(line.text for line in lines), []).append(section)
            return [Line(f"{titles(sections)}:").then(" ", _joined(own[sections[0]], separator)) for sections in alike.values()]

        def titles(sections: list[str]) -> str:
            return ", ".join(self.part_of[section].title for section in sections)

        def told_once(found: dict[str, dict[str, Line]], separator: str) -> list[Line]:
            """What the sections of one table have (`found`: by id, each entry by its text): on the first line what holds for
            most of them, with the sections it does not hold for, then what single sections add."""
            left, shared = {section: dict(labels) for section, labels in found.items()}, {}
            for text, label in {text: label for labels in found.values() for text, label in labels.items()}.items():
                without = tuple(section for section, labels in found.items() if text not in labels)
                if 2 * len(without) < len(found):
                    shared.setdefault(without, []).append(label)
                    for labels in left.values():
                        labels.pop(text, None)
            common = [_joined(labels, separator).then(" ", Line(table_words("not_in", sections=titles(without)))) if without
                      else _joined(labels, separator) for without, labels in shared.items()]
            return [*([_joined(common, separator)] if common else []),
                    *by_section({section: list(labels.values()) for section, labels in left.items()}, separator)]

        def checked(parts: list[Part]) -> Line:
            lines = told_once({part.run.id: flagged(part) for part in parts}, ", ")
            return Line(fixed("needs_attention")).then(" — ", _joined(lines, "\n")) if lines else Line(fixed("passed"))

        def counted_all(parts: list[Part]) -> Line:
            pieces = {part.run.id: _pieces(counted(part)) for part in parts}
            texts = {section: [piece.text for piece in own] for section, own in pieces.items()}
            shared = {text for own in texts.values() for text in own if 2 * sum(text in other for other in texts.values()) > len(texts)}
            # A count that replaces a shared one is named. A section with nothing in its place would be read as sharing it.
            if any(shared - set(own) and set(own) <= shared for own in texts.values()):
                shared = set.intersection(*map(set, texts.values()))
            common: dict[str, Line] = {}            # with the numbers of the first section that gives them
            for piece in (piece for own in pieces.values() for piece in own if piece.text in shared):
                common.setdefault(piece.text, piece)
            return _joined([*([_joined(list(common.values()))] if common else []), *by_section(
                {section: [piece for piece in own if piece.text not in shared] for section, own in pieces.items()}, " · ")], "\n")

        def tests(part: Part) -> set[str]:
            """The names of the methods that give a test or an interval, as the methods of the section name them."""
            ids = {fact.method_id for fact in part.ledger.facts if fact.value.ci_low is not None or fact.params.get("p_value") is not None
                   or fact.params.get("lower_loa") is not None}
            results = [result for result in part.run.analysis.results if result.method_id in ids]
            return {name for name, *_ in story._methods(SimpleNamespace(results=results), part.run.ledger, part.run.profile, self.language)}

        def tests_run(part: Part) -> dict[str, str]:
            """{name of a family of tests: its name with the tests that were run}, where the results record which they were."""
            def plain(text):
                return re.sub(r"[\W_]", "", text).casefold()

            recorded: dict[str, set[str]] = {}
            for fact in part.ledger.facts:
                if fact.method_id:
                    chosen = [v for v in map(fact.params.get, ("adjustment", "penalty")) if isinstance(v, str)]
                    chosen += [name for key, name in (("lower_loa", "Bland-Altman"), ("icc_a1", "ICC"))      # the statistic of
                               if fact.params.get(key) is not None]                                          # one test only
                    recorded.setdefault(fact.method_id, set()).update(map(plain, chosen))
            made = {}
            for method_id, chosen in recorded.items():
                method = story.load_method_registry().get(method_id) if chosen else None
                ran = ", ".join(name for name in method.name_en.split(", ") if plain(name) in chosen) if method else ""
                if ran:
                    family = getattr(method, f"name_{self.language}")
                    made[family[:1].upper() + family[1:]] = ran if ran in family else f"{family} ({ran})"
            return made

        shown, told = {}, {}                                    # section -> its tests, what the notes say of it
        for part in self.parts:
            run, tested = tests_run(part), tests(part)
            names = [run.get(name, name) for name, _, role in part.methods if name in tested and role.startswith(words("main"))]
            if loose := [fact for fact in part.ledger.facts if fact.params.get("unpaired_repeat")]:
                # The method would have tested the difference. Here it gives the interval of each group at most.
                names = [*([table_words("group_interval")] if any(f.value.ci_low is not None for f in loose) else []),
                         table_words("not_tested")]
            shown[part.run.id] = list(dict.fromkeys(names)) or [table_words("no_method")]
            detail = [slide.notes for slide in part.slides if slide.kind == "checks" and slide.notes]
            told[part.run.id] = "\n".join([part.title, *detail, *(" — ".join((run.get(name, name), *row)) for name, *row in part.methods)])

        def methods_of(parts: list[Part]) -> str:
            """The tests of these sections, those of the same sections in one line under their titles."""
            users = {name: tuple(p.run.id for p in parts if name in shown[p.run.id]) for part in parts for name in shown[part.run.id]}
            lines = []
            for sections in dict.fromkeys(users.values()):
                names = " · ".join(name for name, own in users.items() if own == sections)
                lines.append(names if len(sections) == len(parts) else f"{titles(list(sections))}: {names}")
            return "\n".join(lines)

        def drawn(key: Callable[[Part], Any]) -> list[Slide]:
            """The pages of the table with one row for all sections of the same `key`."""
            groups: dict[Any, list[Part]] = {}
            for part in self.parts:
                groups.setdefault(key(part), []).append(part)
            rows = []
            for parts in groups.values():
                count, status = counted_all(parts), checked(parts)
                rows.append((("\n".join(part.title for part in parts), methods_of(parts), status.text, count.text), status, count))
            return pages(rows, ["\n\n".join(told[part.run.id] for part in parts) for parts in groups.values()])

        def pages(rows: list[tuple[tuple[str, ...], Line, Line]], notes: list[str]) -> list[Slide]:
            made, title = [], config.phrase(self.language, "checks_slide", "title")
            while rows:
                slide, placed = slides.methods_slide("S00", self.language, title=title, page=1, header=header,
                                                     rows=[texts for texts, _, _ in rows])
                for i, (_, status, count) in enumerate(rows[:placed], 1):
                    for name, line in ((f"row_{i}_3", status), (f"row_{i}_4", count)):
                        cell = _element(slide, name)            # a table without room runs the lines of a cell on
                        _bind(cell, [line if cell.text == line.text else _joined(_pieces(line, "\n"))])
                slide.kind, slide.fact_ids = "checks", _facts_of([line for _, *lines in rows[:placed] for line in lines])
                _element(slide, "kicker").text = config.phrase(self.language, "kickers", "checks")
                slide.notes = "\n\n".join(notes[:placed])
                made.append(slide)
                rows, notes = rows[placed:], notes[placed:]
            return made

        by_tests, by_table = drawn(lambda part: (part.run.spec.table, frozenset(shown[part.run.id]))), drawn(lambda part: part.run.spec.table)
        return by_tests if len(by_tests) <= len(by_table) else by_table

    def own_checks(self, part: Part) -> list[Slide]:
        """The checks of a section as it shows them itself, less those another section showed for the same table."""
        def content(slide):
            return next((e.text for e in slide.elements if e.id == "body"), ""), slide.notes

        before = self.parts[:self.parts.index(part)]
        known = {content(slide) for other in before for slide in other.slides if slide.kind == "checks"}
        return [slide for slide in part.slides if slide.kind == "checks" and content(slide) not in known]

    def evidence(self, panel: Panel) -> list[Panel]:
        """One picture on the slide its section made for it, or two on a slide of their own. Returns the panels as they were
        made: a pair that cannot be drawn side by side, or a result with no room for its words, gets slides of its own."""
        found, sized, first = [self.page(e) for e in panel.pictures], [], panel.pictures[0]
        # The pictures that would only count the groups these two compare. Their shares go first into the source line.
        counts = [e for e in panel.stated if len(found) == 2 and e.aggregation == "count" and (e.table, e.dims) == (first.table, first.dims)]
        counted = [e for e in counts[:1] if self.state_shares(e, found[0][1])]
        for item, (part, slide) in zip(panel.pictures, found):
            if len(found) == 1 and slide.kind in ("evidence", "appendix"):
                self.complete(item, part, slide)
            self.state_all_rows(item, part, slide)
            sized.append(self.state_groups(item, part, slide, alone=len(found) == 1))
            self.state_counts(item, part, slide)
            self.state_excluded(part, slide)
        made, alone = [panel], panel.pictures if len(found) == 1 else []
        if len(found) == 2:
            counted = counts if sized[0] or counted else []
            unsaid = self.pair(panel, *found, counted)
            if unsaid is None:
                made, alone = [], sorted((*panel.pictures, *panel.stated), key=lambda e: e.order)
            elif unsaid:
                made, alone = [Panel(panel.pictures)], unsaid
            for item in counts if unsaid is not None else ():
                self.reasons[item.figure_id] = self.reasons.get(item.figure_id, "") + self.sizes_told(item, self.entries[-1][0], item in counted)
            made += [Panel([e]) for e in alone]
        for item in alone:
            part, slide = self.page(item)
            self.stand_in.pop(item.figure_id, None)
            if any(slide is known for known, _ in self.entries):        # the one summary of a single analysis
                continue
            if item.appendix and len(self.parts) > 1:
                _element(slide, "kicker").text = f"{_element(slide, 'kicker').text} · {part.title}"
            elif not item.appendix:
                if slide.kind == "appendix":        # it stands in the main part for a picture that shows the same numbers
                    slide.kind = "evidence"
                    _element(slide, "kicker").text = config.phrase(self.language, "kickers", "evidence")
                self.named(slide, part.title)
                self.stand_beside(item, part, slide)
            self.add(slide, item.section)
        return made

    def page(self, item: Evidence) -> tuple[Part, Slide]:
        """The slide a picture has in the deck of its own section."""
        part = self.part_of[item.section]
        return part, next(s for s in part.slides if s.id == item.slide_id)

    def complete(self, item: Evidence, part: Part, slide: Slide) -> None:
        """Give the slide of one picture the title and the note a decision needs, as far as its text may grow: the difference
        where the question compares two groups, the groups that go against the whole, the distance to the goal, a share the
        author refers to, and why a difference has no test. A note it had keeps its words and takes the place its result has
        among these. Any other one stays when there is room."""
        old = Line.of(_element(slide, "title"))
        title = self.compared_title(item, part, slide) or old
        had = next((e for e in slide.elements if e.id == "annotation"), None)
        held = [line for line in (_lines_of(had) if had is not None else []) if set(line.fact_ids) - set(title.fact_ids)]
        # A source line that counts the cases of a result does not say the result.
        said = {fid for e in slide.elements if e.kind == "text" and e is not had for fid in e.fact_ids if e.id != "source" or
                (fact := self.author.facts.get(fid)) and _prints([e.text], ascii_minus(number(fact, self.language)))} | set(title.fact_ids)
        needed = [line for line in self.needed_notes(item, part, title) if not line.fact_ids or set(line.fact_ids) - said]
        if title is old and all(any(line.fact_ids and set(line.fact_ids) <= set(own.fact_ids) for own in held) for line in needed):
            return
        # A note keeps its words, unless it tells only a part of what the line does.
        wanted = [form for line in needed for form in (*(own for own in held if set(own.fact_ids) & set(line.fact_ids) and not
                                                         set(own.fact_ids) < set(line.fact_ids)), line)] + held
        for head in dict.fromkeys([title.text, old.text]):
            head, notes, made = title if head == title.text else old, [], None
            for line in wanted:
                # The short form of a note that had room, or the same result in other words.
                if any(line.text in note.text or line.fact_ids and set(line.fact_ids) <= set(note.fact_ids) for note in notes):
                    continue
                if trial := self.noted_slide(slide, head, [*notes, line]):
                    notes, made = [*notes, line], trial
            if made is None and head is not old:            # no note, but a better title
                _bind_text(_element(slide, "title"), head)
                slide.fact_ids = list(dict.fromkeys([*head.fact_ids, *slide.fact_ids]))
                self.hand_over_interval(slide, old, head)
                return
            if made is not None and self.redraw(item, part, slide, made):
                if head is not old:
                    self.hand_over_interval(slide, old, head)
                return

    def hand_over_interval(self, slide: Slide, old: Line, title: Line) -> None:
        """The source line gives the interval of the result in the title. Where another result took its place there, that one
        gives its interval instead, and the interval of a result that is no longer told goes to the notes."""
        source = next((e for e in slide.elements if e.id == "source"), None)
        if source is None or source.spans:
            return
        texts = [e.text for e in slide.elements if e.kind == "text" and e.id in ("title", "annotation")]
        gone = [fact for fact in map(self.author.facts.get, old.fact_ids) if fact and fact.value.ci_low is not None
                and fact.id not in title.fact_ids and not _prints(texts, ascii_minus(number(fact, self.language)))]
        bounds = [ascii_minus(interval(fact, self.language)) for fact in gone]
        pieces = source.text.split(" · ")
        at = [i for i, piece in enumerate(pieces) if any(shown in ascii_minus(piece) for shown in bounds)]
        if not at:
            return
        new = self.author.facts.get(title.fact_ids[0]) if len(title.fact_ids) == 1 else None
        told = [ascii_minus(interval(new, self.language))] if new is not None and new.value.ci_low is not None else []
        told = [text for text in told if not any(text in other for other in texts)]
        for own in dict.fromkeys((tuple(told), ())):
            text = " · ".join([*pieces[:at[0]], *own, *(piece for i, piece in enumerate(pieces) if i > at[0] and i not in at)])
            if slides.fits_one_line("source", config.slot(slide.layout, "source"), text, self.language):
                break
        slide.notes = "\n".join(filter(None, [slide.notes, *(pieces[i] for i in at)]))
        source.text, source.fact_ids = text, list(dict.fromkeys(
            [*(fid for fid in source.fact_ids if fid not in {fact.id for fact in gone}), *([new.id] if own else [])]))

    def own_intervals(self, slide: Slide) -> None:
        """How sure the numbers of a finished slide with a picture are. Every estimate of its title has its interval in the
        words, the picture or the source line, and an interval in the source line says which number it belongs to. A difference
        without a test has the interval of each group there. How to read the chart gives way to them, then the interval of a
        result that the slide does not tell."""
        source = next((e for e in slide.elements if e.id == "source"), None)
        if source is None or slide.kind not in ("evidence", "appendix") or not any(e.kind == "figure" for e in slide.elements):
            return
        said = {e.id: e for e in slide.elements if e.kind == "text" and e.id not in ("source", "page_number", "kicker")}
        words = [ascii_minus(e.text) for e in said.values()]
        seen = [*words, *(ascii_minus(text) for e in slide.elements if e.kind == "figure" for text in self.printed_in(e.figure_id))]

        def estimates(name: str) -> list[Fact]:
            """The results this text gives the number of, as far as they have an interval."""
            element = said.get(name)
            facts = [self.author.facts[fid] for fid in (element.fact_ids if element else ()) if fid in self.author.facts]
            # The two values that a difference is taken from are its basis: how sure the title is, the difference tells.
            compared = {f.measure for f in facts if f.type in ("F02", "F03") and f.value.ci_low is not None}
            return [f for f in facts if f.value.ci_low is not None and not (f.type in ("F01", "F04") and f.measure in compared)
                    and _prints([ascii_minus(element.text)], ascii_minus(number(f, self.language)).lstrip("-"))]

        def owned(fact: Fact) -> Line:
            """The interval with its number, and with what counts as one case where that decides how to read it."""
            base = by_rows.get(fact.id)
            case = {"case": counted_as(base or fact, self.language, period=base is not None)} if base or _by_period(fact, self.author.facts) else {}
            return Line(ascii_minus(phrase(self.language, "estimate_interval_by" if case else "estimate_interval", value=number(
                fact, self.language), interval=interval(fact, self.language, with_unit=False), **case)), [fact.id])

        # What the slide tells of a trend that is unclear by period, wherever it does: the interval of that reading goes with it.
        by_rows = {other.id: fact for e in said.values() for fact in filter(None, map(self.author.facts.get, e.fact_ids))
                   if (other := _by_period(fact, self.author.facts)) and _prints([ascii_minus(e.text)], ascii_minus(number(fact, self.language)).lstrip("-"))}

        titled, below = estimates("title"), estimates("takeaway")
        known = [*titled, *below, *(f for f in map(self.author.facts.get, [*source.fact_ids, *slide.fact_ids]) if f and f.value.ci_low is not None)]
        bare = {ascii_minus(interval(fact, self.language)): fact for fact in reversed(known)}
        # Right under the title an interval is read as the one of the title.
        if titled and (under := said.get("subtitle")) is not None:
            own, parts = ascii_minus(interval(titled[0], self.language)), ascii_minus(under.text).split(" · ")
            if others := [text for text in parts if text in bare and bare[text] not in titled]:
                under.text = " · ".join(dict.fromkeys(own if text in others else text for text in parts))
                under.spans, under.fact_ids = [], list(dict.fromkeys([titled[0].id, *under.fact_ids]))
                slide.notes = "\n".join(filter(None, [slide.notes, *(owned(bare[text]).text for text in others)]))
                seen.append(under.text)
        before = _cut(Line.of(source))
        pieces = [(mark, owned(bare[piece.text]) if piece.text in bare else _stretch_piece(piece, known, words, self.author.facts, self.language)) for mark, piece in before]
        seen += [piece.text for _, piece in pieces]
        extra = [owned(fact) for fact in below if fact not in titled and not _gives_interval(seen, fact, self.language)]
        lead = self.author.facts.get(said["title"].fact_ids[0]) if said["title"].fact_ids else None
        groups = self.untested_groups(lead, seen)
        missing = [*(owned(fact) for fact in titled if not (groups and fact.id in groups.fact_ids or _gives_interval(seen, fact, self.language))),
                   *([groups] if groups else []), *(owned(self.author.facts[name]) for name in by_rows
                                                    if not _gives_interval(seen, self.author.facts[name], self.language))]
        if not missing and not extra and pieces == before:
            return
        guide, size_of = (config.phrase(self.language, "deck", key, **{word: "\0"}).partition("\0")[0].strip()
                          for key, word in (("how_to_read", "text"), ("sample_size", "n")))
        reading = [piece for _, piece in pieces if piece.text.startswith(guide)]
        untold = [piece for _, piece in pieces for fact in known if ascii_minus(interval(fact, self.language)) in piece.text
                  and piece.text != owned(fact).text and not _prints(words, ascii_minus(number(fact, self.language)).lstrip("-"))]
        # The rows on each side of a date, where the text beside the picture has their intervals: a size says less than an interval.
        sized = [piece for (_, piece), (_, old) in zip(pieces, before) if piece.text != old.text and piece.text in old.text]
        periods = [piece for piece in missing if set(piece.fact_ids) & set(by_rows)]       # these decide how the title is read
        # Behind the size of the one table, and at the end of a line about two.
        at = len(pieces) if any("|" in mark for mark, _ in pieces) else 1 + (len(pieces) > 1 and pieces[1][1].text.startswith(size_of))

        def made(new: list[Line], gone: list[Line], form: list[tuple[str, Line]]) -> Line:
            kept = [*form[:at], *((" · ", piece) for piece in new), *form[at:]]
            kept = [(mark, piece) for mark, piece in kept if not any(piece is other for other in gone)]
            line = kept[0][1]
            for mark, piece in kept[1:]:
                line = line.then(mark, piece)
            return line

        tries = [([*missing, *extra], []), ([*missing, *extra], reading), (missing, []), (missing, reading), (missing, [*reading, *untold]),
                 (missing, [*reading, *untold, *sized]), (periods, [*reading, *untold, *sized]), ([], [*reading, *untold])]
        for new, gone in tries:
            line = made(new, gone, pieces)
            if slides.fits_one_line("source", config.slot(slide.layout, "source"), line.text, self.language):
                break
        else:
            return
        if lost := [piece for piece in missing if not any(piece is other for other in new)]:
            self.merged.issues.append(f"no room below the picture for {'; '.join(piece.text for piece in lost)}: {said['title'].text!r}")
        slide.notes = "\n".join(filter(None, [slide.notes, *(piece.text for piece in gone), *(piece.text for piece in missing if piece not in new)]))
        source.text, source.spans = line.text, line.spans
        source.fact_ids = list(dict.fromkeys([*source.fact_ids, *line.fact_ids]))

    def own_readings(self, slide: Slide) -> None:
        """A card or a row of a summary that calls a trend unclear by period gives the interval of that reading, not the one by row."""
        for element in slide.elements if slide.kind == "conclusion" else ():
            if element.kind != "text" or element.role == "source":
                continue
            read = _period_reading(line := Line.of(element), self.author.facts, self.language)
            if read.text == line.text:
                continue
            before = element.model_copy(deep=True)
            _bind_text(element, read)
            element.lines, element.paragraph_starts = [], []
            if not slides._fit_slot(slide, element, self.language):
                slide.elements[slide.elements.index(element)] = before
                self.merged.issues.append(f"summary: no room for the interval that this rests on: {read.text!r}")

    def untested_groups(self, lead: Fact | None, seen: list[str]) -> Line | None:
        """The interval of each of the two groups whose difference could not be tested, unless the slide gives both."""
        if lead is None or not lead.params.get("unpaired_repeat") or not lead.focus:
            return None
        part, column = self.part_of[lead.id.partition(":")[0]], lead.focus[0].field
        groups = {str(f.focus[0].value): f for f in part.ledger.facts if f.type == "F01" and (f.measure, f.subspace) == (lead.measure, lead.subspace)
                  and len(f.focus) == 1 and f.focus[0].field == column and f.value.ci_low is not None}
        if len(groups) != 2 or all(_gives_interval(seen, fact, self.language) for fact in groups.values()):
            return None
        first, second = sorted(groups, key=lambda name: name != str(lead.params.get("baseline")))
        shown = {name: interval(groups[name], self.language) for name in groups}
        return Line(ascii_minus(phrase(self.language, "group_intervals", first=local_label(first, self.language), first_interval=shown[first],
                                       second=local_label(second, self.language), second_interval=shown[second])),
                    [groups[first].id, groups[second].id])

    def compared_title(self, item: Evidence, part: Part, slide: Slide) -> Line | None:
        """What the picture shows, where its title tells the value of one group only or how many subgroups agree."""
        title = _element(slide, "title")
        lead = self.author.facts.get(title.fact_ids[0]) if title.fact_ids else None
        if lead is None:
            return None
        if step := _step_at_date(part, lead):           # what happened at the date comes before how each side of it moved
            line = self.sentence(part, step)
            return line if not title_errors(line.text, self.language) else None
        if not item.compares:
            return None
        if lead.type == "F18" and (parted := self.parted_groups(part, lead)):
            along, against, _ = parted
            if along and against and local_label(against[0].subspace[0].value, self.language) not in title.text:
                line = self.sentence(part, along[0]).then(" · ", self.sentence(part, against[0]))
                return line if not title_errors(line.text, self.language) else None
        if len(title.fact_ids) == 1 and (gap := _difference(part, lead)):
            return self.sentence(part, gap)
        return None

    @staticmethod
    def parted_groups(part: Part, lead: Fact) -> tuple[list[Fact], list[Fact], list[Fact]] | None:
        """(subgroups that certainly follow the whole, those that go against it, uncertain ones), largest first. One whose own
        direction is unclear goes against the whole when it surely differs from it."""
        whole = _overall(part, [f.id for f in part.ledger.facts if f.type == "F02" and f.measure == lead.measure])
        named = {side: set(lead.params.get(side) or ()) for side in ("exceptions", "uncertain", "uncertain_opposite")}
        columns = {name.strip() for name in (lead.breakdown or "").split(",")}
        effects = sorted((f for f in part.ledger.facts if f.type == "F02" and f.measure == lead.measure and len(f.subspace) == 1
                          and f.subspace[0].field in columns and f.method_id == lead.method_id and f.value.number is not None),
                         key=lambda f: -abs(f.value.number))
        sides: tuple[list[Fact], list[Fact], list[Fact]] = ([], [], [])
        for fact in effects:
            name = f"{fact.subspace[0].field} = {fact.subspace[0].value}"
            against = name in named["exceptions"] - named["uncertain"] or (
                name in named["uncertain_opposite"] and whole is not None and _departs(fact, whole))
            sides[1 if against else 2 if name in named["uncertain"] else 0].append(fact)
        return sides if effects else None

    def needed_notes(self, item: Evidence, part: Part, title: Line) -> list[Line]:
        """What a reader of this picture must know besides its title, the most important first."""
        lead = self.author.facts[title.fact_ids[0]] if title.fact_ids else None
        if lead is None:
            return []
        referred = [scoped_id(name, section) for _, text in self.report.author_texts() for section, name in FACT_REFERENCE.findall(text)]
        unit = unit_line(lead, part.ledger, self.language, part.run.question)       # "shares count repair jobs, not machines"
        lines = [Line(text) for text in dict.fromkeys((unit[0], re.split(r": |\. ", unit[0])[0]))] if unit else []     # in full, else in short
        # The subgroup in which the result stands out, where no picture shows its number: in full, else in short.
        split = story.split_lines(_difference(part, lead) or lead, part.ledger, self.language) if item.compares and not lead.subspace else None
        if split and split[1].id not in self.pictured:
            lines += [Line(text, [split[1].id]) for text in split[0]]

        def sure(fact: Fact) -> list[Line]:
            """The sentence with the interval that says how sure it is."""
            said = self.sentence(part, fact)
            if claim_kind(fact) == "stretch_trend" or fact.value.ci_low is None:        # the source line gives each period its interval
                return [said]
            return [Line(ascii_minus(with_interval(said.text, fact, self.language, part.run.question)), said.fact_ids)]

        for fid in dict.fromkeys(referred):
            if fid in item.owed:
                lines += sure(self.author.facts[fid])
        if item.compares and not lead.subspace:
            for gap in (f for f in part.ledger.facts if f.type == "F03" and f.params.get("goal") is not None):
                if gap.measure == item.measure and not gap.subspace and {f.field for f in gap.focus} == item.dims:
                    lines += sure(gap)
        periods = _other_periods(part, lead)
        if claim_kind(lead) == "stretch_jump" and len(periods) == 2:        # the fullest form there is room for
            lines += [_both_sides(periods, self.language, self.author.facts, form) for form in ("full", "period", "")]
        else:
            lines += [form for said in (self.sentence(part, other) for other in periods) for form in (_with_period(said, self.author.facts, self.language), said)]
        if other := _by_period(lead, self.author.facts):        # the title calls it unclear by period: this says how unclear
            key = "stretch_jump_by_period" if claim_kind(lead) == "stretch_jump" else "stretch_by_period"
            lines.append(Line(ascii_minus(phrase(self.language, key, period=counted_as(lead, self.language, period=True), value=number(
                other, self.language), period_interval=interval(other, self.language, with_unit=False))), [other.id]))
        count = next((f for f in part.ledger.facts if f.type == "F18" and f.id in item.facts and "uncertain" in f.params), None)
        if item.basis == "F18" and count and (parted := self.parted_groups(part, count)):
            along, against, uncertain = parted
            few = along if not against and len(uncertain) >= len(along) else []     # most are unclear: these carry the result
            for fact in (*against, *few, *uncertain):
                lines += sure(fact)
        if lead.params.get("unpaired_repeat") and "unpaired" in pack(self.language)["templates"]:
            lines += [Line(text) for text in self.untested(part)]       # why this difference has no margin of error
        return lines

    def counted_units(self, part: Part) -> str:
        """What the cases of this section are called ("orders"), or the general word where nobody said it in this language."""
        named = (fact.params.get(key) for key in ("repeated_units", "row_unit") for fact in part.ledger.facts)
        return next((unit["many"] for unit in named if unit and not foreign(unit["many"], self.language)),
                    config.phrase(self.language, "samples", "cases"))

    def untested(self, part: Part) -> tuple[str, str]:
        """Why the groups of this section have no test of their difference: with what makes them the same cases, and in short."""
        brief = phrase(self.language, "unpaired")
        same = config.phrase(self.language, "decision_and_limits", "same_cases", units=self.counted_units(part))
        return f"{same}. {brief}", brief

    def noted_slide(self, slide: Slide, title: Line, notes: list[Line]) -> Slide | None:
        """The slide with this title and these notes under its picture, or None when the text is too long for that."""
        figure = next(e for e in slide.elements if e.kind == "figure")
        made = slides.content_slide("S00", NOTE_LAYOUT, self.language, title=title.text, page=1, figure_id=figure.figure_id,
                                    figure_alt=figure.alt_text, notes=[line.text for line in notes], source=" ", fact_ids=title.fact_ids)
        if not self.within_budget(made) or not slides.fit_annotation(made, self.language):
            return None
        _bind(_element(made, "title"), [title])
        _bind(_element(made, "annotation"), notes)
        made.fact_ids = _facts_of([title, *notes])
        return made

    def redraw(self, item: Evidence, part: Part, slide: Slide, made: Slide) -> bool:
        """Put the content of `made` on the slide and draw its picture at the size it has there. False when that fails."""
        box, before = _element(made, "figure").box, next(e for e in slide.elements if e.kind == "figure").box
        if (box.width, box.height) != (before.width, before.height):
            chart = _resized(part, item.figure_id, box)
            if chart is None:
                return False
            part.charts[:] = [chart[0] if c.id == chart[0].id else c for c in part.charts]
            self.redrawn[chart[0].id] = chart[1]
        kept = {e.id: e for e in slide.elements if e.id in ("kicker", "source")}
        gone = [e.text for e in slide.elements if e.kind == "text" and e.id in ("title", "subtitle", "annotation")
                and e.text not in _element(made, "title").text + _element(made, "annotation").text]
        slide.elements[:] = [kept.get(e.id, e) for e in made.elements if e.id != "source" or e.id in kept]
        slide.layout, slide.fact_ids = made.layout, list(dict.fromkeys(
            [*made.fact_ids, *(fid for e in slide.elements if e.kind == "text" for fid in e.fact_ids)]))
        slide.notes = "\n".join(filter(None, [slide.notes, *gone]))
        return True

    def state_all_rows(self, item: Evidence, part: Part, slide: Slide) -> None:
        """A picture of the differences between several groups rests on the rows of all of them. Its source line gives the n
        of the difference in the title, so it is replaced where no value is missing and all rows were used."""
        run, source = part.run, next((e for e in slide.elements if e.id == "source"), None)
        lead = self.author.facts.get(_element(slide, "title").fact_ids[0]) if _element(slide, "title").fact_ids else None
        rows = self.author.facts[f"@rows_analysed.{run.id}"]
        if source is None or lead is None or lead.subspace or lead.value.n in (None, rows.value.number):
            return
        periods = _other_periods(part, lead)        # a series in parts: the title is on one of them, the picture shows all
        every = bool(periods) and None not in (sizes := [f.value.n for f in (lead, *periods)]) and sum(sizes) == rows.value.number
        if item.grain < 2 and not every or every and all(
                config.phrase(self.language, "deck", "sample_size", n=f"{size:,}") in source.text for size in sizes):
            return                                  # one group of rows, or the line gives every period its own n already
        groups = [part_.field for part_ in lead.focus]
        columns = [name for name in (lead.measure, lead.breakdown) if name and run.profile.has_column(name)]
        if not every and (len(groups) < 2 or len(set(groups)) > 1 or len(columns) < 2
                          or any(run.profile.column(c).missing_rate for c in columns)):
            return
        printed, whole = (config.phrase(self.language, "deck", "sample_size", n=text)
                          for text in (f"{lead.value.n:,}", number(rows, self.language)))
        if source.text.count(printed) == 1 and not source.spans:
            source.text = source.text.replace(printed, whole)
            source.fact_ids = list(dict.fromkeys([*source.fact_ids, rows.id]))

    def group_shares(self, item: Evidence) -> list[Fact]:
        """The share of every group in a count of the rows, the largest first, or none where they do not add up to all rows."""
        shares: dict[str, Fact] = {}
        for fact in self.part_of[item.section].ledger.facts:
            if fact.type == "F04" and not fact.subspace and len(fact.focus) == 1 and {fact.focus[0].field} == item.dims and share_counts(fact):
                shares.setdefault(str(fact.focus[0].value), fact)
        counts = [share_counts(fact) for fact in shares.values()]
        if len(counts) < 2 or len({whole for _, whole in counts}) != 1 or sum(own for own, _ in counts) != counts[0][1]:
            return []
        return sorted(shares.values(), key=lambda fact: -share_counts(fact)[0])

    def state_shares(self, item: Evidence, slide: Slide) -> bool:
        """Say in the source line the share and the count of every group, which `item` would show in a picture of its own.
        What stands behind the interval there, how it was reckoned, moves to the notes where the line has no room for both."""
        source, shares = next((e for e in slide.elements if e.id == "source"), None), self.group_shares(item)
        if source is None or source.spans or not shares:
            return False
        whole = f"{share_counts(shares[0])[1]:,}"
        told = []
        for fact in shares:
            own = f"{share_counts(fact)[0]:,}"
            basis = f"({own})" if told else phrase(self.language, "basis_counts", part=own, whole=whole)
            told.append(f"{local_label(str(fact.focus[0].value), self.language)} {number(fact, self.language)} {basis}")
        told = ascii_minus(" · ".join(told))
        pieces = source.text.split(" · ")
        size_of = config.phrase(self.language, "deck", "sample_size", n=whole)
        at = pieces.index(size_of) if size_of in pieces else 1
        pieces[at:at + (size_of in pieces)] = [told]
        title = _element(slide, "title")
        lead = self.author.facts.get(title.fact_ids[0]) if title.fact_ids else None
        margin = ascii_minus(interval(lead, self.language)) if lead else ""
        kept = max([at, *(i for i, piece in enumerate(pieces) if margin and margin in piece)])
        # The title says which difference the interval belongs to, so the line can go without the names of its groups.
        bare = [margin if margin and margin in piece else piece for piece in pieces]
        for made, count in product((pieces, bare), range(len(pieces), kept, -1)):
            text = " · ".join(made[:count])
            if slides.fits_one_line("source", config.slot(slide.layout, "source"), text, self.language):
                slide.notes = "\n".join(filter(None, [slide.notes, *(piece for piece in pieces if piece not in text)]))
                source.text, source.fact_ids = text, list(dict.fromkeys([*source.fact_ids, *(fact.id for fact in shares)]))
                return True
        return False

    def sizes_told(self, item: Evidence, slide: Slide, every: bool) -> str:
        """Which groups the slide gives the size of, as the end of the reason why `item` has no picture."""
        if every:
            return ", with the size of every group"
        texts = [e.text for e in slide.elements if e.kind == "text"]
        named = [local_label(str(fact.focus[0].value), self.language) for fact in self.group_shares(item)
                 if _prints(texts, ascii_minus(number(fact, self.language)))]
        return f", which give the size of {', '.join(named)} only" if named else ""

    def state_groups(self, item: Evidence, part: Part, slide: Slide, *, alone: bool = False) -> bool:
        """A picture of a comparison says in its source line how many cases each group has, whichever result leads the slide:
        the difference, or the value of one group. One n leaves open whether it is the total or one group, most of all where
        the same units are counted in every group. A picture that prints the size of every group leaves only their total for the
        line, and next to a picture that stands `alone` a size that all groups share is said once. Returns whether the slide now counts
        every row of the table."""
        title, source = _element(slide, "title"), next((e for e in slide.elements if e.id == "source"), None)
        lead = self.author.facts.get(title.fact_ids[0]) if title.fact_ids else None
        if source is None or source.spans or lead is None or not lead.focus:
            return False
        groups, own = _group_sizes(part, lead)
        rows = self.author.facts[f"@rows_analysed.{part.run.id}"]
        size_of = partial(config.phrase, self.language, "deck", "sample_size")
        totals = (lead.value.n, lead.params.get("n_total"), rows.value.number)
        printed = {size_of(n=f"{int(n):,}") for n in totals if n is not None}
        pieces = source.text.split(" · ")
        at = [i for i, piece in enumerate(pieces) if piece in printed]
        if len(groups) < 2 or len(at) != 1:
            return False
        whole, sizes = sum(groups.values()) == rows.value.number, [f"{n:,}" for n in groups.values()]
        drawing = self.drawing("beside", item.figure_id) if alone else None         # the chart is redrawn beside it
        drawn = [*(drawing.chart[1] if drawing and drawing.chart else self.printed_in(item.figure_id))]
        total = sum(groups.values())
        if total in totals and all(_prints(drawn, shown) for shown in sizes):
            last = f"{total:,}"
            plain = size_of(n=last)
        elif alone and len(set(sizes)) == 1:
            last = sizes[0]
            plain = config.phrase(self.language, "samples", "each_group", size=size_of(n=last))
        else:
            last = sizes[-1]
            plain = " · ".join(f"{ascii_minus(local_label(name, self.language))} {size_of(n=shown)}" for name, shown in zip(groups, sizes))
        pieces[at[0]] = plain
        unit = lead.params.get("row_unit")          # "n = 1,254 repair jobs": what the cases are, said once on the slide
        named = [e.text.casefold() for e in slide.elements if e.kind == "text" and e.id in ("title", "annotation")]
        if unit and not foreign(unit["many"], self.language) and not any(unit["many"].casefold() in text for text in named):
            before, _, after = plain.rpartition(last)
            pieces[at[0]] = before + counted_rows(lead, last, self.language) + after
        # How many cases stand behind each group matters more than how to read the chart, which moves to the notes.
        guide = config.phrase(self.language, "deck", "how_to_read", text="\0").partition("\0")[0].strip()
        brief = [piece for piece in pieces if not piece.startswith(guide)]
        bare = [plain if i == at[0] else piece for i, piece in enumerate(pieces)]
        text = next((line for line in (" · ".join(pieces), " · ".join(brief), " · ".join(bare), " · ".join(p for p in bare if p in (plain, *brief))) if slides.fits_one_line(
            "source", config.slot(slide.layout, "source"), line, self.language)), None)
        if text is None:
            return False
        slide.notes = "\n".join(filter(None, [slide.notes, *(piece for piece in pieces if piece not in text)]))
        source.text, source.fact_ids = text, list(dict.fromkeys([*source.fact_ids, *own, rows.id]))
        return whole

    def state_counts(self, item: Evidence, part: Part, slide: Slide) -> None:
        """Add the cases behind the share of the title ("317 of 540") to the source line, where neither the slide nor its
        picture prints them."""
        title, source = _element(slide, "title"), next((e for e in slide.elements if e.id == "source"), None)
        counts = share_counts(self.author.facts[title.fact_ids[0]]) if len(title.fact_ids) == 1 else None
        if source is None or source.spans or counts is None or title.fact_ids[0] not in source.fact_ids:
            return
        printed, whole = (f"{value:,}" for value in counts)
        said = [e.text for e in slide.elements if e.kind == "text" and e.id != "page_number"]
        size_of = config.phrase(self.language, "deck", "sample_size", n=whole)
        if _prints([*self.drawn_texts(item, part), *said], printed) or source.text.count(size_of) != 1:
            return
        text = source.text.replace(size_of, f"{size_of} {phrase(self.language, 'basis_counts', part=printed, whole=whole)}")
        if slides.fits_one_line("source", config.slot(slide.layout, "source"), text, self.language):
            source.text = text

    def state_excluded(self, part: Part, slide: Slide) -> None:
        """Say in the source line how many rows the comparison leaves out for want of a result, in which group and in which
        months: the n of a group is smaller here than on a slide about another outcome. It comes before how to read the
        chart, which moves to the notes where both do not fit."""
        title, source = _element(slide, "title"), next((e for e in slide.elements if e.id == "source"), None)
        lead = self.author.facts.get(title.fact_ids[0]) if title.fact_ids else None
        if source is None or source.spans or lead is None:
            return
        excluded = excluded_line(lead, part.ledger, part.run.profile, self.language, part.run.id)
        if excluded is None or excluded[1].id in source.fact_ids:       # the line counts them already
            return
        forms, rows = excluded
        guide = config.phrase(self.language, "deck", "how_to_read", text="\0").partition("\0")[0].strip()
        pieces = source.text.split(" · ")
        reading = [piece for piece in pieces if piece.startswith(guide)]
        plain = [piece for piece in pieces if piece not in reading]
        text = next((line for line in (" · ".join(made) for made in ([*plain, forms[0], *reading], *([*plain, form] for form in forms)))
                     if slides.fits_one_line("source", config.slot(slide.layout, "source"), line, self.language)), None)
        if text is None:
            return
        if rows.id not in self.author.facts:
            self.author.facts[rows.id] = rows
        if all(fact.id != rows.id for fact in self.ledger.facts):
            self.ledger.facts.append(rows)
        slide.notes = "\n".join(filter(None, [slide.notes, *(piece for piece in reading if piece not in text)]))
        source.text, source.fact_ids = text, list(dict.fromkeys([*source.fact_ids, rows.id]))

    def drawn_texts(self, item: Evidence, part: Part) -> Iterable[str]:
        return part.run.story.audit.figures.get(item.figure_id.removeprefix(f"{part.run.id}_"), ())

    def pair(self, panel: Panel, left: tuple[Part, Slide], right: tuple[Part, Slide],
             counted: list[Evidence]) -> list[Evidence] | None:
        """Two pictures side by side: the first claim is the title, the second one stands below, and each picture has its
        name above it. The numbers of the `counted` results are in the source line. Returns the results it had no room to state, or None when a picture cannot be drawn at this size as
        well as at its own."""
        names = _panel_names(panel, left, right, self.report.labels)
        apart = panel.pictures[0].table != panel.pictures[1].table       # one claim about two tables: say which is which
        titles, claims = (self.wordings(item, *side) for item, side in zip(panel.pictures, (left, right)))
        below = claims
        if apart:
            titles, below = (self.told_apart(name, lines) for name, lines in zip(names, (titles, claims)))
        chosen = self.pair_words(panel, titles, below, claims if apart else [], names, counted)
        if chosen is None:
            return None
        slide, title, below, unsaid = chosen
        resized, ranges = [], _shared_ranges(panel, (left[0], right[0]))
        for item, (part, _), name, span in zip(panel.pictures, (left, right), ("figure_left", "figure_right"), ranges):
            chart = _resized(part, item.figure_id, _element(slide, name).box, {"value_axis_range": span} if span else {})
            if chart is None:
                return None
            resized.append((part, *chart))
        for part, chart, texts in resized:
            part.charts[:] = [chart if c.id == chart.id else c for c in part.charts]
            self.redrawn[chart.id] = texts
        texts = [_element(s, "source") for _, s in (left, right)]
        source = Line.of(texts[0])
        if texts[1].text != texts[0].text:
            label = config.phrase(self.language, "deck", "source", source="\0").partition("\0")[0]       # said once
            second = Line.of(texts[1])
            if second.text.startswith(label):
                second = Line(second.text[len(label):], second.fact_ids, _shifted(second.spans, -len(label)))
            both = source.then(" | ", second)
            if slides.fits_one_line("source", config.slot(PAIR_LAYOUT, "source"), both.text, self.language):
                source = both
        shown = _element(slide, "source")
        shown.text = source.text
        _bind(shown, [source])
        slide.fact_ids = _facts_of([title, below])
        told = [self.page(e) for e in panel.stated if e not in unsaid]
        slide.notes = "\n\n".join(dict.fromkeys(filter(None, [
            *(s.notes for _, s in (left, right)), *(e.text for e in texts),
            *(line.text for line in (Line.of(_element(s, "title")) for _, s in (left, right, *told))
              if line.text not in f"{title.text} {below.text}")])))
        named = list(dict.fromkeys(part.title for part, _ in (left, right)))
        self.named(slide, " · ".join(named))
        if told:                                # the sections whose results are told in words, where the line has room
            self.named(slide, " · ".join(dict.fromkeys([*(part.title for part, _ in told), *named])))
        self.entries.append((slide,
                             [(part.run.id, s.id) for part, s in (left, right)]))
        return unsaid

    def wordings(self, item: Evidence, part: Part, slide: Slide) -> list[Line]:
        """The claim of a slide, then the same claim in fewer words: without the counts its picture prints anyway, and in the
        engine's own plain sentence."""
        claim = Line.of(_element(slide, "title"))
        lines = [claim]
        if len(claim.fact_ids) != 1:
            return lines
        fact = self.author.facts[claim.fact_ids[0]]
        if counts := share_counts(fact):
            printed, whole = (f"{value:,}" for value in counts)
            tail = " " + phrase(self.language, "basis_counts", part=printed, whole=whole)
            if claim.text.endswith(tail) and _prints(self.drawn_texts(item, part), printed):
                end = len(claim.text) - len(tail)
                lines.append(Line(claim.text[:end], claim.fact_ids, [span for span in claim.spans if span.end <= end]))
        plain = template(fact, self.language, part.run.question)
        if plain.count(ascii_minus(number(fact, self.language))) == 1 and not title_errors(plain, self.language):
            lines.append(_printed(plain, [fact], self.language))
        return lines

    def told_apart(self, name: str, lines: list[Line]) -> list[Line]:
        """The wordings with the name of their picture in front, as far as they stay a readable title that way."""
        named = [line if name.casefold() in line.text.casefold() or not line.fact_ids else Line(name + ":").then(" ", line)
                 for line in lines]
        return [line for line in named if not title_errors(line.text, self.language)] or lines[:1]

    def pair_words(self, panel: Panel, titles: list[Line], belows: list[Line], unnamed: list[Line],
                   names: tuple[str, str], counted: list[Evidence]) -> tuple[Slide, Line, Line, list[Evidence]] | None:
        """(slide, title, line below, results left unsaid) in the first wording that fits. A result without a picture is
        said before the one the right picture shows, unless it is `counted` in the source line. A whole sentence comes
        before the two groups with their difference, and that before a bare number."""
        def joined(lines):
            first, *more = lines
            for line in more:
                first = first.then(" · ", line)
            return first

        # Each step is tried with every wording of the title, the fullest first, before anything more is given up.
        # A step holds (line below, must it stand under the right picture, is it about more than that one, left unsaid) and,
        # where they differ from `names`, the names above the pictures.
        others = [e for e in panel.stated if e not in counted]
        steps = [[*((line, False, False, others) for line in belows),
                  *((line, True, False, others) for line in unnamed)]]      # right under its picture it needs no name
        if belows[0].fact_ids:
            if contrast := self.contrast_of(belows[0]):
                # The line names its measure. Where the name above the picture is too long for that, both take the shorter
                # name that the engine's own sentences use. Only then does the line lean on the name above its picture.
                named = [(names[0], name) for name in dict.fromkeys([names[1], self.column_name(belows[0])]) if name]
                steps += [[(Line(pair[1] + ", ").then("", contrast), False, False, others, pair)] for pair in named]
                steps.append([(contrast, True, False, others)])
            steps.append([(Line(names[1] + ":").then(" ", self.number_of(belows[0])), False, False, others)])
        if panel.stated:
            extra = [self.wordings(e, *self.page(e)) for e in panel.stated]
            full, shortest = [lines[0] for lines in extra], [lines[-1] for lines in extra]
            alone = [[(joined(full), False, True, []), (joined(shortest), False, True, [])]] if others else []
            steps = [[(joined([belows[0], *full]), False, True, []), (joined([belows[-1], *shortest]), False, True, [])],
                     *alone, *steps]
        for title, (below, under, both, unsaid, *other) in (pair for step in steps for pair in product(titles, step)):
            slide = self.pair_slide(panel, title, below, *(other or [names]))
            if slide is None or not self.within_budget(slide):
                continue
            takeaway = _element(slide, "takeaway")
            if under and takeaway.box.x != _element(slide, "figure_right").box.x:
                continue
            if both:                                                    # it is not about the right picture alone
                takeaway.box = config.slot(PAIR_LAYOUT, "takeaway")
            elif below.fact_ids and (margin := interval(self.author.facts[below.fact_ids[0]], self.language, with_unit=False)):
                # An estimate goes with its interval where the line has room for it, under the same picture as before.
                told = Line(ascii_minus(f"{below.text} ({margin})"), below.fact_ids)       # bounds have no number of their own to bind
                sure = self.pair_slide(panel, title, told, *(other or [names])) if margin not in below.text else None
                if sure and self.within_budget(sure) and (not under or _element(sure, "takeaway").box.x == takeaway.box.x):
                    return sure, title, told, list(unsaid)
            return slide, title, below, list(unsaid)
        return None

    def column_name(self, claim: Line) -> str:
        """The measure of this claim as its column names it ("Mean distance"), or "" when that holds a number."""
        name = local_label(label_for(self.author.facts[claim.fact_ids[0]]), self.language)
        return "" if re.search(r"\d", name) else name[:1].upper() + name[1:]

    def number_of(self, claim: Line) -> Line:
        fact = self.author.facts[claim.fact_ids[0]]
        return _printed(ascii_minus(number(fact, self.language)), [fact], self.language)

    def contrast_of(self, claim: Line) -> Line | None:
        """The two groups of a difference and the difference, in the order in which it was taken: "B - A: 1.5 kg"."""
        fact = self.author.facts[claim.fact_ids[0]]
        if fact.type != "F02" or not fact.focus or not fact.params.get("baseline") or not _group_sizes(
                self.part_of[fact.id.partition(":")[0]], fact)[0]:
            return None
        groups = (local_label(str(name), self.language) for name in (fact.focus[0].value, fact.params["baseline"]))
        return Line(ascii_minus(" - ".join(groups)) + ":").then(" ", self.number_of(claim))

    def pair_slide(self, panel: Panel, title: Line, below: Line, names: tuple[str, str]) -> Slide | None:
        """The slide, or None when a text of it does not fit. The line below stands under the picture it is about when it is
        short enough for that."""
        slide = slides.compare_slide("S00", self.language, title=title.text, page=1, takeaway=below.text,
                                     figure_ids=tuple(e.figure_id for e in panel.pictures), source=" ", fact_ids=title.fact_ids)
        if not slides.fits_one_line("annotation", config.slot(PAIR_LAYOUT, "takeaway"), below.text, self.language):
            return None
        _bind(_element(slide, "title"), [title])
        takeaway, right = _element(slide, "takeaway"), config.slot(PAIR_LAYOUT, "figure_right")
        _bind(takeaway, [below])
        half = Box(x=right.x, y=takeaway.box.y, width=right.width, height=takeaway.box.height)
        if slides.fits_one_line("annotation", half, below.text, self.language):
            takeaway.box = half
        for side, name in zip(("left", "right"), names):
            box = _element(slide, f"figure_{side}").box
            label = Box(x=box.x, y=box.y, width=box.width, height=PANEL_LABEL)
            if name:                        # a picture without a name still starts level with the other one
                if not slides.fits_one_line("label", label, name, self.language, bold=True):
                    return None
                slide.elements.append(slides._text(f"name_{side}", "label", label, name, color=config.color("text_primary"), bold=True))
            _element(slide, f"figure_{side}").box = Box(x=box.x, y=box.y + PANEL_LABEL, width=box.width,
                                                        height=box.height - PANEL_LABEL)
        return slide

    def within_budget(self, slide: Slide) -> bool:
        """May this much text stand beside a picture (registry/limits.yaml)?"""
        rule = config.load_limits()["evidence_slide"]
        texts = [e.text for e in slide.elements if e.kind == "text" and e.role not in rule["uncounted_roles"]]
        return story._within_budget(self.language, *texts)

    def words_of(self, section: SectionSpec) -> tuple[Line, list[Line]]:
        return (self.author.line(section.headline, f"section {section.id}: headline"),
                [self.author.line(text, f"section {section.id}: point {i}") for i, text in enumerate(section.points, 1)])

    # ------------------------------------------------------------ drawings that explain

    def explain(self, panels: list[Panel], given: list[SectionSpec], folded: SectionSpec | None, room: int | None) -> None:
        """Give every proposed drawing the first spot where it can be drawn from its evidence and read beside what stands
        there already. One without such a spot stays words, and the record says why."""
        self.room = room
        written, record = {s.id: s for s in (*given, *filter(None, [folded])) if not s.chart_path}, []
        for item in self.explanations:
            taken = {(d.spot.section, d.spot.how, id(d.spot.panel)) for d in self.drawings if d.spot.how != "page"}
            spots = explanation_places(item.places, panels, written.keys() - {folded.id if folded else None},
                                       folded.id if folded else None, home=self.home_of(item, written.values()))
            spots = [spot for spot in spots if (spot.section, spot.how, id(spot.panel)) not in taken]
            why, drawing = [] if spots else ["no slide of these sections has room beside its picture"], None
            if self.room is not None and any(spot.pages > self.room for spot in spots):
                spots = [spot for spot in spots if not spot.pages or spot.pages <= self.room]
                why.append(self.no_room())
            for spot in spots:
                drawing = self.draw_at(item, spot, written.get(spot.section), why)
                if drawing:
                    self.drawings.append(drawing)
                    self.merged.scenes.append(drawing.planned.scene)
                    self.merged.audit.figures[drawing.id] = drawing.texts
                    self.room = self.room if self.room is None else self.room - spot.pages
                    break
            record.append({"name": item.name, "helps": item.reason, "shows": item.conveys, "wanted_in": item.places,
                           "picture": drawing and drawing.id, "section": drawing and drawing.spot.section,
                           "place": drawing and drawing.spot.how, "not_drawn_because": [] if drawing else why})
            if drawing is None:
                self.merged.omitted.append(f"{item.name}: {why[-1]}")
        if record:
            self.record["explanations"] = record

    def no_room(self) -> str:
        return f"it needs a slide of its own, and the results and the conclusion fill the {self.report.max_slides} slides asked for"

    @staticmethod
    def home_of(item: Explanation, written: Iterable[SectionSpec]) -> str | None:
        """The section of the author's text that says most of what the drawing shows."""
        rules = load_grounding()
        quotes = [normalise(quote, rules) for quote in item.quotes()]
        held = {s.id: sum(quote in normalise(" ".join([s.title, s.headline, *s.points]), rules) for quote in quotes) for s in written}
        best = max(held, key=held.get, default=None)
        return best if best is not None and 2 * held[best] > len(quotes) else None

    def drawing(self, how: str, name: str) -> Drawing | None:
        """The drawing in the text of a section, or beside a picture."""
        return next((d for d in self.drawings if d.spot.how == how and name == (
            d.spot.section if how == "text" else d.spot.panel.pictures[0].figure_id)), None)

    def draw_at(self, item: Explanation, spot: Spot, section: SectionSpec | None, why: list[str]) -> Drawing | None:
        """The drawing at this spot, or None; `why` then says what was in the way."""
        if spot.how == "text":
            title, lines = self.words_of(section)
            for layout, kept in self.kept_points(item, lines):
                box = config.slot(layout, "figure")
                if layout == NOTE_LAYOUT:       # the points take the lines they need, the drawing the rest
                    box.height -= max(0, self.strip_height(kept) - config.slot(layout, "annotation").height)
                drawing = self.sketch(item, spot, box, why)
                if drawing is None:
                    continue
                drawing.slide = self.text_slide(section, title, kept, layout, drawing)
                if drawing.slide:
                    drawing.slide.notes = "\n".join(line.text for line in lines if line not in kept)
                    return drawing
                why.append("the words of the slide do not fit beside it")
            return None
        if spot.how == "page":
            drawing = self.sketch(item, spot, config.slot(PAGE_LAYOUT, "figure"), why)
            says = ascii_minus(item.says.strip().removesuffix("."))
            if drawing and (faults := title_errors(says, self.language)):
                why.append(f"its sentence is no title: {', '.join(faults)}")
                return None
            if drawing:
                drawing.slide = slides.content_slide("S00", PAGE_LAYOUT, self.language, title=says, page=1,
                                                     figure_id=drawing.id, figure_alt=item.reason,
                                                     source=f"{self.sources([self.part_of[spot.section]])} · {self.drawn_from()}")
            return drawing
        half = config.slot(PAIR_LAYOUT, "figure_left")
        box = half.model_copy(update={"height": half.height - PANEL_LABEL})
        drawing, picture = self.sketch(item, spot, box, why), spot.panel.pictures[0]
        shorter = None if drawing else item.without_shared_unknown()
        if shorter and self.sketch(item, spot, config.slot(PAGE_LAYOUT, "figure"), []):     # the report says all of it
            if drawing := self.sketch(shorter[0], spot, box, why):
                unknown = wording(self.language, "missing")
                drawing.item, drawing.below = item, Line(f"{ascii_minus(shorter[1])}: {unknown[:1].lower()}{unknown[1:]}")
        if drawing:
            drawing.chart = _resized(self.part_of[picture.section], picture.figure_id, box)
            if drawing.chart is None:
                why.append(f"{picture.figure_id} cannot be read at half its width")
                return None
        return drawing

    def sketch(self, item: Explanation, spot: Spot, box: Box, why: list[str]) -> Drawing | None:
        """The drawing at the size of a slot, with every part of it found in the words of the report."""
        area = Size(width=round(box.width), height=round(box.height))
        own = sum(d.spot.section == spot.section for d in self.drawings)
        decision = decide_explanation(item, size=area, diagram_id=f"{spot.section}_D_explain{own + 1 if own else ''}")
        planned, audit = PlannedDiagram(decision, rejected=None if decision.include else decision.reason), Audit()
        if decision.include:
            try:
                planned.spec, planned.scene, planned.evidence = build_grounded(
                    decision.spec, make_style("default", self.language, area.width, area.height), ledger=self.ledger, profile=None,
                    reference_text=report_words(self.report, self.author), randomized=None, language=self.language)
                heading = [text for text in (item.name, item.says) if problems(text, FactLedger(), self.profile, names=self.names)]
                check_figure(planned.scene, None, FactLedger(), self.profile, self.language, audit, names=self.names)
                if heading or audit.failures:
                    planned.scene, planned.rejected = None, "; ".join([*(f"a number in {t!r}" for t in heading), *audit.failures])
            except GroundingError as exc:
                planned.evidence, planned.rejected = exc.report, str(exc)
            except SpecError as exc:
                planned.rejected = str(exc)
        known = [d for d in self.diagrams.diagrams if d.decision.spec and decision.spec and d.decision.spec.id == decision.spec.id]
        for attempt in known:               # the record keeps the last attempt at each drawing
            self.diagrams.diagrams.remove(attempt)
        self.diagrams.diagrams.append(planned)
        if planned.scene is None:
            why.append(" ".join(planned.rejected.split()))
            return None
        return Drawing(item, spot, planned, audit.figures[planned.scene.id])

    def kept_points(self, item: Explanation, lines: list[Line]) -> list[tuple[str, list[Line]]]:
        """(layout, points that stay in words), the ones to try in order. A drawing across the slide comes first, with the
        points below it that it does not show itself: one whose whole sentence states relations it draws goes to the notes,
        one it only takes a name or a part from says more and stays. Then the same with every point, then a drawing beside all of them."""
        rules = load_grounding()
        quotes = [normalise(quote, rules) for quote in item.relations()]
        told = [line for line in lines if not _covered(normalise(line.text, rules), quotes)]
        strip = [told, lines] if told and len(told) < len(lines) else [lines]
        return [*((NOTE_LAYOUT, kept) for kept in strip), (TEXT_LAYOUT, lines)]

    def strip_height(self, lines: list[Line]) -> int:
        """The height these points take below a drawing that goes across the slide."""
        above, below = config.slot(NOTE_LAYOUT, "figure"), config.slot(NOTE_LAYOUT, "annotation")
        slot = Box(x=below.x, y=above.y, width=below.width, height=above.height)
        return slides._place(slides._text("probe", "annotation", slot, "\n".join(line.text for line in lines), color="#000000",
                                          bullet=len(lines) > 1), self.language) + 2

    def text_slide(self, section: SectionSpec, title: Line, lines: list[Line], layout: str, drawing: Drawing) -> Slide | None:
        """The author's slide with the drawing on it, or None when these points do not fit."""
        source = f"{self.source_of(section)} · {self.drawn_from()}"
        points = [line.text for line in lines]
        slide = slides.content_slide("S00", layout, self.language, title=title.text, page=1, figure_id=drawing.id,
                                     figure_alt=drawing.item.reason, source=source, fact_ids=title.fact_ids,
                                     **({"notes": points} if layout == NOTE_LAYOUT else {"points": points}))
        slide.kind = "conclusion"               # these are the author's words, held to the rules of such a slide
        if layout == NOTE_LAYOUT:
            figure, strip = _element(slide, "figure").box, _element(slide, "annotation").box
            lower = figure.height - drawing.planned.scene.size.height
            figure.height, strip.y, strip.height = figure.height - lower, strip.y - lower, strip.height + lower
            _element(slide, "note_bar").box.y -= lower
            _element(slide, "annotation").bullet = len(lines) > 1
            if not slides.fit_annotation(slide, self.language):
                return None
        else:
            slides.fit_body(slide, self.language)
        _bind(_element(slide, "title"), [title])
        _bind(_element(slide, "annotation" if layout == NOTE_LAYOUT else "body"), lines)
        slide.fact_ids = _facts_of([title, *lines])
        self.named(slide, section.title)
        if section.kicker:
            _element(slide, "kicker").text = section.kicker
        return slide

    def stand_beside(self, item: Evidence, part: Part, slide: Slide) -> None:
        """Put the drawing that explains a chart on the left of it, on the slide the chart has. The words that stood beside
        the chart go below the two. Where they do not fit, the slide stays as it was and the drawing gets its own page."""
        drawing = self.drawing("beside", item.figure_id)
        if drawing is None:
            return
        texts = {e.id: e for e in slide.elements if e.kind == "text"}
        title, notes = Line.of(texts["title"]), _lines_of(texts["annotation"]) if "annotation" in texts else []
        focus = []
        if "focus_value" in texts:
            focus = [Line.of(texts["focus_name"]).then(": ", Line.of(texts["focus_value"])).then(" ", Line.of(texts["focus_context"]))]
        chart, printed = drawing.chart
        notes = [*notes, *([drawing.below] if drawing.below else [])]
        choices = [[*focus, *notes]]
        if focus and _prints([*printed, title.text], texts["focus_value"].text):
            choices.append(notes)           # the large number only repeats what the title or the chart prints
        if "unpaired" in pack(self.language)["templates"]:      # why there is no test stays, in short where words are many
            full, brief = self.untested(part)
            choices += [[Line(brief) if line.text == full else line for line in lines] for lines in choices
                        if any(line.text == full for line in lines)]
        # What no way did tells the ways apart in nothing. It gives way before the drawing that shows how they differ does.
        if drawing.below:
            choices += [[line for line in lines if line is not drawing.below] for lines in choices]
        # The section and the title of the slide name the chart already, so its own name goes first when words are many, then
        # the one of the drawing. What limits the result stays.
        chart_name, heading = re.sub(r"\s*\([^()]*\)$", "", self.report.labels.get(item.measure, "")), ascii_minus(drawing.item.name)
        names = dict.fromkeys([(heading, chart_name), (heading, ""), ("", "")])
        pair = SimpleNamespace(pictures=[SimpleNamespace(figure_id=drawing.id), item])
        made = None
        for lines, pair_names in product(choices, names):
            below = Line("")
            for line in lines:
                below = below.then(" · ", line) if below.text else line
            made = self.pair_slide(pair, title, below, pair_names)
            if made and self.within_budget(made):
                break
            made = None
        if made is None:
            self.own_page(drawing)
            return
        if drawing.below and drawing.below.text not in below.text:
            slide.notes = "\n".join(filter(None, [slide.notes, drawing.below.text]))
            self.merged.omitted.append(f"{drawing.item.name}: no room below the drawing for \"{drawing.below.text}\", which is in the notes")
        if not below.text:
            made.elements = [e for e in made.elements if e.id != "takeaway"]
        _element(made, "figure_left").alt_text = drawing.item.reason
        part.charts[:] = [chart if c.id == chart.id else c for c in part.charts]
        self.redrawn[chart.id] = printed
        kept = {name: texts[name] for name in ("kicker", "source") if name in texts}
        if "source" in kept:
            _bind_text(kept["source"], Line.of(kept["source"]).then(" · ", Line(self.drawn_from())))
        said = " ".join(e.text for e in made.elements if e.kind == "text")
        gone = [e.text for name, e in texts.items() if name.startswith(("focus_", "subtitle", "annotation")) and e.text not in said]
        slide.elements[:] = [kept.get(e.id, e) for e in made.elements if e.id != "source" or "source" in kept]
        slide.layout = made.layout
        slide.notes = "\n".join(filter(None, [slide.notes, *gone]))

    def own_page(self, drawing: Drawing) -> None:
        """Give a drawing that found no room beside its chart a page before it, where the report may still grow."""
        why = ["the words of the chart's slide do not fit below the two"]
        entry = self.withdraw(drawing, why)
        spot, paged = Spot(drawing.spot.section, "page", drawing.spot.panel, 1), None
        if self.room is None or self.room >= spot.pages:
            paged = self.draw_at(drawing.item, spot, None, why)
        else:
            why.append(self.no_room())
        if paged:
            self.room = self.room if self.room is None else self.room - spot.pages
            self.drawings.append(paged)
            self.merged.scenes.append(paged.planned.scene)
            self.merged.audit.figures[paged.id] = paged.texts
            self.add(self.named(paged.slide, self.part_of[spot.section].title))
            entry.update(picture=paged.id, section=spot.section, place="page", not_drawn_because=[])
            self.merged.omitted.pop()

    def keep_differences(self, evidence: dict[str, Evidence]) -> None:
        """What each compared way does differently stays in the report where its drawing found no place: in words below the
        picture of their results, unless a slide or another drawing says it. Where no slide has room, the report names it as
        missing. A difference that the words of the report do not support is no loss."""
        rules = load_grounding()
        for item, entry in zip(self.explanations, self.record.get("explanations", ())):
            ways = ways_apart(item) if entry["picture"] is None else []
            if not ways:
                continue
            told = [normalise(" ".join(e.text for e in slide.elements if e.kind == "text"), rules) for slide, _ in self.entries]
            told += [normalise(" ".join(d.item.quotes()), rules) for d in self.drawings]
            if any(all(not quotes or any(normalise(quote, rules) in text for quote in quotes) for _, _, quotes in ways) for text in told):
                continue
            if self.sketch(item, Spot(item.places[0], "page"), config.slot(PAGE_LAYOUT, "figure"), []) is None:
                continue
            line = Line(ascii_minus("; ".join(f"{name}: {', '.join(steps)}" for name, steps, _ in ways if steps)))
            entry["said_beside"] = next((name for name in (self.say_beside(line, section, evidence) for section in item.places) if name), None)
            if entry["said_beside"] is None:
                self.merged.issues.append(f"{item.name}: no slide has room for how these ways differ, as a drawing or in words: {line.text}")

    def say_beside(self, line: Line, section: str, evidence: dict[str, Evidence]) -> str | None:
        """Put this line below the one picture of a slide of this section. Returns the id of the picture."""
        for slide, _ in self.entries:
            figures = [e.figure_id for e in slide.elements if e.kind == "figure"]
            texts = {e.id: e for e in slide.elements if e.kind == "text"}
            item = evidence.get(figures[0]) if len(figures) == 1 and slide.kind == "evidence" else None
            if item is None or item.section != section or "focus_value" in texts:
                continue
            notes = _lines_of(texts["annotation"]) if "annotation" in texts else []
            made = self.noted_slide(slide, Line.of(texts["title"]), [*notes, line])
            if made and self.redraw(item, self.part_of[section], slide, made):
                return item.figure_id
        return None

    def withdraw(self, drawing: Drawing, why: list[str]) -> dict[str, Any]:
        """Take a drawing out of the deck again and say why. Returns its entry in the record."""
        self.drawings.remove(drawing)
        self.merged.scenes[:] = [scene for scene in self.merged.scenes if scene.id != drawing.id]
        self.merged.audit.figures.pop(drawing.id, None)
        entry = next(e for e in self.record["explanations"] if e["picture"] == drawing.id)
        entry.update(picture=None, section=None, place=None, not_drawn_because=why)
        self.merged.omitted.append(f"{drawing.item.name}: {why[-1]}")
        return entry

    def source_of(self, section: SectionSpec) -> str:
        """What the author names, else the tables whose results the section uses, else all of them."""
        used = {name for text in (section.headline, *section.points) for name, _ in FACT_REFERENCE.findall(text)}
        return section.source or self.sources([p for p in self.parts if p.run.id in used] or self.parts)

    def drawn_from(self) -> str:
        """Where a drawing comes from, after the tables: they hold the results, the drawing shows what the report says."""
        return config.phrase(self.language, "explanations", "drawn_from")

    def given(self, section: SectionSpec) -> None:
        if drawing := self.drawing("text", section.id):
            self.add(drawing.slide)
            return
        title, lines = self.words_of(section)
        every = _facts_of([title, *lines])
        source = self.source_of(section)
        figure = self.given_chart(section, every) if section.chart_path else None
        slide = self.content("conclusion_with_figure" if figure else "conclusion", title.text, [line.text for line in lines],
                             figure_id=figure, source=source, fact_ids=title.fact_ids)
        _bind(_element(slide, "title"), [title])
        _bind(_element(slide, "body"), lines)
        self.named(slide, section.title)
        if section.kicker:
            _element(slide, "kicker").text = section.kicker
        slide.fact_ids = every
        self.add(slide)

    def given_chart(self, section: SectionSpec, fact_ids: list[str]) -> str:
        """Draw the author's own table. It goes into deck_data.xlsx and make_charts.py like every other chart."""
        given = load_spec_file(GivenChart, section.chart_path, f"section {section.id}: chart {section.chart_path.name}")
        item = load_selection_rules().registry.get(given.chart)
        if not item.draw_function:
            raise SpecError(f"section {section.id}: chart {given.chart} cannot be drawn")
        path = section.chart_path.parent / given.data
        table = pd.read_csv(path, encoding="utf-8-sig") if path.is_file() else None
        missing = [path.name] if table is None else [c for c in given.fields.values() if c not in table]
        if missing:
            raise SpecError(f"section {section.id}: chart data {path.name}: not found: {', '.join(missing)}")
        chart = ChartSpec(id=f"{section.id}_C01", registry_id=item.id, draw_function=item.draw_function,
                          fields=given.fields, options={**item.draw_options, **given.options},
                          size=size("conclusion_with_figure"))
        facts = FactLedger(facts=[self.author.facts[fid] for fid in fact_ids])
        reason = check_figure(chart, table, facts, self.profile, self.language, self.merged.audit, sources=[table],
                              group_colors=self.colors, names=self.names)
        if chart.id not in self.merged.audit.figures:
            raise SpecError(f"section {section.id}: the chart could not be drawn: {reason}")
        self.merged.charts.append(chart)
        self.merged.tables[chart.id] = table
        return chart.id

    # ------------------------------------------------------------ back

    def _closing(self, body: str, layout: str, *, alone: bool = False) -> list[Line]:
        """What the sections' closing slides say in one panel, each line under the section(s) it is about.
        The first line of every section comes before any second one, so that no section is left to a later page.
        `alone`: a line that can be read without knowing its section goes without the names of the sections. Only one that
        names a method of the analysis leaves the reader asking whose result it speaks of. The record holds every section."""
        methods = {name for part in self.parts for name, _, _ in part.methods}
        ranked = []
        for part in self.parts:
            lines = [line for slide in part.slides for element in slide.elements
                     if element.kind == "text" and (element.id == body or (element.id == "body" and slide.layout == layout))
                     for line in _lines_of(element)]
            ranked += [(rank, line, part.title) for rank, line in enumerate(lines)]
        told: dict[str, tuple[Line, list[str]]] = {}
        for _, line, title in sorted(ranked, key=lambda item: item[0]):
            told.setdefault(line.text, (line, []))[1].append(title)
        everyone = len(self.parts)
        if alone:
            self.record["limits_by_section"] = [{"text": line.text, "sections": list(dict.fromkeys(titles))}
                                                for line, titles in told.values()]
        return [line if len(titles) == everyone or alone and not any(name in line.text for name in methods)
                else Line(", ".join(dict.fromkeys(titles)) + ":").then(" ", line)
                for line, titles in told.values()]

    def steps(self) -> list[Line]:
        """The steps the author wrote."""
        steps = []
        for i, step in enumerate(self.report.next_steps, 1):
            line = self.author.line(step.action, f"next step {i}", action=True)
            owner = Line(f" ({step.owner})" if step.owner else "")
            if step.because:            # a reason is a claim: it is held to the direction of its facts
                reason = self.author.line(step.because, f"next step {i}: because")
                full = line.then(" - ", reason)
                if self.told_before(reason):
                    self.unsaid[line.then("", owner).text] = full.then("", owner).text
                else:
                    line = full
            steps.append(line.then("", owner))
        return steps

    def actions(self, *, prove: bool = True) -> list[Line]:
        """The author's steps, then the sections' own actions that none of these steps already covers. Once the results are
        laid out, a step that names a group gives the number no slide has (`proven`)."""
        steps = self.steps()
        own = [line for line in self._closing("decision_body", "next_steps") if not any(_same_step(s, line) for s in steps)]
        # What stands in the way of the decision comes first: a goal that is not surely met, a result that got worse, a group
        # that differs from the whole, a trend after the date. Then what follows from a good result, then an unclear one,
        # then an action that fits every question of its kind.
        general = tuple(filter(None, (decision_note(sq, self.language) for part in self.parts
                                      for sq in part.run.question.sub_questions)))
        ranks = [(line, self.urgency(part, line, e.fact_ids), part) for part in self.parts for slide in part.slides
                 for e in slide.elements if e.id == "decision_body" for line in _lines_of(e)]

        def order(line: Line) -> int:
            return 6 if line.text.endswith(general) else min(
                (rank for said, rank, _ in ranks if line.text.endswith(said.text)), default=5)

        def under(line: Line) -> Line:
            """What follows from one result is about one thing: the first section that tells it is enough of a name."""
            said, part = next(((said, part) for said, _, part in ranks if line.text.endswith(f": {said.text}")
                               and line.text.startswith(part.title)), (None, None))
            if part is None or order(line) >= 5:
                return line
            told = Line(f"{part.title}:").then(" ", said)
            return Line(told.text, list(dict.fromkeys([*told.fact_ids, *line.fact_ids])), told.spans)

        ranked = sorted(own, key=order)
        if split := self.split_decision():      # one decision takes the place of the lines that hold half of it each
            line, segment, shown = split
            ranked = [other for other in ranked if not (segment in other.text and _prints([other.text], shown[0])
                                                        or segment in other.text and _prints([other.text], shown[1]))]
        self.pressing = sum(order(line) < 4 for line in ranked)
        if split and not any(_same_step(step, split[0]) for step in steps):
            ranked.insert(sum(order(other) < 2 for other in ranked), split[0])
            self.pressing += 1
        named = [self.with_doubt(line) or under(self.with_facts(line)) for line in ranked]
        if split and "start_with" in pack(self.language)["templates"]:     # the subgroup has a step of its own
            start = ascii_minus(phrase(self.language, "start_with", action="\0", segment=segment)).partition("\0")[2]
            named = [Line(line.text.removesuffix(start), line.fact_ids, line.spans) for line in named]
        return [*steps, *(map(self.proven, named) if prove and self.results is not None else named)]

    def with_facts(self, step: Line) -> Line:
        """A step of a section with the results whose numbers it gives. The list it is from names its facts for all lines
        together, and does not say which line states which."""
        if step.fact_ids:
            return step
        ids = [fact.id for part in self.parts for slide in part.slides for e in slide.elements if e.id == "decision_body"
               and any(step.text.endswith(f": {line}") for line in e.text.split("\n")) for fact in map(self.author.facts.get, e.fact_ids)
               if fact and not fact.id.startswith("@") and _prints([step.text], ascii_minus(number(fact, self.language)))]
        return Line(step.text, list(dict.fromkeys(ids)))

    def doubtful_trends(self) -> list[tuple[Part, Fact, str]]:
        """(section, trend, its limit) for every trend that is clear row by row only."""
        return [(part, fact, ascii_minus(stretch_limit(fact, self.language, part.run.question)))
                for part in self.parts for fact in part.ledger.facts if row_level_only(fact)]

    def with_doubt(self, step: Line) -> Line | None:
        """The step that follows a trend up, with what makes that trend uncertain: the reason to check it. The step then names
        its measure and needs no section. `self.doubted` keeps the limit that this step says, so that it is not said twice."""
        words = partial(phrase, self.language)
        for part, fact, limit in self.doubtful_trends():
            context, per = fact_context(fact, self.language), fact.params["per"]
            told = {"value": number(fact, self.language), "per": per, "stretch": context["stretch"],
                    "every": pack(self.language).get("every", {}).get(per, "")}
            if step.text.endswith(ascii_minus(words("action_stretch_trend", **told))):
                label = local_label(label_for(fact, part.run.question), self.language)
                line = _with_period(Line(ascii_minus(words("closing_trend", label=label, **told)), [fact.id]), self.author.facts, self.language)
                self.doubted[line.text] = _with_period(Line(limit, [fact.id]), self.author.facts, self.language).text
                return line
        return None

    def alike_limit(self, step: Line) -> Line | None:
        """What a step that says with which group to start may not be read as: where the groups do not surely differ from each
        other, the largest one is a place to look and no exception. One that was chosen by several of its results together
        (`split_decision`) was looked for among all groups."""
        alpha = read_registry_yaml("insight", "detectors.yaml")["significance_level"]["value"]
        facts = [fact for fact in map(self.author.facts.get, step.fact_ids) if fact]
        if picked := _picked_group(facts):
            column = picked.subspace[0].field
            field = local_label(self.report.labels.get(column) or column.replace("_", " "), self.language)
            return Line(ascii_minus(config.phrase(self.language, "decision_and_limits", "picked_group", field=field[:1].lower() + field[1:],
                                                  segment=local_label(str(picked.subspace[0].value), self.language))))
        for fact in facts:
            part = self.part_of.get(fact.id.partition(":")[0])
            found = story._leading_group(fact, part.ledger) if part else None
            if not found or (p := found[0].params["interaction_p"]) is None or p < alpha:
                continue
            segment, column = fact_context(found[0], self.language)["segment"], found[0].subspace[0].field
            if ascii_minus(segment) in step.text:
                field = local_label(self.report.labels.get(column) or column.replace("_", " "), self.language)
                label = _without_units(local_label(label_for(fact, part.run.question), self.language))
                return Line(ascii_minus(phrase(self.language, "closing_alike", label=label, field=field[:1].lower() + field[1:],
                                               segment=segment)))
        return None

    def under_title(self, step: Line, title: Line) -> Line:
        """The step on the goal without the numbers that the title above it gives."""
        for fact in (self.author.facts[fid] for fid in title.fact_ids if fid in step.fact_ids and fid in self.author.facts):
            if fact.type != "F03" or fact.params.get("goal") is None or ascii_minus(number(fact, self.language)) not in step.text:
                continue
            name, separator, _ = step.text.partition(": ")
            key = "closing_goal_gap" if story.separated(fact) else "closing_goal_gap_unclear"
            if separator and name in {part.title for part in self.parts}:
                return Line(f"{name}: {phrase(self.language, key)}", step.fact_ids)
        return step

    def split_decision(self) -> tuple[Line, str, tuple[str, str]] | None:
        """(action, subgroup, its two numbers) where one subgroup bears the cost of a change and its gain is not shown there,
        though it is elsewhere: two comparisons of the same groups that no single section sees together. Which way is good
        has to be stated by the author."""
        words = partial(local_label, language=self.language)
        wholes = [(part, whole) for part in self.parts if (whole := _overall(part, _compared(part).fact_ids))]
        columns = {b.field for part in self.parts for b in part.run.question.breakdowns}
        found = []
        for (losing, cost), (winning, gain) in product(wholes, wholes):
            if cost.measure == gain.measure or (cost.focus, cost.params["baseline"]) != (gain.focus, gain.params["baseline"]) or not (
                    _is_clear(gain) and _stated_verdict(winning, gain)):
                continue
            for column in sorted(columns - {gain.focus[0].field}):
                gains = {str(f.subspace[0].value): f for f in _effects(winning, gain, column)}
                shown = {name for name, f in gains.items() if _is_clear(f) and _better(winning, gain, f)}
                found += [(losing, f, winning, gains[name]) for f in _effects(losing, cost, column) if shown
                          and (name := str(f.subspace[0].value)) in gains.keys() - shown
                          and _is_clear(f) and _better(losing, cost, f) is False]
        if not found:
            return None
        losing, cost, winning, gain = max(found, key=lambda item: abs(item[1].value.number))

        def named(part: Part, fact: Fact) -> str:
            return _without_units(words(label_for(fact, part.run.question)))

        segment, printed = words(str(cost.subspace[0].value)), tuple(ascii_minus(number(f, self.language)) for f in (cost, gain))
        text = config.phrase(self.language, "decision_and_limits", "split_switched" if cost.params.get("switched") else "split", segment=segment, change=words(str(cost.focus[0].value)),
                             cost=named(losing, cost), value=printed[0].lstrip("-"), gain=named(winning, gain), other=printed[1],
                             interval=interval(gain, self.language))
        return Line(ascii_minus(text), [cost.id, gain.id]), segment, printed

    def urgency(self, part: Part, line: Line, fact_ids: list[str]) -> int:
        """How much the decision waits for this action of a section, 0 the most. The fact behind it is the one whose number
        it states, else the one whose subgroups it names."""
        def names(fact: Fact) -> bool:
            labels = [*(fact.params.get("exceptions") or ()), *(fact.params.get("uncertain_opposite") or ())]
            return any(local_label(str(label).partition(" = ")[2], self.language) in line.text for label in labels)

        for fact in (f for f in part.ledger.facts if f.id in fact_ids and f.value.number is not None):
            shown = ascii_minus(number(fact, self.language))
            if not _prints([line.text], shown) and not (shown.startswith("-") and _prints([line.text], shown[1:])) and not names(fact):
                continue
            if fact.type == "F03" and fact.params.get("goal") is not None:
                return 0
            if fact.type == "F02" and not fact.subspace and _stated_verdict(part, fact) is False:
                return 1
            if fact.subspace:                   # against the whole, or one more group that follows it
                whole = _overall(part, [f.id for f in part.ledger.facts if f.type == "F02" and f.measure == fact.measure])
                return 2 if whole is None or fact.value.number * whole.value.number < 0 else 4
            if fact.type == "F18" and names(fact):          # groups that go the other way, or that only stay unclear
                return 2 if fact.params.get("exceptions") else 4
            if fact.type == "F08":
                return 3 if fact.params.get("stretch") == "after" else 5
            return 4 if self.is_certain(part) else 5
        return 5

    def limits(self, *findings: Line) -> list[Line]:
        """What limits the results. Of the questions nobody answered, only those the author asked, and only when no other
        section of the same table answers them: the engine's own further questions are no gap in this report. First comes
        what the results cannot show: a cause, and the cases that are missing. Then the `findings` that restrict them and
        what takes back a stated trend, then other limits, how a method worked, and the scope of all recorded data."""
        mark = phrase(self.language, "missing", question="\0").partition("\0")[0]
        lines = [line for line in self._closing("limits_body", "limits", alone=True) if mark not in line.text]
        for part in self.parts:
            run = part.run
            near = [(p, f) for p in self.parts if p.run.spec.table == run.spec.table for f in p.run.plan.figures]
            # The ids of the questions start anew in every section, so another section's "SQ2" is another question.
            asked = [(sq, sq.model_copy(update={"id": f"{run.id}:{sq.id}"}))
                     for sq in open_questions(run.question, run.analysis, run.plan) if sq.source == "user"]
            said = story.open_words(run.plan, run.ledger, run.profile, run.deck.names, self.language)
            if said:                # what the person asked and no fact says, as the section's own closing told it
                lines.insert(0, Line(f"{part.title}: " + phrase(self.language, "missing", question=said)))
            left = [sq for sq, scoped in asked if not any(
                answers_question(fact, scoped, run.question) or on_topic(fact, scoped, run.question)
                for p, f in near if p is not part for fact in [p.run.ledger.get(f.title_fact_id)])]
            if left:
                labels = " · ".join(dict.fromkeys(story.question_label(sq, run.question, self.language) for sq in left))
                lines.insert(0, Line(f"{part.title}: " + phrase(self.language, "missing", question=labels)))
        cause = self.cause_limit(lines)
        explored = f" · {phrase(self.language, 'explored')}"
        if cause is not None and cause.text.endswith(explored):     # two limits: one on the cause, one on how patterns were found
            at = lines.index(cause)
            lines[at:at + 1] = [Line(cause.text.removesuffix(explored), cause.fact_ids), Line(phrase(self.language, "explored"))]
            lines = list({line.text: line for line in lines}.values())
        lines = [self.without_other_column(line) for line in lines]
        doubtful = {text: _with_period(Line(text, [fact.id]), self.author.facts, self.language).text for _, fact, text in self.doubtful_trends()}
        doubts = [Line(text) for text in doubtful.values()]
        lines = [line for line in lines if line.text not in doubtful]
        lines = [line for i, line in enumerate(lines) if not any(        # one count of rows, named with and without its unit
            self.rows_named(line) and _without_units(line.text) == _without_units(other.text) for other in lines[:i])]
        methods = {name for part in self.parts for name, _, _ in part.methods}
        shared = {item["text"]: len(item["sections"]) for item in self.record.get("limits_by_section", ())}
        rows = {line.text: self.rows_named(line) for line in lines}
        missing = {line.text: self.rows_named(line, "@missing.") for line in lines}
        unpaired, internal = self.method_limits()
        cause, undecided = self.cause_limit(lines), self.open_decisions()

        def order(line: Line) -> tuple:
            text, left_out = line.text, rows[line.text]
            place = (0 if text in unpaired                           # the comparison itself could not be tested
                     or any(open_ in text for open_ in undecided)    # or says nothing yet about what was asked
                     else 1 if cause is not None and text == cause.text
                     else 2 if missing[text]                         # results nobody has yet can turn the answer
                     else 3 if mark in text
                     else 6 if self.is_scope(line)
                     else 5 if text in internal or any(name in text for name in methods)
                     else 4)
            return place, -missing[text], bool(left_out), -shared.get(text, 0)

        ranked = sorted(lines, key=order)
        first = sum(order(line)[0] < 3 for line in ranked)
        self.vital = {line.text for line in ranked[:first]}
        self.general = {**{line.text: set() for line in ranked if order(line)[0] > 4}, **self.workings()}
        return [*ranked[:first], *findings, *doubts, *ranked[first:]] or [Line(phrase(self.language, "scope"))]

    def without_other_column(self, limit: Line) -> Line:
        """The limit on missing results without the count of a second column that is empty in the same rows, unless a question
        asks about that column: beside a decision it brings up a measure nobody has heard of. The notes keep the whole line."""
        asked = {measure.field for part in self.parts for measure in part.run.question.measures}
        for part in self.parts:
            for place in (fact.params.get("missing_in") or {} for fact in part.ledger.facts):
                if "also_column" not in place or place["also_column"] in asked:
                    continue
                label = re.sub(r"\s*\([^()]*\)$", "", local_label(str(place["also_label"]).replace("_", " "), self.language))
                told = ascii_minus(config.phrase(self.language, "samples", "also_missing", value=f"{place['also_missing']:,}", label=label))
                if told in limit.text:
                    line = Line(limit.text.replace(told, ""), limit.fact_ids)
                    self.unsaid[line.text] = limit.text
                    return line
        return limit

    def cause_words(self) -> str:
        """Why a difference is no proof of a cause, where the author says that nothing was assigned at random: of one and the
        same cases in every group, or with the columns that form the groups or go with the answer. The general sentence where the sections differ."""
        known = [part for part in self.parts if part.run.inputs.randomized is False]
        same = [part for part in known if any(fact.params.get("unpaired_repeat") for fact in part.ledger.facts)]
        words = partial(config.phrase, self.language, "decision_and_limits")
        if same and len(same) == len(known):
            return words("same_cases_cause")
        columns = dict.fromkeys(name for part in known for name, role in part.run.inputs.column_roles.items() if role == "group")
        # A measure that goes with another one was not assigned either, unless the author says that it was.
        columns |= dict.fromkeys(fact.params["x"] for part in self.parts if columns and not part.run.inputs.randomized
                                 for fact in part.ledger.facts if fact.id in _compared(part).fact_ids and fact.type == "F15" and fact.params.get("x"))
        if same or not columns:
            return phrase(self.language, "closing_random")
        fields = [local_label(self.report.labels.get(name) or name.replace("_", " "), self.language) for name in columns]
        return words("random_groups", field=phrase(self.language, "part_all").join(name[:1].lower() + name[1:] for name in fields))

    def no_margin(self) -> str | None:
        """The limit on two measurements of the same thing that nobody said how far apart they may be, with their names."""
        names = [pair.label for part in self.parts for pair in part.run.inputs.pairs if pair.label and any(
            fact.measure == pair.after and "lower_loa" in fact.params and fact.params.get("agreement_limit") is None
            for fact in part.ledger.facts)]
        named = dict.fromkeys(_without_units(local_label(name, self.language)) for name in names)
        return config.phrase(self.language, "decision_and_limits", "no_margin",
                             names=phrase(self.language, "part_all").join(named)) if named else None

    def workings(self) -> dict[str, set[str]]:
        """{limit that a method states: the sections whose own data gave rise to it}, as the slides word them. One that goes
        with every use of its method, or that tells how the method worked, has none."""
        registry, found = load_method_registry(), {}
        internal = {phrase(self.language, key) for key in _INTERNAL_LIMITS if key in pack(self.language)["templates"]}
        for part in self.parts:
            for result in part.run.analysis.results:
                method = registry.get(result.method_id).implementation
                always = {story._brief(text, self.language, part.ledger) for text in (method.limitations if method else ())} | internal
                for text in result.limitations:
                    said = story._brief(text, self.language, part.ledger)
                    found.setdefault(said, set()).update({part.run.id} - ({part.run.id} if said in always else set()))
        return found

    def needed_limits(self, limits: list[Line], title: Line, steps: list[Line]) -> tuple[list[Line], list[Line]]:
        """(limits this decision needs beside it, those the notes keep). Always needed: what the results are misread without.
        A slide before this one can say the others, or count the rows they leave out. A limit of a method is needed where the
        data gave rise to it and the title or a step rests on a result of that section."""
        if self.results is None:
            return limits, []
        named = {fid.partition(":")[0] for line in (title, *steps) for fid in line.fact_ids}
        named |= {part.run.id for part in self.parts if any(step.text.startswith(f"{part.title}: ") for step in steps)}
        kept = [line for line in limits if line.text in self.vital or not self.limit_told(line) and (
            line.text not in self.general or self.general[line.text] & named)] or limits[:1]
        return kept, [line for line in limits if line not in kept]

    def limit_told(self, limit: Line) -> bool:
        """Does a slide before the closing one give this limit: in its words, in the short form that a note takes (its claim
        without the reason), or as the number of rows left out of the picture there?"""
        if self.told_before(limit):
            return True
        claim, left_out = re.split(r": |\. ", limit.text)[0], self.rows_named(limit)
        short = claim != limit.text and claim not in {part.title for part in self.parts}
        for slide in self.results or ():
            if slide.kind != "evidence":
                continue
            texts, known = self.shown_on(slide)
            if any(limit.text in e.text.split(" · ") for e in slide.elements if e.kind == "text" and e.id == "source"):
                return True             # the whole sentence, below the picture whose result it limits
            counts = (self.author.facts[fid] for fid in known if fid.startswith("@") and fid in self.author.facts)
            if short and any(claim in text for text in texts) or left_out and _prints(texts, f"{left_out:,}") and any(
                    fact.value.number == left_out for fact in counts):
                return True
        return False

    def cause_limit(self, lines: list[Line]) -> Line | None:
        """The limit that says why a difference is no proof of a cause, the most specific one: no group kept the earlier
        state, no comparison group, or groups that the author says were not formed at random."""
        keys = ["stretch_control", "pair_no_control"]
        if any(part.run.inputs.randomized is False for part in self.parts):
            keys.append("random")
        return next((line for key in keys if key in pack(self.language)["templates"]
                     for line in lines if phrase(self.language, key) in line.text), None)

    def method_limits(self) -> tuple[set[str], set[str]]:
        """(limits that say a comparison has no test because its cases are not linked, limits that speak of how a method
        worked and not of what its result means), as the method states them and as the slides word them."""
        unpaired, internal = set(), {phrase(self.language, key) for key in _INTERNAL_LIMITS if key in pack(self.language)["templates"]}
        for part in self.parts:
            loose = {f.method_id for f in part.ledger.facts if f.params.get("unpaired_repeat")}
            for result in part.run.analysis.results:
                (unpaired if result.method_id in loose else internal).update(
                    said for text in result.limitations for said in (text.rstrip("."), story._brief(text, self.language, part.ledger)))
        return unpaired - {config.phrase(self.language, "deck", "unknown_limit")}, internal - unpaired

    def open_decisions(self) -> set[str]:
        """The limits that say the question of a method stays open whatever its numbers are, as the slides word them."""
        return {story._brief(text, self.language, part.ledger) for part in self.parts for result in part.run.analysis.results
                for text in result.limitations if text in LEAVES_DECISION_OPEN}

    def rows_named(self, limit: Line, kind: str = "@") -> int:
        """How many rows this limit says are left out, or 0. A number inside a name ("within 14 days") counts none.
        `kind`: how the ids of the counts begin ("@missing." for rows without a result)."""
        text = _without_all(limit.text, self.names)
        counts = {f"{fact.value.number:,.0f}" for part in self.parts for fact in part.ledger.facts
                  if fact.value.number and (fact.id.startswith(kind) or fact.id.partition(":")[2].startswith(kind))}
        return max((int(shown.replace(",", "")) for shown in re.findall(r"(?<![\d.,-])\d[\d,]*(?![\d.%-])", text) if shown in counts), default=0)

    def is_scope(self, limit: Line) -> bool:
        """Does this limit hold for any report on recorded data, and not for a result of this one?"""
        return any(phrase(self.language, name) in limit.text for name in ("random", "scope", "descriptive")
                   if name in pack(self.language)["templates"])

    def last_words(self) -> SectionSpec | None:
        """The author's last section, when it is text that leads straight to what to do next."""
        last = self.report.sections[-1]
        alone = last.kind == "given" and not last.chart_path and not last.source and not self.divided()
        return last if alone and len(self.report.sections) > 1 else None

    def decision(self, folded: SectionSpec | None, told: list[Line]) -> Slide | None:
        """What to do and what limits the results, on one slide. The author's `folded` section gives it the title and the
        first points, less those that only repeat the summary (`told`). None when these points do not fit."""
        words = partial(config.phrase, self.language, "decision_and_limits")
        actions = self.steps() or self.actions()
        # The result of the whole does not hold in every group: that restricts it, unless the author sums up.
        # A result that the summary gives in full is not said again in the place of a limit.
        opposite = None if folded else self.opposite_groups()
        if opposite and (_repeats(opposite[1], told) or any(opposite[1].text in line.text for line in told)):
            opposite = None
        limits = self.limits(*([Line(f"{opposite[0]}:").then(" ", opposite[1])] if opposite else []))
        title, lines, heading, choices = self.open_point() or Line(words("title")), [], words("limits"), [[]]
        if folded:
            title, lines = self.words_of(folded)
            stated = set(title.fact_ids)
            fresh = [line for line in lines if not _repeats(line, told)]
            # Where the summary sets two results beside each other and this title has one of them, the other stays with it.
            whole = [line for line in lines if line in fresh or not set(line.fact_ids) <= stated and any(
                set(line.fact_ids) & set(other.fact_ids) and (stated - set(line.fact_ids)) & set(other.fact_ids) for other in told)]
            # So does the value of the group that the title holds its own group against. Any other point goes to the notes
            # where one slide before this one gives it.
            beside = [line for line in lines if self.beside_title(line, title)]
            told_alone = [line for line in lines if line not in beside and (self.told_before(line) or self.titled_before(line, title))]
            whole, fresh = ([line for line in lines if line in beside or line in chosen and line not in told_alone] for chosen in (whole, fresh))
            choices = [whole, fresh]
            # Then the points that give the results of the summary in other words, the one with the least of its own first.
            known = [*told, title]
            for line in sorted((line for line in fresh if line not in beside and _restates(line, known)),
                               key=lambda line: len(_new_words(line, known))):
                choices.append([other for other in choices[-1] if other is not line])
        elif not self.steps():
            actions = [self.under_title(line, title) for line in actions]
        most, best = config.load_limits()["bullets"]["max_items"], None
        # What follows from a good or an unclear result waits in the notes while something stands in the way of the decision.
        shown = len(actions) if self.steps() or not self.pressing else self.pressing
        actions, later = actions[:shown], actions[shown:]
        # A step that says why its result is uncertain needs no second doubt about the same data beside it.
        limits, elsewhere = self.needed_limits(limits, title, [step for step in actions[:most] if step.text not in self.doubted])
        for chosen in choices:
            tried = None
            for points, after in self.limit_forms(chosen, limits):
                headed = f"{ascii_minus(folded.title)} · {heading}" if points else heading
                # Each panel holds what it has room for: a long limit on the right costs no step on the left.
                sizes = sorted(product(range(min(most, len(actions)), 0, -1) if actions else [0],
                                       range(min(most, len(points) + len(after) + len(actions)), 0, -1)),
                               key=lambda pair: (-sum(pair), abs(pair[0] - pair[1])))
                slide = None
                for steps, count in sizes:
                    if tried and not tried[0][0] and steps + count <= -tried[0][1]:
                        slide = None                # every size from here on shows no more than the clearer wording did
                        break
                    right = [*points, *self.limits_beside(actions[:steps], after)]
                    if count > len(right):
                        continue
                    slide, fits = slides.decision_slide(
                        "S00", self.language, title=title.text, page=1,
                        decision=slides.Points(words("decision"), [line.text for line in actions[:steps]]),
                        limits=slides.Points(headed, [line.text for line in right[:count]]))
                    if fits:
                        break
                if slide is None or folded and not (fits and count > len(points)):      # a limit belongs on this slide too
                    continue
                key = sum(line.text in self.vital for line in right[count:]), -steps - count
                if tried is None or key < tried[0]:
                    tried = key, slide, right, [line for line in lines if line not in chosen], steps, count
            if tried and (best is None or tried[0][0] < best[0][0]):
                best = tried
            if best and not best[0][0]:     # else what only repeats the summary makes room for what the results depend on
                break
        if best is None:
            return None
        _, slide, right, repeated, steps, count = best
        _bind(_element(slide, "title"), [title])
        _bind(_element(slide, "decision_body"), actions[:steps])
        _bind(_element(slide, "limits_body"), right[:count])
        slide.fact_ids = _facts_of([title, *actions[:steps], *right[:count]])
        self.state_basis(slide, [title, *right[:count]])
        if folded and folded.kicker:
            _element(slide, "kicker").text = folded.kicker
        later = [*actions[steps:], *later]
        own = [line for line in self.actions() if line not in actions and line not in later]
        reasons = [self.unsaid[line.text] for line in (*actions[:steps], *right[:count]) if line.text in self.unsaid]
        slide.notes = "\n".join([*reasons, *(line.text for line in (*repeated, *later, *right[count:], *elsewhere))])
        self.record.update(further_actions=[line.text for line in (*later, *own)],
                           further_limits=[line.text for line in (*right[count:], *elsewhere)])
        return slide

    def beside_title(self, line: Line, title: Line) -> bool:
        """Does this point give the value that a number of the title is held against: the same measure for another group?"""
        def split(fact: Fact) -> tuple:
            return fact.id.partition(":")[0], fact.type, fact.measure, fact.value.unit, str(fact.subspace), [part.field for part in fact.focus]

        ours, theirs = ([self.author.facts[fid] for fid in text.fact_ids if fid in self.author.facts] for text in (line, title))
        return any(own.focus and split(own) == split(other) and own.focus != other.focus for own, other in product(ours, theirs))

    def limit_forms(self, points: list[Line], limits: list[Line]) -> list[tuple[list[Line], list[Line]]]:
        """The points and the limits below them, the clearest wording first and shorter ones after it. A comparison without a
        test has its limit in the same line as its number where a point states one. A limit the results depend on stays one in
        every wording."""
        unpaired, _ = self.method_limits()
        random, brief = phrase(self.language, "random"), phrase(self.language, "unpaired") if "unpaired" in pack(self.language)["templates"] else ""

        def worded(line: Line, change: Callable[[str], str]) -> Line:
            text = change(line.text)
            if text != line.text and line.text in self.vital:
                self.vital.add(text)
            return line if text == line.text else Line(text, line.fact_ids)

        same = next((part for part in self.parts if any(f.params.get("unpaired_repeat") for f in part.ledger.facts)), None)
        undecided, margin = self.open_decisions(), self.no_margin()

        def plain(text: str) -> str:        # only where the author says so is it known that nothing was drawn at random
            return text.replace(random, phrase(self.language, "closing_random")) if text in self.vital else text

        def named(text: str) -> str:        # with the cases, groups and measures of this report
            if text in unpaired and brief and same:
                return self.untested(same)[0]
            if text in undecided and margin:
                return margin
            return text.replace(random, self.cause_words()) if text in self.vital else text

        short = [worded(line, lambda text: brief if brief and text in unpaired else text) for line in limits]
        forms = [(points, [worded(line, named) for line in limits]),
                 (points, [own if line.text in unpaired else worded(line, named) for line, own in zip(limits, short)]),
                 (points, [worded(line, plain) for line in short]), (points, short)]
        loose = {(part.run.id, f.method_id) for part in self.parts for f in part.ledger.facts if f.params.get("unpaired_repeat")}
        at = next((i for i, line in enumerate(points) for fact in filter(None, map(self.author.facts.get, line.fact_ids))
                   if (fact.id.partition(":")[0], fact.method_id) in loose), None)
        if brief and at is not None and any(line.text in unpaired for line in limits):
            joined = Line(points[at].text.rstrip("."), points[at].fact_ids, points[at].spans).then(". ", Line(brief))
            rest = [line for line in limits if line.text not in unpaired]
            forms += [([*points[:at], joined, *points[at + 1:]], after)
                      for after in ([worded(line, named) for line in rest], [worded(line, plain) for line in rest], rest)]
        return list({tuple(line.text for line in (*above, *after)): (above, after) for above, after in reversed(forms)}.values())[::-1]

    def limits_beside(self, steps: list[Line], limits: list[Line]) -> list[Line]:
        """The limits beside these steps: without one that a step says itself, and with what a step may not be read as."""
        said = {self.doubted.get(step.text) for step in steps}
        added = list({line.text: line for step in steps if (line := self.alike_limit(step))}.values())
        self.vital |= {line.text for line in added}
        if any(_picked_group([f for f in map(self.author.facts.get, step.fact_ids) if f]) for step in steps):
            said.add(phrase(self.language, "explored"))         # said of the one pattern this decision uses
        left = [line for line in limits if line.text not in said]
        first = sum(line.text in self.vital for line in left)
        return [*left[:first], *added, *left[first:]] or limits

    def open_point(self) -> Line | None:
        """The title of a closing slide nobody wrote: where the result stands against the goal of the question."""
        lines = (self.sentence(part, fact) for part, fact in self.goal_gaps())
        return next((line for line in lines if not title_errors(line.text, self.language)), None)

    def appendix(self, panels: list[Panel]) -> None:
        for panel in panels:
            self.evidence(panel)
        if self.combined:                       # the methods are on the slide of the checks
            return
        used: dict[tuple[str, str, str], list[str]] = {}
        for part in self.parts:
            for row in part.methods:
                used.setdefault(row, []).append(part.title)
        rows = [(name, f"{purpose} ({', '.join(titles)})" if len(self.parts) > 1 else purpose, status)
                for (name, purpose, status), titles in used.items()]
        words = {key: config.phrase(self.language, "methods_table", key) for key in ("title", "method", "purpose", "status")}
        while rows:
            slide, placed = slides.methods_slide("S00", self.language, title=words["title"], page=1, rows=rows,
                                                 header=(words["method"], words["purpose"], words["status"]))
            self.add(slide)
            rows = rows[placed:]

    # ------------------------------------------------------------ record

    def finish(self) -> DeckSpec:
        for page, (slide, origins) in enumerate(self.entries, 1):
            new = f"S{page:02d}"
            self.numbers.update({origin: new for origin in origins})
            slide.id = new
            for element in slide.elements:
                if element.id == "page_number":
                    element.text = str(page)
        deck = DeckSpec(language=self.language, title=ascii_minus(self.report.title), slides=[s for s, _ in self.entries],
                        names=self.names)
        page_of = {e.figure_id: slide.id for slide in deck.slides for e in slide.elements if e.kind == "figure"}
        shown = set(page_of)
        merged = self.merged
        self.record["questions"] = self.question_states(deck)
        for part in self.parts:
            own, s = part.run.story, part.run.id
            merged.charts += [chart for chart in part.charts if chart.id in shown]
            merged.scenes += [scene for scene in part.scenes if scene.id in shown]
            merged.tables.update({name: table for name, table in part.tables.items() if name in shown})
            # A chart that another one stands for stays in the log, on the slide of the chart that shows its message.
            for record in part.decisions:
                host = record.chart_id if record.chart_id in shown else getattr(record, "merged_into", None) or record.chart_id
                host = self.stand_in.get(host, host)
                if host in shown:
                    snapshot = record.profile_snapshot
                    if record.chart_id in self.stand_in:
                        snapshot = {**snapshot, "rendered": None, "merge_reason": self.reasons[record.chart_id]}
                    merged.decisions.records.append(record.model_copy(update={
                        "slide_id": page_of[host], "merged_into": host if host != record.chart_id else None,
                        "profile_snapshot": snapshot}))
            merged.audit.figures.update({f"{s}_{name}": self.redrawn.get(f"{s}_{name}", texts)
                                         for name, texts in own.audit.figures.items() if f"{s}_{name}" in shown})
            issues = [text for text in own.issues if not self.known(part, text)] + self.open_messages(part)
            for ours, theirs in ((merged.issues, issues), (merged.omitted, own.omitted), (merged.paths, own.paths),
                                 (merged.audit.failures, own.audit.failures),
                                 (merged.audit.replacements, own.audit.replacements)):
                ours += [f"{part.title}: {self.moved(text, s)}" for text in theirs if self.kept(text, s)]
        if self.combined and any(self.record[name] for name in ("assumptions", "further_questions")):
            merged.issues.append(f"{len(self.record['assumptions'])} assumptions of the analysis and "
                                 f"{len(self.record['further_questions'])} further questions the engine asked itself are listed "
                                 "in record/story_plan.json")
        return deck

    def known(self, part: Part, text: str) -> bool:
        """Is this message listed elsewhere? On a report of several sections the many assumptions bury what a person has to look
        at, so they are in the record and announced in one line. What a section said of its open questions holds for its own
        slides, not for these: `open_messages` says it again for the finished deck."""
        ids = {sq.id for sq in part.run.question.sub_questions}
        for key in ("missing", "outside_body"):
            mark = re.match(re.escape(phrase(self.language, key, question="")) + r"(\w+)", text)
            if mark and mark[1] in ids:
                return True
        assumed = self.combined and text.startswith(config.phrase(self.language, "deck", "assumption") + ": ")
        if assumed:
            self.record["assumptions"].append(f"{part.title}: {text}")
        return assumed

    def question_states(self, deck: DeckSpec) -> list[dict[str, Any]]:
        """What the finished deck says to each question of each section, and on which slides.

        answered: a main slide states the result that was asked for. linked: a main slide holds a result by everything the
        question names, but it is in free words and no rule read the answer. partial: a part of the answer is missing, and
        `note` says which. no_main_slide: only the appendix has it. not_applicable: the engine's standard question does not
        fit what the section measures, and `note` says why. unanswered: nothing in the deck says it."""
        shown_on = [slide for slide in deck.slides if slide.kind in ("conclusion", "evidence", "limits", "appendix")]
        views = [_SlideView.of(slide, self.ledger) for slide in shown_on]
        return [self.question_state(part, sq, views) for part in self.parts for sq in part.run.question.sub_questions]

    def question_state(self, part: Part, sq, views: list[_SlideView]) -> dict[str, Any]:
        run = part.run
        state = {"section": run.id, "id": sq.id, "source": sq.source, "question": sq.text}
        if reason := _not_applicable(run, sq):
            return {**state, "state": "not_applicable", "slides": [], "note": reason}
        facts, same = {scoped_id(fact.id, run.id): fact for fact in run.ledger.facts}, {}
        for fact in run.ledger.facts:                       # another section's slide can state the same result
            if key := _result_key(part, fact):
                same.setdefault(key, fact)
        # A standard question asks for one kind of result, so a picture answers it only when it was drawn for such a result.
        pictured = {self.stand_in.get(name, name) for name, figure in ((f"{run.id}_{f.spec.id}", f) for f in run.plan.figures)
                    if sq.id in figure.sub_question_ids
                    and (sq.source != "template" or _drawn_for(figure, sq, run))}
        about, linked, stating = [], [], []
        needs, share_of, each = _asked_columns(run, sq) if sq.source != "template" else (set(), {}, set())
        share_of = {column: value for column, value in share_of.items() if not self.measures_share(part, column, value)}
        asked, period = needs | share_of.keys(), asks_by_period(sq)
        for view in views:
            stated = [facts.get(fact.id) or same.get(self.result_key(fact)) for fact in view.stated]
            stated = [fact for fact in stated if fact is not None]
            titled = [facts[fid] for fid in view.titled & facts.keys()]
            # One result or one picture must carry every column: two separate splits do not say what happens inside each other.
            carrying = [fact for fact in stated if any(asked <= split for split in splits_of(fact))
                        and (not period or tells_period(fact, run.question))]
            drawn = any(asked <= split for name in pictured & view.figures for split in self.drawn_splits(name)
                        if not period or self.runs_over_time(name, run.question))
            if (asked or period) and not carrying and not drawn:
                continue
            fitting = [fact for fact in (stated if drawn else carrying) if _fits(fact, sq, run.question)
                       or needs and fact.type in sq.allowed_fact_types and fact in carrying]
            if pictured & view.figures or any(_fits(fact, sq, run.question) and on_topic(fact, sq, run.question) for fact in titled) \
                    or needs and fitting:
                about.append(view)
            if view in about or fitting:
                linked.append(view)
            if fitting:
                stating.append((view, fitting))
        # Nothing states it as a result, but the sample of a picture can be the very number of rows the question asks for.
        counts = [] if linked else [fact for fact in run.ledger.facts if asks_row_count(fact, sq, run.question)]
        for view in views if counts else ():
            same_table = any(name in other.tables and other.run.spec.table == run.spec.table
                             and same_rows(run.question, other.run.question, run.profile) for other in self.parts for name in view.figures)
            if same_table and (printed := [fact for fact in counts if prints_row_count(fact, view.text)]):
                about.append(view)
                linked.append(view)
                stating.append((view, printed))
        # The analysis links a fact to a question it only touches: the size of a gap does not say whether it is unusual.
        # Where the section found no picture for the question, such a link is no answer.
        touched = sq.id in run.plan.needs_attention
        main = [view for view in linked if view.kind != "appendix" and (view in about or not touched)]
        if part_answer := self.part_answer(part, sq, views, facts, share_of, main):
            return {**state, **part_answer}
        if not main:
            if not linked and not share_of and not period and (told := self.counted_by_others(part, sq, needs, each, views)):
                return {**state, **told}
            if not linked and (told := self.told_by_others(part, sq, needs, views)):
                return {**state, **told}
            own = {f"{run.id}_{figure.spec.id}": figure for figure in run.plan.figures}
            body = {name: view.id for view in views if view.kind != "appendix" for name in view.figures if name in own}
            if not linked and period and (found := part_shown(sq, run.question, run.ledger, [own[name] for name in body])):
                pages = {body[f"{run.id}_{figure.spec.id}"] for figure in found[0]}
                return {**state, "state": "partial", "slides": [view.id for view in views if view.id in pages], "note": found[1]}
            return {**state, "state": "no_main_slide" if linked else "unanswered", "slides": [view.id for view in linked]}
        slides = [view.id for view in main]
        said = [fact for view, fitting in stating if view in main for fact in fitting]
        if note := _other_statistic(run, sq, said) or self.unstated_values(part, sq, main, said, each):
            return {**state, "state": "partial", "slides": slides, "note": note}
        if sq.source != "template":
            return {**state, "state": "answered" if any(_states_goal(fact, sq) for fact in said) else "linked", "slides": slides}
        if said:
            return {**state, "state": "answered", "slides": slides}
        return {**state, "state": "partial", "slides": slides, "note": "the picture shows it, no sentence states the answer"}

    def part_answer(self, part: Part, sq, views: list[_SlideView], facts: dict[str, Fact], share_of: dict[str, str],
                    main: list[_SlideView]) -> dict[str, Any] | None:
        """The state of a question of which the deck is known to answer one part, or its count of units in full."""
        run, body = part.run, [view for view in views if view.kind != "appendix"]
        if sq.source == "template":
            if main or match_rule("unanswered", sq.text) != "distribution":
                return None
            spread = [view.id for view in body if any(self.draws_spread(part, name) for name in view.figures)]
            return {"state": "partial", "slides": spread, "note": "the picture shows every group's spread and its unusual cases, no "
                    "sentence says which of the two it is"} if spread else None
        which = _asks_which_unit(run, sq)
        if re.search(ASKS_WHICH_WAY, sq.text, re.I) and (which or re.search(ASKS_HOW_MANY, sq.text, re.I)):
            for view in body:
                counted = next((f for f in (facts.get(fact.id) for fact in view.stated) if f is not None and "units_up" in f.params
                                and all(re.search(_whole(str(f.params[key])), view.text) for key in ("units_up", "units_down"))), None)
                if counted is None:
                    continue
                names = {name for column in run.profile.columns if column.name in which for name, _ in column.top_values}
                if not which or any(re.search(_whole(name), view.text) for name in names):
                    return {"state": "answered", "slides": [view.id]}
                return {"state": "partial", "slides": [view.id], "note":
                        f"{counted.params['units_up']} rose and {counted.params['units_down']} fell. The slide does not name them"}
        if share_of and not main:
            named = [view.id for view in body if all(value.casefold() in view.text.casefold() for value in share_of.values())]
            if named:
                return {"state": "partial", "slides": named, "note":
                        f"the text mentions {', '.join(share_of.values())}. No slide compares its share"}
        return None

    def measures_share(self, part: Part, column: str, value: str) -> bool:
        """Is the yes/no measure of the section made from this column, with yes on every row of `value`? Its rate then counts
        these rows already, and the share the question asks for is no further condition."""
        run = part.run
        yes_no = {c.name for c in run.profile.columns if c.n_unique == 2 and c.type == "Q"}
        measures = [m.field for m in run.question.measures if m.field in yes_no]
        if len(measures) != 1:
            return False
        rows = _read_dataset(self.report.tables[run.spec.table], run.inputs)[0][[column, measures[0]]].dropna()
        by_value = rows.groupby(rows[column].astype(str), observed=True)[measures[0]]
        return (set(rows[measures[0]].unique()) == {0, 1} and bool((by_value.nunique() == 1).all())
                and value in by_value.groups and bool((by_value.get_group(value) == 1).all()))

    def counted_by_others(self, part: Part, sq, needs: set[str], each: set[str], views: list[_SlideView]) -> dict[str, Any] | None:
        """The main slides that print how many rows every category of a column has, where a question asks just that and another
        section on the same rows counted them. A measure in the question ("how many late orders") is a condition on the rows."""
        run, column = part.run, next(iter(each), "")
        words = stems(sq.text)
        if len(each) != 1 or needs != each or any(name in words for m in run.question.measures for name in _column_names(run, m.field)):
            return None
        profile = next(c for c in run.profile.columns if c.name == column)
        values = {value for value, _ in profile.top_values}
        if len(values) < profile.n_unique:                      # the profile lists only its most frequent values
            return None
        told: dict[str, set[str]] = {}
        for other in self.parts:
            if other is part or other.run.spec.table != run.spec.table or not same_rows(run.question, other.run.question, run.profile):
                continue
            for view in views:
                for fact in view.stated if view.kind != "appendix" else ():
                    unit = fact.params.get("row_unit") or {}
                    units = {"row", *stems(f"{unit.get('one', '')} {unit.get('many', '')}").split()}
                    if (fact.id.startswith(f"{other.run.id}:") and asks_rows_of_each(sq, units)
                            and counts_rows_by(view.text, fact, column) is not None):
                        told.setdefault(view.id, set()).add(str(fact.focus[0].value))
        known = set().union(*told.values()) & values
        if not known:
            return None
        whole = [name for name, found in told.items() if values <= found]
        slides = [view.id for view in views if view.id in (whole or told)]
        if known < values:
            return {"state": "partial", "slides": slides, "note": missing_categories(column, values, known)}
        return {"state": "linked", "slides": slides}

    def told_by_others(self, part: Part, sq, needs: set[str], views: list[_SlideView]) -> dict[str, Any] | None:
        """The main slides where pictures of other sections split their rows into the very categories this question asks for.
        Each reads its own table, so together they are a part of the answer and no comparison."""
        run = part.run
        wanted, measures = needs - {b.field for b in run.question.breakdowns}, {m.field for m in run.question.measures}

        def categories(other: Part) -> dict[str, tuple]:
            return {c.name: (c.n_unique, {name for name, _ in c.top_values}) for c in other.run.profile.columns if c.name in wanted}

        slides, sources = [], []
        for view in views if wanted else ():
            for other in self.parts:
                for figure in other.run.plan.figures if other is not part and view.kind != "appendix" else ():
                    name, lead = f"{other.run.id}_{figure.spec.id}", other.run.ledger.get(figure.title_fact_id)
                    if (name in view.figures and any(wanted <= split for split in self.drawn_splits(name)) and categories(other) == categories(part)
                            and lead.type in sq.allowed_fact_types and (lead.aggregation == "count" or lead.measure in measures)):
                        slides.append(view.id)
                        sources.append(other.run.inputs.data_path.name)
        return {"state": "partial", "slides": list(dict.fromkeys(slides)), "note":
                f"shown from {' and '.join(dict.fromkeys(sources))}, which this section does not read"} if slides else None

    def unstated_values(self, part: Part, sq, main: list[_SlideView], said: list[Fact], each: set[str]) -> str | None:
        """Which of the categories that the question asks for have no result on its slides, when others of them have one. It asks
        for those it names, or for all of a column: "within each fault type". The standard question on which attribute the
        groups differ most compares the categories of a column, so the result inside one of them is a part of its answer."""
        run, standard = part.run, sq.source == "template"
        if standard:
            if not said or match_rule("unanswered", sq.text) != "attributes" or not all(fact.subspace for fact in said):
                return None
            each = {inside.field for fact in said for inside in fact.subspace}
        partly = []
        measures = {m.field for m in run.question.measures}
        pictured: set[str] = set()
        results = {_result_key(part, fact) for fact in run.ledger.facts} - {None}
        for other in self.parts:
            for figure in other.run.plan.figures:
                name = f"{other.run.id}_{figure.spec.id}"
                if (other.run.spec.table != run.spec.table or not any(name in view.figures for view in main)
                        or other.run.ledger.get(figure.title_fact_id).measure not in measures):
                    continue
                cells = set(other.tables[name].select_dtypes(exclude="number").astype(str).to_numpy().ravel())
                drawn = [other.run.ledger.get(fid) for fid in dict.fromkeys(
                    (figure.title_fact_id, *figure.annotation_fact_ids, *getattr(figure, "fact_ids", ())))]
                same = [fact for fact in drawn if _result_key(other, fact) in results]
                # The same result over all rows also shows that two sections read the same rows. The same result inside one
                # category shows it for that category.
                if same_rows(run.question, other.run.question, run.profile) or any(not fact.subspace for fact in same):
                    pictured |= cells
                else:
                    pictured |= cells & {str(inside.value) for fact in same for inside in fact.subspace}
        for column in run.profile.columns:
            values = [value for value, _ in column.top_values]
            if column.type not in ("N", "O") or column.is_identifier or column.name in measures:
                continue
            text, named = stems(sq.text), []
            for value in sorted(values, key=len, reverse=True) if not standard else ():     # "East" is not named by "North East"
                if any(c.isalpha() for c in value) and (words := stems(value)) in text:
                    named.append(value)
                    text = text.replace(words, " | ")
            # A count of the categories that agree speaks for all of them, and states no result of one that the question names.
            speaking = [fact for fact in said if not named or any(f.field == column.name for f in (*fact.focus, *fact.subspace))]
            told = {value for fact in speaking for value in categories_told(fact, column.name, set(values))} | (pictured & set(values))
            missing = [value for value in values if value in named and value not in told]
            if len(named) > 1 and missing and len(missing) < len(named):
                return f"no slide states {' or '.join(missing)}"
            if column.name in each and not named:
                if told and told < set(values):
                    partly.append(missing_categories(column.name, set(values), told))
                elif standard:
                    return None                                 # one attribute is compared in full
        return " · ".join(partly) or None

    def result_key(self, fact: Fact) -> tuple | None:
        """`_result_key` of a fact of the merged ledger."""
        owner = next((part for part in self.parts if fact.id.startswith(f"{part.run.id}:")), None)
        return _result_key(owner, fact) if owner else None

    def drawn_splits(self, figure_id: str) -> list[set[str]]:
        """`splits_drawn` of a picture, by its id in this deck."""
        return next((splits_drawn(part.tables[figure_id]) for part in self.parts if figure_id in part.tables), [])

    def runs_over_time(self, figure_id: str, question) -> bool:
        """`draws_period` of a picture, by its id in this deck."""
        return any(figure_id in part.tables and draws_period(part.tables[figure_id], question) for part in self.parts)

    def draws_spread(self, part: Part, figure_id: str) -> bool:
        """Does this picture show the distribution of the measure the section asks about, by a group it asks about?"""
        for other in self.parts:
            chart = next((chart for chart in other.charts if chart.id == figure_id), None)
            if chart is not None:
                asked, own = part.run.question, other.run.question
                return ("DISTRIBUTION" in load_selection_rules().registry.get(chart.registry_id).intents
                        and part.run.spec.table == other.run.spec.table
                        and {m.field for m in asked.measures} <= {m.field for m in own.measures}
                        and bool({b.field for b in asked.breakdowns} & {b.field for b in own.breakdowns}))
        return False

    def unanswered(self, part: Part, deck: DeckSpec) -> list[str]:
        """What the person asked in this section and the finished deck does not say. Merging can drop a slide, so the answer
        of the section alone does not settle it."""
        run = part.run
        if run.plan.answer is not None:
            known = {scoped_id(fact.id, run.id): fact.id for fact in run.ledger.facts}
            return left_open(run.plan, {known[fid] for slide in deck.slides for fid in pipeline.stated_facts(slide) if fid in known})
        open_ones = [] if run.answer_slide().fact_ids else [run.question.raw]
        return open_ones + [state["question"] for state in self.record["questions"]
                            if state["section"] == run.id and state["source"] == "user" and state["state"] in ("unanswered", "no_main_slide")]

    def open_messages(self, part: Part) -> list[str]:
        """What a person is told of the questions the main part does not answer. Those the engine asked itself are listed in
        the record of a report of several sections."""
        told = []
        for state in self.record["questions"]:
            if state["section"] != part.run.id or state["state"] in ("answered", "linked", "not_applicable"):
                continue
            if state["state"] == "partial":
                text = f"{state['id']} — {missing_question(state['question'], self.language)} ({QUESTION_STATES['partial']}: {state['note']})"
                (self.record["further_questions"] if self.combined and state["source"] != "user" else told).append(
                    f"{part.title}: {text}" if self.combined and state["source"] != "user" else text)
                continue
            text = phrase(self.language, "missing" if state["state"] == "unanswered" else "outside_body",
                          question=f"{state['id']} — {missing_question(state['question'], self.language)}")
            if self.combined and state["source"] != "user":
                self.record["further_questions"].append(f"{part.title}: {text}")
            else:
                told.append(text)
        return told

    def question_lines(self) -> list[str]:
        """The questions with their slides, for record/verification.md."""
        titles = {part.run.id: part.title for part in self.parts}
        return [f"{titles[q['section']]}: {q['id']} ({q['source']}): {q['question']} -> {QUESTION_STATES.get(q['state'], q['state'])}"
                + (f" ({', '.join(q['slides'])})" if q["slides"] else "") + (f": {q['note']}" if q.get("note") else "")
                for q in self.record["questions"]]

    def kept(self, message: str, section: str) -> bool:
        """Is this message about something the merged deck shows? A section's own cover, summary and closing are not
        in it, so what was wrong on them is nobody's work any more."""
        own = {slide.id for part in self.parts if part.run.id == section for slide in part.run.deck.slides}
        return all((section, name) in self.numbers for name in re.findall(r"\bS\d{2,}\b", message) if name in own)

    def moved(self, message: str, section: str) -> str:
        """A message of a section's own record, with the slide and figure ids of this deck."""
        message = re.sub(r"\bS\d{2,}\b", lambda m: self.numbers.get((section, m[0]), m[0]), message)
        return re.sub(r"^(?:[CA]\d{2,}|D_\w+|Key_value)(?=:)", lambda m: f"{section}_{m[0]}", message)


# How record/verification.md names the states of a question that do not speak for themselves.
QUESTION_STATES = {"linked": "linked by the analysis, not confirmed: read the slides", "no_main_slide": "no main slide of its own",
                   "partial": "partly answered", "not_applicable": "not applicable"}


def _whole(value: str) -> str:
    """The value where it does not run on into another word or number."""
    return r"(?<![\w.,-])" + re.escape(value) + r"(?![\w]|[.,]\d)"


@dataclass
class _SlideView:
    """What a finished slide tells its reader."""

    id: str
    kind: str
    text: str
    titled: set[str]                        # facts of the title
    stated: list[Fact]                      # facts its words state
    figures: set[str]

    @classmethod
    def of(cls, slide: Slide, ledger: FactLedger) -> "_SlideView":
        """A slide and its source line also carry facts that no word of them states, so of these only a fact whose number
        is printed there counts."""
        texts = [e for e in slide.elements if e.kind == "text" and e.role != "page_number"]
        known, everything = {fact.id: fact for fact in ledger.facts}, " ".join(e.text for e in texts)

        def printed(fid: str, text: str) -> bool:
            fact = known.get(fid)
            return fact is not None and fact.value.number is not None and bool(re.search(_whole(number(fact).lstrip("-\u2212")), text))

        carried = {e.id: {*e.fact_ids, *(span.fact_id for span in e.spans)} for e in texts}
        stated = {fid for e in texts for fid in carried[e.id] if e.role != "source" or printed(fid, e.text)}
        stated |= {fid for fid in set(slide.fact_ids).difference(*carried.values()) if printed(fid, everything)}
        return cls(slide.id, slide.kind, everything, carried.get("title", set()), [f for f in ledger.facts if f.id in stated],
                   {e.figure_id for e in slide.elements if e.kind == "figure"})


def _fits(fact: Fact, sq, question) -> bool:
    """Does this fact state what the question asks? The analysis links a fact by its type alone. The difference between two
    groups does not say inside which category they differ, and the distance to a goal is no difference between groups."""
    if not answers_question(fact, sq, question):
        return False
    asks = match_rule("unanswered", sq.text) if sq.source == "template" else None
    if asks == "attributes":
        return bool(fact.subspace) or fact.type in ("F06", "F18")
    if asks == "distribution":
        return fact.type in sq.allowed_fact_types
    return not (asks == "difference" and "goal" in fact.params)


def _drawn_for(figure, sq, run: SectionRun) -> bool:
    """Was this picture drawn for the kind of result a standard question asks for? Its title says so. The range that holds
    most cases is drawn as lines beside the result in the title, so for the spread every fact of the picture counts."""
    facts = [figure.title_fact_id]
    if match_rule("unanswered", sq.text) == "distribution":
        facts += [fid for fid in (*figure.annotation_fact_ids, *figure.spec.fact_ids) if not fid.startswith("FIG.")]
    return any(_fits(run.ledger.get(fid), sq, run.question) for fid in facts)


def _states_goal(fact: Fact, sq) -> bool:
    """Is this the distance to the very goal that the question names?"""
    return fact.type == "F03" and "goal" in fact.params and bool(re.search(_whole(f"{fact.params['goal']:g}"), sq.text))


def _other_statistic(run: SectionRun, sq, said: list[Fact]) -> str | None:
    """The question asks for one statistic, and what the slides state is known to be another one: a mean is no median. A fact
    that does not say which statistic it is settles nothing. A standard question asks for the statistic of its measure."""
    if sq.source == "template":
        asked = {m.field: getattr(m, "aggregation", None) for m in run.question.measures}
    else:
        named = [name for name, words in (("median", r"\bmedian\b|중앙값"), ("mean", r"\b(?:mean|average)\b|평균"))
                 if re.search(words, sq.text, re.I)]
        asked = {m.field: named[0] for m in run.question.measures} if len(named) == 1 else {}
    known = [fact for fact in said if fact.aggregation and asked.get(fact.measure) not in (None, "none")]
    if not known or any(fact.aggregation == asked[fact.measure] for fact in known):
        return None
    return f"the slide states the {known[0].aggregation}, the question asks for the {asked[known[0].measure]}"


def _not_applicable(run: SectionRun, sq) -> str | None:
    """Why a standard question of the engine does not fit what the section measures. The questions are asked before the
    analysis is chosen. What a person or a model asked in free words always counts."""
    asks = match_rule("unanswered", sq.text) if sq.source == "template" else None
    if asks not in ("difference", "distribution", "attributes"):
        return None
    if {fact.type for fact in run.ledger.facts if fact.answers} == {"F15"}:
        return "the section measures how two measures move together and compares no groups"
    columns = {column.name: column for column in run.profile.columns}
    measures = [columns[m.field] for m in run.question.measures if m.field in columns]
    if asks == "distribution" and measures and all(column.n_unique <= 2 for column in measures):
        return "the result of a row is yes or no, so it has no distribution to shift"
    return None


def _column_names(run: SectionRun, name: str) -> set[str]:
    """What the question can call this column."""
    label = re.sub(r"\s*\([^()]*\)$", "", run.inputs.labels.get(name, ""))
    return {stems(words) for words in (name, label) if words}


def _asked_columns(run: SectionRun, sq) -> tuple[set[str], dict[str, str], set[str]]:
    """(categories the question names, column -> the value of it whose share or number the question asks for, those of the
    first of which it asks for every category). The column whose every row has its own value is the unit of the analysis and
    no category."""
    text, skip = f" {sq.text} ", {m.field for m in run.question.measures}
    columns = [c for c in run.profile.columns if c.type in ("N", "O") and not c.is_identifier and c.name not in skip]
    own, share_of = {b.field for b in run.question.breakdowns}, {}
    # A value of several words ("station dispatch") can hold the name of another column.
    values = sorted(((value, c.name) for c in columns for value, _ in c.top_values if len(value.split()) > 1), key=lambda v: -len(v[0]))
    for value, column in values:
        found = re.compile(_whole(value), re.I)
        if column not in own and asks_share_of(text, value):
            share_of[column] = value
        text = found.sub("one value", text)             # as many words as a name, so "between A and B branches" stays whole
    needs = {c.name for c in columns if c.name not in own
             and splits_between(stems(sq.text), [stems(value) for value, _ in c.top_values])}
    text, found = stems(text), set()
    each, continued = set(), set()
    for column in [*columns, *columns]:                # a second pass for "within each fault type and district"
        if asked_by(text, names := _column_names(run, column.name), found):
            needs.add(column.name)
            found |= names
        if asked_by(text, names, continued, each=True):
            each.add(column.name)
            continued |= names
    return needs, share_of, each


def _asks_which_unit(run: SectionRun, sq) -> set[str]:
    """The columns that name the units of the analysis, where the question asks which of them."""
    text = stems(sq.text)
    return {c.name for c in run.profile.columns if c.is_identifier and any(
        re.search(rf" (which|what|어느|어떤){re.escape(name.rstrip() if not name.isascii() else name)}", text)
        for name in _column_names(run, c.name))}


def _printed(text: str, facts: list[Fact], language: str) -> Line:
    """A text of the engine with each fact's number bound where it is printed. The facts come in the order of the text."""
    spans, end = [], 0
    for fact in facts:
        shown = ascii_minus(number(fact, language))
        start = text.index(shown, end)
        end = start + len(shown)
        spans.append(NumberSpan(start=start, end=end, fact_id=fact.id))
    return Line(text, [fact.id for fact in facts], spans)


def _unnamed(line: Line, name: str) -> Line:
    """The line without the measure it is about, for a place right after a sentence that names it. A Korean particle goes with
    the name it belongs to."""
    found = re.search(rf"(?<!\w){re.escape(name)}(?:[이가은는을를의])?(?!\w)\s*", line.text, re.IGNORECASE) if name else None
    if found is None or not (rest := line.text[found.end():]):
        return line
    text = line.text[:found.start()] + rest if found.start() else rest[0].upper() + rest[1:]
    cut = found.end() - found.start()
    return Line(text, line.fact_ids, [span if span.end <= found.start() else span.model_copy(
        update={"start": span.start - cut, "end": span.end - cut}) for span in line.spans])


def _pieces(line: Line, separator: str = " · ") -> list[Line]:
    """The statements of a line, each with the numbers it gives."""
    pieces, start = [], 0
    for text in line.text.split(separator):
        spans = [span for span in line.spans if start <= span.start and span.end <= start + len(text)]
        pieces.append(Line(text, list(dict.fromkeys(span.fact_id for span in spans)), _shifted(spans, -start)))
        start += len(text) + len(separator)
    return pieces


def _cut(line: Line) -> list[tuple[str, Line]]:
    """The statements of a source line, each with the mark before it: " · " within one table, " | " between two."""
    cut, start = [], 0
    for mark, text in re.findall(r"(^| · | \| )(.*?)(?= · | \| |$)", line.text):
        start += len(mark)
        spans = [span for span in line.spans if start <= span.start and span.end <= start + len(text)]
        cut.append((mark, Line(text, list(dict.fromkeys(span.fact_id for span in spans)), _shifted(spans, -start))))
        start += len(text)
    return cut


def _gives_interval(texts: Iterable[str], fact: Fact, language: str) -> bool:
    """Does one of these texts print both ends of the interval of this result?"""
    ends = re.findall(r"-?\d[\d,]*(?:\.\d+)?", ascii_minus(interval(fact, language, with_unit=False)))[-2:]
    return any(all(re.search(rf"(?<![\d.,]){re.escape(end)}(?!\d|[.,]\d)", text) for end in ends) for text in texts)


def _joined(lines: Iterable[Line], separator: str = " · ") -> Line:
    first, *others = lines
    for line in others:
        first = first.then(separator, line)
    return first


def _covered(text: str, quotes: Iterable[str]) -> bool:
    """Do these quotes together hold every word of the text? A quote that holds the text itself does."""
    left = [True] * len(text)
    for quote in quotes:
        if text.rstrip(".") in quote:
            return True
        for found in re.finditer(re.escape(quote), text):
            left[found.start():found.end()] = [False] * len(quote)
    return not any(open_ and char.isalnum() for open_, char in zip(left, text))


def _prints(texts: Iterable[str], shown: str) -> bool:
    """Does one of the texts print this number, and not only a longer one that holds it?"""
    return any(re.search(rf"(?<![\d.,]){re.escape(shown)}(?![\d%]|[.,]\d)", text) for text in texts)


def _group_sizes(part: Part, lead: Fact) -> tuple[dict[str, int], list[str]]:
    """({group: its number of cases}, ids of the facts that say so) for the groups the fact `lead` belongs to. The
    comparisons of the same measure across the same column state them. Of two groups the baseline comes first, more are
    ordered by size, so that two measures of the same groups list them alike."""
    column, profile = lead.focus[0].field, part.run.profile
    if not profile.has_column(column) or any(f.field != column for f in lead.focus):
        return {}, []
    known = {str(value) for value, _ in profile.column(column).top_values or ()}
    sizes: dict[str, int] = {}
    ids = []
    for fact in part.ledger.facts:
        if (fact.measure, fact.subspace) != (lead.measure, lead.subspace) or not fact.focus or fact.focus[0].field != column:
            continue
        pair = {str(fact.params.get("baseline")): fact.params.get("n_baseline"), str(fact.focus[0].value): fact.params.get("n_other")}
        if len(pair) < 2 or not set(pair) <= known or not all(pair.values()):
            continue
        if any(sizes.get(name, n) != n for name, n in pair.items()):        # other rows behind another comparison
            return {}, []
        sizes.update(pair)
        ids.append(fact.id)
    if not sizes:                           # no comparison counts them: the value of each group does, where all of them have one
        alone = [f for f in part.ledger.facts if f.type == "F01" and (f.measure, f.subspace) == (lead.measure, lead.subspace)
                 and len(f.focus) == 1 and f.focus[0].field == column and f.value.n]
        named = {str(f.focus[0].value): f.value.n for f in alone}
        if len(known) < 2 or set(named) != known or any(named[str(f.focus[0].value)] != f.value.n for f in alone):
            return {}, []
        sizes, ids = named, [f.id for f in alone]
    if not {str(f.value) for f in lead.focus} <= set(sizes):
        return {}, []
    ids += [f.id for f in part.ledger.facts if (f.measure, f.subspace) == (lead.measure, lead.subspace) and len(f.focus) == 1
            and f.focus[0].field == column and f.value.n == sizes.get(str(f.focus[0].value)) and f.id not in ids]
    return (sizes if len(sizes) == 2 else dict(sorted(sizes.items(), key=lambda group: (-group[1], group[0])))), ids


def _repeats(line: Line, told: list[Line]) -> bool:
    """Is everything this line says said already? Its results alone do not make it a repeat: "so pressure also moved" is new."""
    same = [other.text for other in told if set(other.fact_ids) & set(line.fact_ids)]
    words = [set(re.findall(r"[^\W_]+", text.casefold())) for text in (line.text, " ".join(same))]
    return bool(line.fact_ids) and set(line.fact_ids) <= {fid for other in told for fid in other.fact_ids} and words[0] <= words[1]


def _new_words(line: Line, told: list[Line]) -> set[str]:
    """The words of a line that none of these lines has."""
    words = [set(re.findall(r"[^\W_]+", text.casefold())) for text in (line.text, " ".join(other.text for other in told))]
    return words[0] - words[1]


def _restates(line: Line, told: list[Line]) -> bool:
    """Does this line give results that are told already and nothing besides? What an author concludes from a result stands in
    a clause of its own, without a number: "in 70% of cases, so the level moved as well". One sentence that puts its conclusion
    into the clause with the number is taken for a repeat, so a caller may move such a line only where room is needed."""
    if not line.spans or not set(line.fact_ids) <= {fid for other in told for fid in other.fact_ids}:
        return False
    edges = [0, *(match.end() for match in re.finditer(r"[,;:.]\s+|\s+[-\u2013\u2014\u00b7]\s+", line.text)), len(line.text)]
    return all(any(start <= span.start < end for span in line.spans) for start, end in zip(edges, edges[1:]) if line.text[start:end].strip())


def _panel_names(panel: Panel, left: tuple[Part, Slide], right: tuple[Part, Slide], labels: dict[str, str]) -> tuple[str, str]:
    """What tells two pictures apart: the measures within one section, else the titles of the two sections. Titles of
    the same view on two tables are cut to the words in which they differ."""
    def of(measure):                # the axis of the picture names the unit
        return re.sub(r"\s*\([^()]*\)$", "", labels.get(measure) or measure.replace("_", " "))

    first, second = panel.pictures
    if left[0] is right[0]:
        pairs = {pair.after: pair.label for pair in left[0].run.inputs.pairs if pair.label}
        return tuple(re.sub(r"\s*\([^()]*\)$", "", pairs.get(e.measure, "")) or of(e.measure) or left[0].title
                     for e in panel.pictures)
    # The title of a section covers all its results. Next to one that has no picture, a picture is named by its measure.
    others = {e.section for e in panel.stated}
    names = tuple(of(e.measure) if e.section in others and e.measure else side[0].title
                  for e, side in zip(panel.pictures, (left, right)))
    if first.table != second.table:
        words = [name.split() for name in names]
        # Cut where the titles share more: "Queue with Front Two" and "Queue with Only Two" stay apart as "Front Two".
        same = [len(os.path.commonprefix(side)) for side in (words, [w[::-1] for w in words])]
        cut = [w[same[0]:] if same[0] >= same[1] else w[:len(w) - same[1]] for w in words]
        if all(cut):
            names = " ".join(cut[0]), " ".join(cut[1])
    return names


def _overall(part: Part, fact_ids: Iterable[str]) -> Fact | None:
    """The first of these results that is the difference between two groups over all rows."""
    known = set(fact_ids)
    return next((f for f in part.ledger.facts if f.id in known and f.type == "F02" and not f.subspace and len(f.focus) == 1
                 and f.params.get("baseline") and f.value.number is not None), None)


def _effects(part: Part, whole: Fact, column: str) -> list[Fact]:
    """The same difference inside each value of a column."""
    return [f for f in part.ledger.facts if f.type == "F02" and (f.measure, f.focus, f.value.unit) == (
                whole.measure, whole.focus, whole.value.unit) and [s.field for s in f.subspace] == [column]
            and None not in (f.value.number, f.value.ci_low, f.value.ci_high)]


def _effects_line(part: Part, whole: Fact, column: str, shown: list[Fact], labels: dict[str, str], language: str) -> Line:
    """The differences of one comparison in some subgroups, in one row. One that could be zero has its interval."""
    words = partial(local_label, language=language)
    name = re.sub(r"\s*\([^()]*\)$", "", words(label_for(whole, part.run.question)))
    text = (f"{name} ({words(whole.focus[0].value)} - {words(str(whole.params['baseline']))}) · "
            f"{words(labels.get(column) or column.replace('_', ' '))}: "
            + ", ".join(f"{words(f.subspace[0].value)} {number(f, language)}"
                        + ("" if _is_clear(f) else f" ({interval(f, language)})") for f in shown))
    line = _printed(ascii_minus(text), shown, language)
    # The bounds of an interval have no number of their own to bind, so the line then names its facts only.
    return line if all(map(_is_clear, shown)) else Line(line.text, line.fact_ids)


def _stated_verdict(part: Part, fact: Fact) -> bool | None:
    """Did a measure get better? None when the author never said which way is good: neither that lower is better, nor on
    which side of a goal the measure should be. The engine then assumes that higher is better, which no title may claim."""
    favorable = fact.params.get("favorable")
    stated = fact.measure in part.run.inputs.lower_is_better or any(
        f.measure == fact.measure and f.params.get("goal_side") for f in part.ledger.facts)
    return favorable if stated else None


def _better(part: Part, whole: Fact, fact: Fact) -> bool | None:
    """Is this difference inside a subgroup one for the better? The verdict is stated for the whole and holds for its direction."""
    verdict = _stated_verdict(part, whole)
    return None if verdict is None or not whole.value.number else verdict is (fact.value.number * whole.value.number > 0)


def _picked_group(facts: list[Fact]) -> Fact | None:
    """The first of these results where they are different measures of one and the same subgroup: a decision on that group."""
    same = len({str(fact.subspace) for fact in facts}) == 1 and facts[0].subspace
    return facts[0] if same and len({fact.measure for fact in facts}) > 1 else None


def _is_clear(fact: Fact) -> bool:
    """Is a difference told apart from zero by its interval?"""
    low, high = fact.value.ci_low, fact.value.ci_high
    return None not in (low, high) and low * high > 0


def _departs(fact: Fact, whole: Fact) -> bool:
    """Does a subgroup surely differ from the whole, whatever its own direction? The subgroups must differ among themselves
    (the test for it is under the engine's significance level) and the interval of this one must leave the whole out."""
    alpha = read_registry_yaml("insight", "detectors.yaml")["significance_level"]["value"]
    p, low, high = fact.params.get("interaction_p"), fact.value.ci_low, fact.value.ci_high
    return None not in (p, low, high) and p < alpha and not low <= whole.value.number <= high


def _step_at_date(part: Part, lead: Fact) -> Fact | None:
    """How far a series stood from its earlier trend at the date that parts it, where `lead` is the trend on one side of that
    date and the step is told apart from none."""
    if claim_kind(lead) != "stretch_trend":
        return None
    return next((f for f in part.ledger.facts if claim_kind(f) == "stretch_jump" and separated(f) and (f.method_id, f.measure, f.subspace) == (
        lead.method_id, lead.measure, lead.subspace)), None)


def _both_sides(trends: list[Fact], language: str, facts: dict[str, Fact] | None = None, form: str = "") -> Line:
    """The trends before and after a date in one line, for a place where the date and the measure are named already. With the
    `facts` of the report, one that is unclear by period has the interval of that reading beside it (`form` "period"), and in
    "full" every interval with what counts as one case there."""
    ids = []

    def side(fact: Fact) -> str:
        other, kind = _by_period(fact, facts or {}), "_rows" if row_level_only(fact) else "" if separated(fact) else "_unclear"
        ids.extend([fact.id, *([other.id] if other and form else [])])
        full = form == "full" and (other or kind == "_unclear" and fact.value.ci_low is not None)
        words = {"interval": interval(fact, language, with_unit=False)} if full else {}
        if other and form:
            words |= {"case": counted_as(fact, language), "period": counted_as(fact, language, period=True),
                      "period_interval": interval(other, language, with_unit=False)}
        return phrase(language, f"stretch_side{kind}" + ("_full" if full else "_period" if other and form else ""),
                      value=number(fact, language), per=per, **words)

    before, after = sorted(trends, key=lambda fact: fact.params["first_period"])
    per = before.params["per"]
    per = pack(language).get("every", {}).get(per, per)
    text = ascii_minus(phrase(language, "stretch_sides", per=per, before=side(before), after=side(after)))
    return Line(text, ids)


def _by_period(fact: Fact, facts: dict[str, Fact]) -> Fact | None:
    """The same trend with every period as one case, where that makes it unclear."""
    return facts.get(f"{fact.id}.by_{fact.params.get('per')}")


def _with_period(line: Line, facts: dict[str, Fact], language: str) -> Line:
    """The line with the interval behind "unclear by month" at its end, where it speaks of such a trend and does not give it."""
    for fact in filter(None, map(facts.get, line.fact_ids)):
        other = _by_period(fact, facts)
        if other and not _gives_interval([line.text], other, language):
            bounds = f"({ascii_minus(interval(other, language, with_unit=False))})"
            return line.then(" ", Line(bounds, [other.id], _bounds_spans(bounds, other, language) if line.spans else []))
    return line


def _period_reading(line: Line, facts: dict[str, Fact], language: str) -> Line:
    """The line with the interval by period in the place of the one by row, where it speaks of a trend that is unclear by period."""
    for fact in filter(None, map(facts.get, line.fact_ids)):
        other = _by_period(fact, facts)
        rows, months = (ascii_minus(interval(f, language, with_unit=False)) if f else "" for f in (fact, other))
        start = line.text.find(rows) if other and months not in line.text else -1
        if start < 0:
            continue
        end, by = start + len(rows), len(months) - len(rows)
        spans = [*(span for span in line.spans if span.end <= start), *(_shifted(_bounds_spans(months, other, language), start) if line.spans else []),
                 *_shifted([span for span in line.spans if span.start >= end], by)]
        return Line(line.text[:start] + months + line.text[end:], list(dict.fromkeys([*line.fact_ids, other.id])), spans)
    return line


def _bounds_spans(text: str, fact: Fact, language: str) -> list[NumberSpan]:
    return bind_numbers(text, [(fact, "ci_level"), (fact, "ci_low"), (fact, "ci_high")], language)


def _stretch_piece(piece: Line, known: list[Fact], words: list[str], facts: dict[str, Fact], language: str) -> Line:
    """What the source line says of one side of a date: without its interval where the text beside the picture gives it, and
    with what counts as one case where that decides how to read it."""
    for fact in known if not piece.spans else ():
        stretch, bounds = fact_context(fact, language).get("stretch"), ascii_minus(interval(fact, language))
        if claim_kind(fact) != "stretch_trend" or not stretch or not piece.text.startswith(ascii_minus(stretch)) or bounds not in piece.text:
            continue
        if _gives_interval(words, fact, language):
            return Line(piece.text.replace(f", {bounds}", ""), piece.fact_ids)
        if other := _by_period(fact, facts):
            named = ascii_minus(", ".join(phrase(language, "interval_by", interval=bounds if one is fact else interval(one, language),
                                                 case=counted_as(fact, language, period=one is other)) for one in (fact, other)))
            return Line(piece.text.replace(bounds, named), [*piece.fact_ids, other.id])
    return piece


def _other_periods(part: Part, lead: Fact) -> list[Fact]:
    """The trends that the method of `lead` found for the other parts of the same series, before or after a date: both of
    them where `lead` is the step between the two."""
    start = lead.params.get("first_period")
    if claim_kind(lead) != "stretch_jump" and (lead.type != "F08" or start is None):
        return []
    return [f for f in part.ledger.facts if f.type == "F08" and (f.method_id, f.measure, f.subspace) == (
        lead.method_id, lead.measure, lead.subspace) and f.params.get("first_period") not in (None, start)]


def _shared_ranges(panel: Panel, parts: tuple[Part, Part]) -> list[list[float] | None]:
    """[the range of the value axis of each picture], so that one length means one value in both, or None for each where they
    do not show the same split. Counts of two groups of different size are set to the same share of their own total."""
    first, second = panel.pictures
    none: list[list[float] | None] = [None, None]
    if (first.view, first.measure, first.aggregation, first.basis, first.dims) != (
            second.view, second.measure, second.aggregation, second.basis, second.dims):
        return none
    charts = [next((c for c in part.charts if c.id == item.figure_id), None) for item, part in zip(panel.pictures, parts)]
    if None in charts or len({(c.draw_function, *(str(c.options.get(k)) for k in ("value_axis", "value_unit", "orientation")))
                              for c in charts}) > 1 or any("value" not in c.fields for c in charts):
        return none
    drawn = []
    for chart, part in zip(charts, parts):
        columns = [chart.fields[role] for role in ("value", "lower", "upper", "target") if chart.fields.get(role)]
        table = part.tables[chart.id][columns].apply(pd.to_numeric, errors="coerce")
        whole = float(table[chart.fields["value"]].sum())
        if charts[0].options.get("value_unit") != "%" and first.aggregation == "count" and whole > 0:
            if chart.options.get("value_axis") == "percent":
                table, whole = table * 100 / whole, 1.0
        else:
            whole = 1.0
        drawn.append((float(table.min().min()) / whole, float(table.max().max()) / whole, whole))
    low, high = min(0.0, *(d[0] for d in drawn)), max(0.0, *(d[1] for d in drawn))
    return [[low * whole, high * whole] for *_, whole in drawn] if high > low else none


def _resized(part: Part, figure_id: str, box: Box, extra: dict[str, Any] | None = None) -> tuple[ChartSpec, list[str]] | None:
    """The chart at another size, and with these `extra` options, with the texts in it, or None when it cannot be drawn
    there as well as before."""
    run, own = part.run, figure_id.removeprefix(f"{part.run.id}_")
    chart = next((c for c in run.story.charts if c.id == own), None)
    if chart is not None and extra:
        chart = chart.model_copy(update={"options": {**chart.options, **extra}})
    figure = next((f for f in run.plan.figures if f.spec.id == own), None)
    if chart is None or figure is None:
        return None
    exhibit = run.plan.selection.exhibit(figure.exhibit_id)
    tables = run.plan.selection.sources[exhibit.source_id].tables
    parts = load_selection_rules().handover["tables"].get(exhibit.table_name, {}).get("parts", [exhibit.table_name])
    area = Size(width=round(box.width), height=round(box.height))
    forms, unit = [chart.options], chart.options.get("value_unit")
    if unit and f"({unit})" in str(chart.options.get("value_axis_label")):      # the axis title says it: the marks need not
        forms.append({**chart.options, "value_unit": ""})
    for options in forms:
        drawn, audit = chart.model_copy(update={"size": area, "options": options}, deep=True), Audit()
        if _scale_collides(drawn, run.story.tables[own], run.inputs.language, run.plan.group_colors):
            continue
        check_figure(drawn, run.story.tables[own], run.ledger, run.profile, run.inputs.language, audit,
                     sources=[tables[name] for name in parts if name in tables], group_colors=run.plan.group_colors,
                     names=run.deck.names)
        if own in audit.figures and not set(audit.failures) - set(run.story.audit.failures):
            scoped = next(c for c in part.charts if c.id == figure_id)
            return scoped.model_copy(update={"size": area, "options": options}), audit.figures[own]
    return None


def _scale_collides(chart: ChartSpec, table: pd.DataFrame, language: str, group_colors: dict[str, dict[str, str]]) -> bool:
    """Do the labels of an axis run into each other at this size, or can the chart not be drawn at all?"""
    entry, = figure_entries([chart], [])
    before = set(plt.get_fignums())
    try:
        fig = draw.draw(entry["draw_function"], table.copy(), entry["fields"], entry["options"],
                        make_style("default", language, *entry["size"], group_colors=group_colors))
        fig.canvas.draw()
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                low, high = sorted(axis.get_view_interval())
                boxes = [tick.label1.get_window_extent() for tick in axis.get_major_ticks()
                         if low <= tick.get_loc() <= high and tick.label1.get_visible() and tick.label1.get_text().strip()]
                if any(a.overlaps(b) for a, b in combinations(boxes, 2)):
                    return True
        return False
    except Exception:       # a drawing plug-in can raise anything; the picture then keeps the size it was made for
        return True
    finally:
        for number_ in set(plt.get_fignums()) - before:
            plt.close(number_)


def _only_typed_names(message: str, names: list[str], ledger: FactLedger, profile: DataProfile) -> bool:
    """Does this number finding come only from a title the author typed ("Q3 review")? Such a name is no result."""
    left = message.rpartition(" (")[2].removesuffix(")")
    for name in names:
        if name in message:
            for reason in problems(name, ledger, profile):
                left = left.replace(reason, "", 1)
    return not left.strip(", ")


# ================================================================ plan and provenance

def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def provenance(report: ReportSpec, out_dir: Path) -> dict[str, Any]:
    """The exact version of every table and of the script that made it. Stops when one is missing."""
    def entry(path: Path, what: str) -> dict[str, str]:
        if not path.is_file():
            raise SpecError(f"{what} not found: {path}")
        try:                                # relative, so that the record does not name the person's folders
            shown = Path(os.path.relpath(path, out_dir)).as_posix()
        except ValueError:                  # another drive
            shown = path.name
        return {"path": shown, "sha256": _sha256(path)}

    tables = {}
    for name, table in report.tables.items():
        tables[name] = {**entry(table.path, f"table {name}: data file"), "sheet": table.sheet,
                        "made_by": entry(table.made_by, f"table {name}: made_by script") if table.made_by else None}
    return {"tables": tables, "sections": [{"id": s.id, "kind": s.kind, "table": s.table} for s in report.sections]}


def _fact_entry(fact: Fact, section: str, language: str) -> dict[str, Any]:
    value = fact.value
    entry = {"ref": _reference(fact.id, section), "shown_as": number(fact, language), "definition": fact.definition,
             "value": value.number, "unit": value.unit, "n": value.n, "measure": fact.measure,
             "about": [f"{f.field}={f.value}" for f in [*fact.subspace, *fact.focus]], "direction": fact.direction,
             "answers": [name.partition(":")[2] for name in fact.answers]}
    if value.ci_low is not None:
        entry["interval"] = {"low": value.ci_low, "high": value.ci_high, "level": value.ci_level, "kind": value.ci_kind}
    return entry


def section_plan(part: Part, failures: list[str]) -> dict[str, Any]:
    """What a section found, for the person or agent who writes the report around it."""
    run, language, registry = part.run, part.run.inputs.language, load_selection_rules().registry
    answer = next(e for e in part.answer().elements if e.id == "title")
    titles = {e.figure_id: slide.title_text() for slide in part.slides for e in slide.elements if e.kind == "figure"}
    questions = {sq.id: sq.text for sq in run.question.sub_questions}
    unanswered = [sq.id for sq in open_questions(run.question, run.analysis, run.plan)]
    in_appendix = _answered_in_appendix(run)
    # What the person asked and no fact says, in the words of the model that read the facts.
    left = [{"id": item.id, "question": text} for item in (run.plan.answer.asked if run.plan.answer else []) if item.of_person
            for text in item.missing]
    # A question whose method ran without a picture on any slide is not answered for a reader of the deck.
    unanswered += [sq for sq in run.plan.needs_attention if sq not in in_appendix and sq not in unanswered]
    charts = []
    for figure in run.plan.figures:
        record, chart_id = figure.record, f"{run.id}_{figure.spec.id}"
        charts.append({
            "id": chart_id, "chart": record.chosen, "name": registry.get(record.chosen).name_en,
            "placement": figure.placement, "drawn": chart_id in titles, "title": titles.get(chart_id),
            "why": next(point.reason for point in record.points if point.name == "chart"),
            "alternatives": [c.registry_id for c in sorted(record.candidates, key=lambda c: c.rank or 0)
                             if c.passed_hard_rules and c.registry_id != record.chosen]})
    return {
        "id": run.id, "title": part.title, "kind": run.spec.kind, "table": run.spec.table,
        "source": run.profile.source, "rows": run.profile.n_rows, "question": run.spec.question,
        "answer": {"text": answer.text, "facts": [_reference(fid, run.id) for fid in answer.fact_ids]},
        "findings": [{"title": _title(part, figure), "facts": [_reference(scoped_id(figure.title_fact_id, run.id), run.id)],
                      "chart": f"{run.id}_{figure.spec.id}", "sub_questions": list(figure.sub_question_ids)}
                     for figure in run.plan.body() if f"{run.id}_{figure.spec.id}" in titles],
        "charts": charts,
        "facts": [_fact_entry(fact, run.id, language) for fact in part.ledger.facts
                  if not fact.id.startswith(f"{run.id}:FIG.")],         # single cells of a chart's table
        "checks": [{"label": c.label, "status": c.status, "detail": c.detail}
                   for c in [*run.profile.quality_checks, *run.ledger.trust_checks]],
        "unanswered": left + [{"id": sq, "question": questions.get(sq, sq)} for sq in unanswered if sq not in {x["id"] for x in left}],
        "appendix_only": [{"id": sq, "question": questions.get(sq, sq)} for sq in in_appendix if sq not in unanswered],
        "not_run": list(run.analysis.not_run), "number_check_failures": failures}


def _answered_in_appendix(run: SectionRun) -> list[str]:
    """The sub-questions without a slide in the main part that a picture of the appendix answers."""
    found = []
    for sq in run.question.sub_questions:
        if sq.id not in run.plan.needs_attention:
            continue
        for figure in run.plan.appendix():
            facts = [run.ledger.get(fid) for fid in (figure.title_fact_id, *figure.annotation_fact_ids)]
            if sq.id in figure.sub_question_ids or any(answers_question(fact, sq, run.question) for fact in facts):
                found.append(sq.id)
                break
    return found


def _result_key(part: Part, fact: Fact) -> tuple | None:
    """What a fact states, whichever section found it. The size of a difference is the same from either side."""
    if fact.value.number is None or fact.id.startswith("@") or not fact.focus:
        return None
    groups = {(f.field, str(f.value)) for f in fact.focus}
    if fact.params.get("baseline") is not None:
        groups.add((fact.focus[0].field, str(fact.params["baseline"])))
    inside = frozenset((s.field, str(s.value)) for s in fact.subspace)
    return (part.run.spec.table, fact.measure, fact.type, frozenset(groups), inside, fact.value.unit,
            float(f"{abs(fact.value.number):.9g}"))


def _compared(part: Part) -> Line:
    """The answer of a section. Where the question compares two groups and the answer gives the value of one of them, it is
    their difference instead: one value alone does not say which group is ahead, or by how much. Where it is the trend on one
    side of a date, the step at that date comes first."""
    answer, question, language = Line.of(_element(part.answer(), "title")), part.run.question, part.run.inputs.language
    lead = next((f for f in part.ledger.facts if f.id in answer.fact_ids[:1]), None)
    gap = lead and (_difference(part, lead) or _step_at_date(part, lead))
    if not gap:
        return answer
    pages = [Line.of(_element(slide, "title")) for slide in part.slides if slide.kind == "evidence"]
    own = next((line for line in pages if line.fact_ids[:1] == [gap.id]), None)
    return own or Line(ascii_minus(template(gap, language, question)), [gap.id])


def _difference(part: Part, lead: Fact) -> Fact | None:
    """The difference between the two groups of the question, where `lead` is the value of one of them."""
    asked = {b.field for b in part.run.question.breakdowns}
    if lead.type != "F01" or len(lead.focus) != 1 or lead.focus[0].field not in asked:
        return None
    column = lead.focus[0].field
    alike = [f for f in part.ledger.facts if (f.measure, f.subspace) == (lead.measure, lead.subspace) and len(f.focus) == 1
             and f.focus[0].field == column]
    if len({str(f.focus[0].value) for f in alike if f.type == "F01"}) != 2:
        return None
    unit = "pp" if lead.value.unit == "%" else lead.value.unit
    return next((f for f in alike if f.type == "F02" and f.params.get("baseline") and f.value.unit == unit
                 and f.value.number is not None), None)


def _default_headline(part: Part, headline: str | None = None) -> str:
    """Said when several sections have no summary of the author: the deck then opens with one section's answer, or with a
    `headline` that sets the answers of two sections against each other."""
    answer = _compared(part).text
    if headline not in (None, answer):
        return (f"summary: the report file has no `summary`, so the headline of the whole report was put together from the "
                f"answers of its sections: {headline!r}. Write `summary` to say what the sections mean together")
    return (f"summary: the report file has no `summary`, so the headline of the whole report is the answer of section "
            f"{part.run.id} ({part.title}): {answer!r}. Write `summary` to say what the sections mean together")


def _title(part: Part, figure) -> str:
    return next(slide.title_text() for slide in part.slides for e in slide.elements
                if e.kind == "figure" and e.figure_id == f"{part.run.id}_{figure.spec.id}")


def _unresolved(report: ReportSpec, author: _Author) -> list[str]:
    found, reasons = [], {step.because for step in report.next_steps}
    for where, text in report.author_texts():
        try:
            author.line(text, where, action=where.startswith("next step") and text not in reasons)
        except SpecError as exc:
            found.append(str(exc))
    return found


# ================================================================ the deck read as a whole

def check_merged(deck: DeckSpec, assembly: _Assembly) -> SemanticReport:
    """Does the merged deck agree with itself? The final slides are read against every section's facts, question and
    dates. What a section's own check found on a slide that was kept is added under the slide id of this deck."""
    scopes, results = {}, []
    for part in assembly.parts:
        run = part.run
        question = run.question.model_copy(update={"sub_questions": [
            sq.model_copy(update={"id": f"{run.id}:{sq.id}"}) for sq in run.question.sub_questions]})
        scopes[run.id] = Scope(run.spec.title, question, run.profile)
        results += [SimpleNamespace(fact_ids=[scoped_id(fid, run.id) for fid in result.fact_ids], tables=result.tables)
                    for result in run.analysis.results]
    issues = check_semantic(deck, assembly.ledger, assembly.profile, SimpleNamespace(results=results), None,
                            sections=scopes, tables=assembly.merged.tables).issues
    seen = {(issue.rule, issue.slide_id) for issue in issues}
    for part in assembly.parts:
        run = part.run
        for issue in check_semantic(run.deck, run.ledger, run.profile, run.analysis, run.question, tables=run.story.tables).issues:
            place = assembly.numbers.get((run.id, issue.slide_id))
            if place and (issue.rule, place) not in seen and assembly.kept(issue.message, run.id):
                issues.append(SemanticIssue(rule=issue.rule, severity=issue.severity, slide_id=place,
                                            message=assembly.moved(issue.message, run.id), detail=issue.detail))
    issues.sort(key=lambda issue: (issue.severity != "blocker", issue.rule))
    return SemanticReport(issues=issues, passed=all(issue.severity != "blocker" for issue in issues))


# ================================================================ compose

@dataclass
class ComposeOutcome:
    out_dir: Path
    provenance: dict[str, Any]
    plan: dict[str, Any] | None = None          # set by plan_only
    export: ExportResult | None = None          # set by a full compose
    deck: DeckSpec | None = None
    files: dict[str, Path] = field(default_factory=dict)
    unanswered: list[str] = field(default_factory=list)     # what the person asked and nothing answers


def compose_report(report: ReportSpec, out_dir: Path, *, plan_only: bool = False, llm=None, compare_formats: bool = True,
                   on_sections: Callable[[list[SectionRun]], None] | None = None) -> ComposeOutcome:
    """Analyse every section, check each against its own ledger, then write the plan or the one merged deck.

    `llm` answers for every section instead of the client its inputs ask for. `compare_formats=False` skips the
    three-format comparison and the script re-run. `on_sections` sees the analysed sections before anything is made of
    them; an error it raises stops the report.
    """
    config.load_text(report.language)                   # unknown language stops here
    out = Path(out_dir).resolve()
    record = out / RECORD_DIR
    origin = provenance(report, out)
    files = {"provenance": _write_json(record / "provenance.json", origin)}

    runs = run_sections(report, out, llm)
    if on_sections is not None:
        on_sections(runs)
    failures = {run.id: audit_section(run) for run in runs}
    parts = [scope_section(run) for run in runs]
    ledger = merge_ledgers(parts)
    profile = _merge_profiles(parts, report.title)

    declared = _Author.of(report, ledger, profile, _declared_names(report, parts))
    explanations, unused = ask_explanations(report, parts, declared, llm) if plan_only or not any(failures.values()) else ([], [])
    if plan_only:
        plan = {"title": report.title, "language": report.language, "tables": origin["tables"],
                "sections": [section_plan(part, failures[part.run.id]) for part in parts],
                "given": [s.id for s in report.sections if s.kind == "given"],
                "warnings": [_default_headline(parts[0])] if len(parts) > 1 and report.summary is None else [],
                "explanations": [{"name": item.name, "places": item.places, "helps": item.reason} for item in explanations],
                "problems_in_author_text": _unresolved(report, declared)}
        files["plan"] = _write_json(out / "plan.json", plan)
        files["facts"] = _write_json(out / "facts.json", {
            _reference(fact.id, part.run.id): fact.model_dump(mode="json") for part in parts for fact in part.ledger.facts})
        return ComposeOutcome(out, origin, plan=plan, files=files, unanswered=[
            text for part in parts for text in _named(part, pipeline.unanswered(part.run.question, part.run.plan, part.run.deck), parts)])

    if any(failures.values()):
        raise SpecError("numbers on the slides that the section's own data does not support:\n" + "\n".join(
            f"  - section {name}: {text}" for name, texts in failures.items() for text in texts))

    colors = _merge_colors(parts)
    assembly = _Assembly(report, parts, ledger, profile, colors, explanations)
    deck, merged = assembly.build(), assembly.merged
    merged.omitted += [f"{config.phrase(report.language, 'explanations', 'not_drawn')}: {text}" for text in unused]
    if assembly.diagrams.diagrams:
        files["diagram_evidence"] = record / "diagram_evidence.md"
        files["diagram_evidence"].write_text(assembly.diagrams.evidence_markdown(), encoding="utf-8")
    files["story_plan"] = _write_json(record / "story_plan.json", assembly.record)
    dump_spec_file(ledger, record / "ledger.json")
    findings = verification(deck, merged, record, report.purpose, questions=assembly.question_lines())
    lint = pipeline.lint_failures(findings, merged)
    semantic = check_merged(deck, assembly)
    dump_spec_file(semantic, record / "semantic.json")
    findings += [issue_line(issue) for issue in semantic.issues]
    save_bundle(Bundle(deck, merged.charts, merged.scenes, merged.tables, ledger, profile, colors), record / BUNDLE_DIR)
    result = export_deck(deck, merged.charts, merged.scenes, merged.tables, ledger, out_dir=out,
                         language=report.language, purpose=report.purpose, verify=compare_formats, profile=profile,
                         group_colors=colors)
    result.checks.update(pipeline.deck_checks(lint, semantic))
    names = [text for text in (report.title, report.subtitle, *(s.title for s in report.sections),
                               *(step.owner for step in report.next_steps)) if text]
    typed = [a for a in result.needs_attention
             if a.where == "numbers" and _only_typed_names(a.message, names, ledger, profile)]
    result.needs_attention[:] = [a for a in result.needs_attention if a not in typed]
    if typed:
        result.checks["numbers"]["failures"] = [text for text in result.checks["numbers"]["failures"]
                                                if text not in {a.message for a in typed}]
        result.needs_attention.append(Attention(
            "note", "report file", "titles typed there hold digits that are not traced to the data"))
    pipeline._attention(result, findings, merged, record)
    return ComposeOutcome(out, origin, export=result, deck=deck, files={**files, **result.files}, unanswered=[
        text for part in parts for text in _named(part, assembly.unanswered(part, deck), parts)])


def _named(part: Part, texts: list[str], parts: list[Part]) -> list[str]:
    """What a section leaves open, with its title where the report has several."""
    return [f"{part.title}: {text}" for text in texts] if len(parts) > 1 else texts
