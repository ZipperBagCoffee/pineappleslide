"""Report spec: several questions on several tables, composed into one deck (`slideengine compose report.yaml`).

Every table is read as it is. Joining or reshaping tables is the work of a script outside the engine;
`made_by` names that script, so the record can say which version of it made the table.
Author text states a computed number only as {fact:<section id>/<fact id>}; `compose --plan` lists the ids.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, FiniteFloat, PositiveInt, model_validator

from .base import Audience, Purpose, Spec, load_spec, read_data_file
from .inputs import (AgendaItem, CausalDesign, ColumnRole, DomainDesign, LlmMode, ModelDesign, PairedSpec, TableRole,
                     Target)

SectionKind = Literal["question", "paired", "transition", "given"]

FACT_REFERENCE = re.compile(r"\{fact:([^{}/]+)/([^{}]+)\}")
# The id goes in front of figure ids, which name xlsx sheets. Excel allows 31 characters and the longest
# sheet of one figure is "D_driver_tree_nodes" (19), which with the "_" between them leaves 11.
SECTION_ID = r"^[a-z][a-z0-9_-]{0,10}$"

_TABLE_PATHS = ("path", "made_by")
_SECTION_PATHS = ("question_spec_path", "reference_text_path", "boundary_path", "replay_dir", "chart_path")


class DatasetRef(Spec):
    """One table: a text file, or one sheet of an xlsx file or table of a json file (the first that holds a table when `sheet` is not given)."""

    path: Path
    sheet: str | int | None = None
    encoding: str | None = None             # of a text file; None = the engine finds it out, and says so where it had to guess
    row_meaning: str | None = None
    made_by: Path | None = None             # the script that made this table; its SHA-256 goes into the record

    @model_validator(mode="after")
    def _check_file(self) -> "DatasetRef":
        in_sheets = self.path.suffix.lower() in (".xlsx", ".xlsm", ".json")
        if self.sheet is not None and not in_sheets:
            raise ValueError(f"{self.path.name}: a {self.path.suffix.lower().lstrip('.')} file has no sheets")
        if self.encoding is not None and in_sheets:
            raise ValueError(f"{self.path.name}: encoding applies to text files such as csv only")
        return self


class SectionSpec(Spec):
    """One part of the report. Everything below `question` has the name and meaning it has in RunInputs."""

    id: str = Field(pattern=SECTION_ID)
    title: str = Field(min_length=1)
    kind: SectionKind = "question"
    table: str | None = None                # key in ReportSpec.tables
    question: str = ""

    row_meaning: str | None = None          # wins over the one of the table
    randomized: bool | None = None
    units_repeat_across_groups: bool | None = None      # the same unit is measured under several groups
    causal_design: CausalDesign | None = None
    treatment_time: int | None = None
    cutoff: FiniteFloat | None = None
    bandwidth: FiniteFloat | None = None
    prior_alpha: FiniteFloat | None = None
    prior_beta: FiniteFloat | None = None
    planned_looks: list[PositiveInt] | None = None
    column_roles: dict[str, ColumnRole] | None = None
    table_roles: dict[TableRole, str] | None = None
    domain_design: DomainDesign | None = None
    domain_params: dict[str, Any] | None = None
    model_design: ModelDesign | None = None
    detailed_explanations: bool | None = None
    regularization: Literal["ridge", "lasso"] | None = None
    reference_period: str | None = Field(default=None, coerce_numbers_to_str=True)
    targets: list[Target] | None = None
    lower_is_better: list[str] | None = None
    pairs: list[PairedSpec] | None = None
    pair_correction: Literal["holm", "fdr_bh", "none"] | None = None
    state_order: list[str | int] | None = None
    agenda: list[AgendaItem] | None = None
    agenda_mode: Literal["replace", "extend"] | None = None
    reference_text_path: Path | None = None
    boundary_path: Path | None = None
    requested_charts: list[str] | None = None
    llm: LlmMode | None = None              # None: no model when question_spec_path is given, else auto
    replay_dir: Path | None = None
    question_spec_path: Path | None = None

    # kind "given": a slide the author writes from results of the other sections.
    headline: str = ""
    points: list[str] = Field(default_factory=list)
    kicker: str = ""
    source: str = ""
    chart_path: Path | None = None          # a GivenChart file (.yaml or .json)

    def run_options(self) -> dict[str, Any]:
        """The run inputs this section sets itself."""
        own = {"id", "title", "kind", "table", "question", *_GIVEN_FIELDS}
        return {name: value for name, value in self.model_dump(exclude=own).items() if value is not None}

    @model_validator(mode="after")
    def _check_kind(self) -> "SectionSpec":
        roles = set((self.column_roles or {}).values())
        if self.kind == "given":
            if not self.headline.strip() or not self.points:
                raise ValueError(f"section {self.id}: kind given needs a headline and points")
            if extra := sorted(self.run_options()):
                raise ValueError(f"section {self.id}: kind given runs no analysis, so it takes no {', '.join(extra)}")
            _check_points(self.points, f"section {self.id}")
            return self
        if not self.table or not self.question.strip():
            raise ValueError(f"section {self.id}: kind {self.kind} needs a table and a question")
        if extra := [name for name in _GIVEN_FIELDS if getattr(self, name)]:
            raise ValueError(f"section {self.id}: {', '.join(extra)} can only be used with kind given")
        if self.kind == "paired" and not self.pairs and "paired_measurement" not in roles:
            raise ValueError(f"section {self.id}: kind paired needs pairs or a paired_measurement column")
        if self.kind == "transition" and not {"state_from", "state_to"} <= roles:
            raise ValueError(f"section {self.id}: kind transition needs state_from and state_to in column_roles")
        return self


_GIVEN_FIELDS = ("headline", "points", "kicker", "source", "chart_path")


class GivenChart(Spec):
    """The picture of a given section: a chart of the registry, drawn from the author's own table."""

    chart: str                              # chart registry id
    data: Path                              # .csv, relative to this file
    fields: dict[str, str]                  # role in the chart -> column of the table
    options: dict[str, Any] = Field(default_factory=dict)


class SummarySpec(Spec):
    """The author's own executive summary, instead of the one made from the sections' answers."""

    headline: str = Field(min_length=1)
    points: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "SummarySpec":
        _check_points(self.points, "summary")
        return self


class NextStepSpec(Spec):
    action: str = Field(min_length=1)
    because: str = ""
    owner: str = ""


class ReportSpec(Spec):
    title: str = Field(min_length=1)
    subtitle: str | None = None
    language: str = "en"
    audience: Audience = "executive"
    purpose: Purpose = "present"
    tables: dict[str, DatasetRef] = Field(min_length=1)
    labels: dict[str, str] = Field(default_factory=dict)    # column -> how a reader says it, e.g. "Revenue (USD)"
    sections: list[SectionSpec] = Field(min_length=1)
    summary: SummarySpec | None = None
    next_steps: list[NextStepSpec] = Field(default_factory=list)
    names: list[str] = Field(default_factory=list)          # names that hold a digit ("Only 3"): it states no value

    # The most slides the report may have, cover and appendix included ("fewer than ten" is 9). Drawings that explain keep to
    # it as well. None: as many as the results need (report_plan.py).
    max_slides: PositiveInt | None = None
    dividers: bool = False                  # a slide in front of every section
    checks: Literal["combined", "per_section"] = "combined"     # one slide before the results, or one in every section

    def author_texts(self) -> list[tuple[str, str]]:
        """(where, text) of every text that may refer to facts."""
        texts = []
        for section in self.sections:
            if section.kind == "given":
                texts.append((f"section {section.id}: headline", section.headline))
                texts += [(f"section {section.id}: point {i}", text) for i, text in enumerate(section.points, 1)]
        if self.summary:
            texts.append(("summary: headline", self.summary.headline))
            texts += [(f"summary: point {i}", text) for i, text in enumerate(self.summary.points, 1)]
        for i, step in enumerate(self.next_steps, 1):
            texts += [(f"next step {i}", text) for text in (step.action, step.because) if text]
        return texts

    @model_validator(mode="after")
    def _fits_together(self) -> "ReportSpec":
        if plain := [name for name in self.names if not (re.search(r"\d", name) and re.search(r"[^\W\d_]", name))]:
            raise ValueError(f"names: a name has a digit and a letter (got {', '.join(map(repr, plain))}). A number that "
                             "states a result is written as {fact:<section id>/<fact id>}")
        ids = [section.id for section in self.sections]
        if repeated := sorted({name for name in ids if ids.count(name) > 1}):
            raise ValueError(f"section ids must differ (repeated: {', '.join(repeated)})")
        for section in self.sections:
            if section.table is not None and section.table not in self.tables:
                raise ValueError(f"section {section.id}: there is no table {section.table!r} "
                                 f"(tables: {', '.join(self.tables)})")
        analysed = [section.id for section in self.sections if section.kind != "given"]
        if not analysed:
            raise ValueError("a report needs at least one section that is not given")
        for where, text in self.author_texts():
            for name, _ in FACT_REFERENCE.findall(text):
                if name not in analysed:
                    raise ValueError(f"{where}: {name!r} is not an analysed section (sections: {', '.join(analysed)})")
            rest = FACT_REFERENCE.sub("", text)
            if "{" in rest or "}" in rest:
                raise ValueError(f"{where}: write a number as {{fact:<section id>/<fact id>}} (got {text!r})")
        return self


def _check_points(points: list[str], where: str) -> None:
    from ..config import load_limits            # config imports this package

    most = load_limits()["conclusion"]["max_points"]
    if len(points) > most:
        raise ValueError(f"{where}: at most {most} points fit one slide (got {len(points)})")
    if any(not text.strip() or "\n" in text for text in points):
        raise ValueError(f"{where}: every point is one line of text")


def load_report(path: Path) -> ReportSpec:
    """Read a report file. Paths in it are relative to the folder of the file."""
    path = Path(path)
    data = read_data_file(path)
    folder = path.resolve().parent

    def resolve(items: Any, names: tuple[str, ...]) -> None:
        for item in items:
            for name in names if isinstance(item, dict) else ():
                if isinstance(item.get(name), str):
                    item[name] = folder / item[name]

    if isinstance(data, dict):                  # anything else is reported by the validation below
        tables, sections = data.get("tables"), data.get("sections")
        resolve(tables.values() if isinstance(tables, dict) else (), _TABLE_PATHS)
        resolve(sections if isinstance(sections, list) else (), _SECTION_PATHS)
    return load_spec(ReportSpec, data, f"report {path.name}")
