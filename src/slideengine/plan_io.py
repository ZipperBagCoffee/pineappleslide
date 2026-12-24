"""What a report was made from, and the lock that lets a planned analysis be used again.

`compose --plan` writes record/plan_lock.json beside its plan. `compose --from-plan DIR` makes the report from that plan:
the inputs must be the same bytes, the model is not asked again (its recorded answers are replayed), the analysis is
calculated once more, and the report stops when a result is not the planned one. Nothing but JSON and YAML is read, and
no result is taken from the plan's files, so a changed file there can stop a report but never put a number into it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from . import __version__
from .question.llm import RECORD_SUBDIR
from .specs import GivenChart, ReportSpec, RunInputs, Spec, SpecError, dump_spec_file, load_spec_file
from .story.wording import display, format_number

RECORD_DIR, LOCK_FILE, PROVENANCE_FILE = "record", "plan_lock.json", "provenance.json"
# Where a run reads, writes and gets its model answers from: these say nothing about what is analysed.
_PLACES = ("data_path", "out_dir", "llm", "replay_dir")
SHOWN_CHANGES = 3           # engine default: changed results named per section and kind in a message


# ================================================================ files and versions

def sha256(path: Path, what: str = "file") -> str:
    if not Path(path).is_file():
        raise SpecError(f"{what} not found: {path}")
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _entry(path: Path, out_dir: Path, what: str) -> dict[str, str]:
    digest = sha256(path, what)
    try:                                    # relative, so that the record does not name the person's folders
        shown = Path(os.path.relpath(path, out_dir)).as_posix()
    except ValueError:                      # another drive
        shown = Path(path).name
    return {"path": shown, "sha256": digest}


@lru_cache(maxsize=1)
def engine() -> dict[str, Any]:
    """The engine that makes this report: its version, one hash of its code and rules, and the packages it uses."""
    folder, digest = Path(__file__).resolve().parent, hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    try:
        needed = metadata.requires("slideengine") or []
    except metadata.PackageNotFoundError:           # run from a source folder that was never installed
        needed = []
    packages = {}
    for name in (re.match(r"[\w.-]+", line)[0] for line in needed if "extra ==" not in line):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"version": __version__, "source_sha256": digest.hexdigest(), "python": platform.python_version(),
            "packages": packages}


# ================================================================ what is analysed

class AnalysisInputs(Spec):
    """Everything that decides the result of one analysis, files by their content."""

    data_sha256: str
    sheet: str | int | None = None
    encoding: str | None = None
    options: dict[str, Any]                                 # the run inputs that are not a file and not the default
    files: dict[str, str] = Field(default_factory=dict)     # run input -> SHA-256 of the file it names
    labels: dict[str, str] = Field(default_factory=dict)    # column -> the name a reader sees


def analysis_inputs(inputs: RunInputs, what: str = "run", **table: Any) -> AnalysisInputs:
    apart = {*_PLACES, "labels"}            # labels are compared by column
    given = inputs.model_dump(exclude=apart, exclude_defaults=True)
    files = {name: value for name, value in given.items() if isinstance(value, Path)}
    options = inputs.model_dump(mode="json", exclude={*apart, *files}, exclude_defaults=True)
    return AnalysisInputs(data_sha256=sha256(inputs.data_path, f"{what}: data file"), options=options,
                          **{"labels": inputs.labels, **table},
                          files={name: sha256(path, f"{what}: {name}") for name, path in files.items()})


def report_inputs(report: ReportSpec, out_dir: Path) -> dict[str, AnalysisInputs]:
    """The inputs of every analysed section. Titles, order, author text and layout options are not among them."""
    from .compose import expand_sections            # compose loads every stage

    found = {}
    for section, inputs in expand_sections(report, out_dir):
        if inputs is not None:
            table = report.tables[section.table]
            found[section.id] = analysis_inputs(inputs, f"table {section.table}", sheet=table.sheet,
                                                encoding=table.encoding, labels=report.labels)
    return found


# ================================================================ provenance

def _write_provenance(out_dir: Path, entries: dict[str, Any]) -> Path:
    """Add to the provenance record of a report; `compose` has already written its tables there."""
    path = Path(out_dir) / RECORD_DIR / PROVENANCE_FILE
    known = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**known, **entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def record_run(inputs: RunInputs) -> Path:
    """The provenance of a report on one table."""
    out = Path(inputs.out_dir).resolve()
    return _write_provenance(out, {"purpose": inputs.purpose, "engine": engine(), "data": _entry(inputs.data_path, out, "data file"),
                                   "inputs": analysis_inputs(inputs).model_dump(mode="json")})


def record_report(report_file: Path, report: ReportSpec, inputs: dict[str, AnalysisInputs], out_dir: Path,
                  plan: "Plan | None" = None) -> Path:
    """The provenance of a composed report, besides its tables: the report file, the engine, what every section was
    asked, the author's own charts, and the plan it was made from."""
    out = Path(out_dir).resolve()
    charts = {}
    for section in report.sections:
        if section.chart_path:
            what = f"section {section.id}: chart"
            data = section.chart_path.parent / load_spec_file(GivenChart, section.chart_path, what).data
            charts[section.id] = {**_entry(section.chart_path, out, what), "data": _entry(data, out, f"{what} data")}
    return _write_provenance(out, {
        "purpose": report.purpose, "engine": engine(), "report_file": _entry(report_file, out, "report file"),
        "inputs": {name: item.model_dump(mode="json") for name, item in inputs.items()}, "given_charts": charts,
        "from_plan": {**_entry(plan.path, out, "plan"), "notes": plan.notes(report)} if plan else None})


# ================================================================ the lock

class SectionResult(Spec):
    """What a person sees of a planned section: its numbers as a slide prints them, its titles and its charts."""

    facts: dict[str, str]                                   # fact id -> its number, sample size and interval
    titles: list[str]
    charts: dict[str, str]                                  # figure id -> chart registry id


class LockedSection(Spec):
    inputs: AnalysisInputs
    columns: list[str]                                      # of its table: a label of another column does not concern it
    answers: dict[str, str]                                 # recorded model answer -> SHA-256
    result: SectionResult


class PlanLock(Spec):
    format: Literal[1] = 1
    engine: dict[str, Any]
    scripts: dict[str, str]                                 # table -> SHA-256 of the script that made it
    sections: dict[str, LockedSection]


def _answers_folder(out_dir: Path, section: str) -> Path:
    return Path(out_dir).joinpath(RECORD_DIR, "sections", section, *RECORD_SUBDIR)


def _hashes(folder: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted(folder.glob("*.json"))}


def section_result(run) -> SectionResult:
    language = run.inputs.language

    def shown(fact) -> str:
        value, form = fact.value, display(fact, language)
        text = format_number(value.number, *form)
        if value.n is not None:
            text += f", n = {value.n}"
        if value.ci_low is not None and value.ci_high is not None:
            text += f", interval {format_number(value.ci_low, *form)} to {format_number(value.ci_high, *form)}"
        return text

    return SectionResult(
        facts={fact.id: shown(fact) for fact in run.plan.ledger.facts},
        titles=[slide.title_text() for slide in run.deck.slides],
        charts={figure.spec.id: figure.spec.registry_id for figure in run.plan.figures})


def _scripts(report: ReportSpec) -> dict[str, str]:
    return {name: sha256(table.made_by, f"table {name}: made_by script")
            for name, table in report.tables.items() if table.made_by}


def save_plan(report: ReportSpec, inputs: dict[str, AnalysisInputs], runs: list, out_dir: Path) -> Path:
    """Lock a plan that was just written. `inputs` were read before the analysis, `runs` are its sections."""
    out = Path(out_dir).resolve()
    lock = PlanLock(engine=engine(), scripts=_scripts(report), sections={
        run.id: LockedSection(inputs=inputs[run.id], columns=[c.name for c in run.profile.columns],
                              answers=_hashes(_answers_folder(out, run.id)), result=section_result(run))
        for run in runs})
    path = out / RECORD_DIR / LOCK_FILE
    dump_spec_file(lock, path)
    return path


class Plan:
    """A plan folder that a report is made from."""

    def __init__(self, folder: Path):
        self.folder, self.given = Path(folder).resolve(), Path(folder).as_posix()
        self.path = self.folder / RECORD_DIR / LOCK_FILE
        if not self.path.is_file():
            raise SpecError(f"{folder}: holds no plan to use again ({RECORD_DIR}/{LOCK_FILE} is missing). Write one with "
                            f"`compose REPORT_YAML --plan --out {self.given}`")
        self.lock = load_spec_file(PlanLock, self.path, f"plan {self.path.name}")

    def locked(self, report: ReportSpec, inputs: dict[str, AnalysisInputs], out_dir: Path) -> ReportSpec:
        """The report with every analysis bound to the plan's recorded answers. Stops when the report asks for an
        analysis the plan does not hold. Sections may be left out or reordered, and author text may change."""
        if Path(out_dir).resolve() == self.folder:
            raise SpecError(f"--out {Path(out_dir).as_posix()}: is the folder of the plan. Write the report into another folder, "
                            "so that the plan stays as it was approved")
        changes = [text for name, now in inputs.items() for text in self._changes(name, now)]
        if changes:
            raise SpecError(
                f"the report asks for an analysis that the plan in {self.given} does not hold:\n"
                + "\n".join(f"  - {text}" for text in changes)
                + "\nRun `compose --plan` again and look at the new results, or undo these changes. Section titles and their "
                  "order, given sections, summary and next steps can change without a new plan")
        sections = []
        for section in report.sections:
            if section.id in inputs:
                replay = bool(self.lock.sections[section.id].answers)
                section = section.model_copy(update={
                    "llm": "replay" if replay else "none",
                    "replay_dir": _answers_folder(self.folder, section.id) if replay else None})
            sections.append(section)
        return report.model_copy(update={"sections": sections})

    def _changes(self, name: str, now: AnalysisInputs) -> list[str]:
        section = self.lock.sections.get(name)
        if section is None:
            return [f"section {name}: was not analysed (planned: {', '.join(self.lock.sections)})"]
        old, found = section.inputs, []
        if now.data_sha256 != old.data_sha256:
            found.append("its data file has other content")
        found += _differences({"sheet": old.sheet, "encoding": old.encoding, **old.options},
                              {"sheet": now.sheet, "encoding": now.encoding, **now.options})
        for field in sorted(old.files.keys() | now.files.keys()):
            if old.files.get(field) != now.files.get(field):
                found.append(f"the file of {field} has other content" if field in old.files and field in now.files
                             else f"{field} was {'added' if field in now.files else 'removed'}")
        found += [f"label of {text}" for text in _differences(
            *({column: label for column, label in labels.items() if column in section.columns}
              for labels in (old.labels, now.labels)))]
        if _hashes(_answers_folder(self.folder, name)) != section.answers:
            found.append("the model answers recorded in the plan folder were changed")
        return [f"section {name}: {text}" for text in found]

    def check(self, runs: list) -> None:
        """Stop when an analysis did not give the planned result: other numbers, titles or charts."""
        found = []
        for run in runs:
            old, now = self.lock.sections[run.id].result, section_result(run)
            for what, planned, made in (("fact", old.facts, now.facts), ("chart", old.charts, now.charts),
                                        ("title", _numbered(old.titles), _numbered(now.titles))):
                texts = _differences(planned, made)
                found += [f"section {run.id}: {what} {text}" for text in texts[:SHOWN_CHANGES]]
                if len(texts) > SHOWN_CHANGES:
                    found.append(f"section {run.id}: and {len(texts) - SHOWN_CHANGES} more of its {what}s")
        if found:
            cause = ("The engine changed after the plan was made" if self.engine_changed() else
                     "The inputs and the engine are those of the plan, so its record or an installed package changed")
            raise SpecError("the analysis no longer gives the planned results:\n" + "\n".join(f"  - {text}" for text in found)
                            + f"\n{cause}. Run `compose --plan` again and look at the new results")

    def engine_changed(self) -> bool:
        return self.lock.engine.get("source_sha256") != engine()["source_sha256"]

    def notes(self, report: ReportSpec) -> list[str]:
        """What changed after the plan without changing its results."""
        found = [f"table {name}: its made_by script changed after the plan, the table did not. Run the script again if the "
                 "table should follow it" for name, digest in _scripts(report).items()
                 if name in self.lock.scripts and self.lock.scripts[name] != digest]
        if self.engine_changed():
            found.append("the engine changed after the plan; the planned numbers, titles and charts came out the same")
        return found


def _numbered(titles: list[str]) -> dict[str, str]:
    return {str(number): title for number, title in enumerate(titles, 1)}


def _differences(old: dict[str, Any], now: dict[str, Any]) -> list[str]:
    def shown(value: Any) -> str:
        text = "not given" if value is None else json.dumps(value, ensure_ascii=False)
        return text if len(text) <= 80 else text[:77] + "..."

    return [f"{name} was {shown(old.get(name))}, is now {shown(now.get(name))}"
            for name in dict.fromkeys([*old, *now]) if old.get(name) != now.get(name)]
