"""Grounding: every element of a diagram is checked against the evidence it names.

    text_span   the quoted words must be in the reference text, character for character
                (after the normalisation of registry/diagrams/grounding.yaml)
    fact        the fact id must be in the fact ledger
    data        the column must be in the data profile ("@rows_..." names a row count of the profile)

One element without found evidence and the diagram is not drawn; the report says which
(ticket D001_T012 AC4; research doc 11 rule J1, doc 13 sections 4.2 and 7.2). What this
cannot tell is whether found words really support the element: that needs a reader.

Numbers: a number shown in a node comes only from the fact named by value_fact_id or from
a row count of the data profile; a number written inside a label must be in its evidence.
Counts of a count flow must be conserved, and a driver tree's parts must give their parent
(doc 13 section 6.3). Claim status: a cause line keeps a status above hypothesis only when
the groups were assigned at random and a fact that allows causal wording backs it; a status
is lowered, never raised (doc 13 section 4.6).

Drawings that explain (D018): a count of items or marks must be stated in the text, in digits or in words; a line
through two items needs a text that speaks of one; a lane is not given a status its quote contradicts,
and no label of a way says that something was recorded, simulated or not tested unless its quote says so.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..draw import format_number
from ..specs import DataProfile, DiagramSpec, Evidence, FactLedger, SpecError, load_spec
from .registry import GroundingRules, load_grounding
from .structure import (OPTION_MODELS, AlternativesOptions, Lane, Marks, ReferenceChangeOptions, TimelineOptions,
                        labelled_options, parse_date, stated_sides, usable_icons)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


class GroundingError(SpecError):
    """An element has no found evidence, or the numbers do not add up. Carries the report."""

    def __init__(self, message: str, report: "GroundingReport") -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class ElementRecord:
    element: str                # "node n1", "edge n1 -> n2", "option x_axis"
    text: str                   # the label shown (or "" for a line without label)
    evidence: str               # where it comes from, readable
    claim_status: str           # after the status rules
    grounded: bool
    note: str = ""              # why not grounded, or what was changed

    def line(self) -> str:
        shown = f" {self.text!r}" if self.text else ""
        result = "grounded" if self.grounded else "NOT GROUNDED"
        return f"{self.element}{shown} <- {self.evidence} | {self.claim_status} | {result}" + (f" ({self.note})" if self.note else "")


@dataclass
class GroundingReport:
    """Element -> evidence -> claim status, for a person to read."""

    diagram_id: str
    records: list[ElementRecord] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)          # numbers that are missing or do not add up

    @property
    def ok(self) -> bool:
        return not self.problems and all(record.grounded for record in self.records)

    def ungrounded(self) -> list[ElementRecord]:
        return [record for record in self.records if not record.grounded]

    def lines(self) -> list[str]:
        return [record.line() for record in self.records] + [f"numbers: {problem}" for problem in self.problems]

    def to_markdown(self) -> str:
        def cell(text: str) -> str:
            return text.replace("|", "\\|").replace("\n", " ")

        rows = ["| Element | Text | Evidence | Claim status | Result |", "|---|---|---|---|---|"]
        for r in self.records:
            result = "grounded" if r.grounded else "not grounded"
            rows.append(f"| {cell(r.element)} | {cell(r.text)} | {cell(r.evidence)} | {r.claim_status} | "
                        f"{result}{': ' + cell(r.note) if r.note else ''} |")
        text = f"### Diagram {self.diagram_id}\n\n" + "\n".join(rows) + "\n"
        if self.problems:
            text += "\nNumbers:\n" + "\n".join(f"- {problem}" for problem in self.problems) + "\n"
        return text

    def failure(self) -> str:
        """What is wrong, for the message of a diagram that is not drawn."""
        lines = [f"{r.element}{' ' + repr(r.text) if r.text else ''}: {r.note}" for r in self.ungrounded()]
        return "\n".join(f"  - {line}" for line in lines + self.problems)


# ---------------------------------------------------------------- numbers shown in nodes

@dataclass(frozen=True)
class NodeValue:
    number: float
    decimals: int
    unit: str
    source: str                 # "fact <id>" or "data profile, <which count>"

    def text(self) -> str:
        return format_number(self.number, self.decimals, self.unit)


def _profile_count(ref: str, profile: DataProfile | None) -> int | None:
    if profile is None or profile.n_rows_in_file is None:
        return None
    return {"@rows_in_file": profile.n_rows_in_file, "@rows_analysed": profile.n_rows,
            "@rows_removed": profile.n_rows_in_file - profile.n_rows}[ref]


def node_values(spec: DiagramSpec, ledger: FactLedger | None, profile: DataProfile | None) -> tuple[dict[str, NodeValue], list[str]]:
    """The number each node shows, with its source; and what is missing."""
    counts = load_grounding().profile_counts
    values: dict[str, NodeValue] = {}
    problems: list[str] = []
    for node in spec.nodes:
        if node.value_fact_id is not None:
            fact = next((f for f in ledger.facts if f.id == node.value_fact_id), None) if ledger else None
            if fact is None:
                problems.append(f"node {node.id!r} shows the value of fact {node.value_fact_id!r}, which is not in the fact ledger")
            elif math.isnan(fact.value.number):
                problems.append(f"node {node.id!r}: fact {fact.id!r} has no value")
            else:
                values[node.id] = NodeValue(fact.value.number, fact.value.display_decimals, fact.value.unit, f"fact {fact.id}")
        elif node.evidence.kind == "data" and node.evidence.ref in counts:
            count = _profile_count(node.evidence.ref, profile)
            if count is None:
                problems.append(f"node {node.id!r} shows {node.evidence.ref} but the data profile does not record the rows of the file")
            else:
                values[node.id] = NodeValue(float(count), 0, "", f"data profile, {counts[node.evidence.ref]}")
    return values, problems


def check_count_flow(spec: DiagramSpec, values: dict[str, NodeValue]) -> list[str]:
    """What came in = what went on + what was excluded, at every node counts leave from (research doc 11 check G15)."""
    labels = {node.id: node.label for node in spec.nodes}
    problems = [f"node {node.id!r} ({node.label}) shows no count" for node in spec.nodes if node.id not in values]
    leaving: dict[str, list[str]] = {}
    for edge in spec.edges:
        leaving.setdefault(edge.source, []).append(edge.target)
    for source, targets in leaving.items():
        if source not in values or any(target not in values for target in targets):
            continue
        came_in = values[source].number
        went_out = sum(values[target].number for target in targets)
        if abs(came_in - went_out) > 1e-9:
            parts = " + ".join(f"{values[t].number:,.0f} ({labels[t]})" for t in targets)
            problems.append(f"counts are not conserved at {labels[source]!r}: {came_in:,.0f} came in, "
                            f"{went_out:,.0f} left ({parts}); difference {came_in - went_out:+,.0f}")
    return problems


def check_driver_tree(spec: DiagramSpec, values: dict[str, NodeValue]) -> list[str]:
    """Each parent equals the sum or product of its parts, to the parent's shown decimals (research doc 11 check G13)."""
    labels = {node.id: node.label for node in spec.nodes}
    operators = spec.options.get("operators") or {}
    parts: dict[str, list[str]] = {}
    for edge in spec.edges:
        parts.setdefault(edge.source, []).append(edge.target)
    problems = []
    for parent, children in parts.items():
        operator = operators.get(parent)
        if operator not in ("sum", "product") or parent not in values or any(child not in values for child in children):
            continue
        numbers = [values[child].number for child in children]
        made = math.fsum(numbers) if operator == "sum" else math.prod(numbers)
        tolerance = 0.5 * 10 ** -values[parent].decimals            # half a unit of the last shown digit
        if abs(values[parent].number - made) > tolerance:
            problems.append(f"{labels[parent]!r} is {values[parent].text()} but the {operator} of its parts "
                            f"({', '.join(labels[child] for child in children)}) is "
                            f"{format_number(made, values[parent].decimals, values[parent].unit)}")
    return problems


# ---------------------------------------------------------------- evidence

def normalise(text: str, rules: GroundingRules) -> str:
    match = rules.quote_match
    for old, new in match.replace.items():
        text = text.replace(old, new)
    if match.collapse_whitespace:
        text = " ".join(text.split())
    return text.casefold() if match.ignore_case else text


class _Sources:
    """What evidence can be looked up in."""

    def __init__(self, reference_text: str | None, ledger: FactLedger | None, profile: DataProfile | None) -> None:
        self.rules = load_grounding()
        self.reference = normalise(reference_text, self.rules) if reference_text is not None else None
        self.facts = {fact.id: fact for fact in ledger.facts} if ledger is not None else None
        self.profile = profile

    def find(self, evidence: Evidence) -> tuple[bool, str, str]:
        """(found, readable evidence, why not)."""
        if evidence.kind == "text_span":
            shown = f"reference text: \"{evidence.quote}\""
            if self.reference is None:
                return False, shown, "no reference text was given to check the quote against"
            if normalise(evidence.quote or "", self.rules) not in self.reference:
                return False, shown, "the quoted words are not in the reference text"
            return True, shown, ""
        if evidence.kind == "fact":
            shown = f"fact {evidence.ref}"
            if self.facts is None:
                return False, shown, "no fact ledger was given"
            if evidence.ref not in self.facts:
                return False, shown, f"no fact {evidence.ref!r} in the fact ledger"
            return True, f"{shown}: {self.facts[evidence.ref].definition}", ""
        if evidence.ref in self.rules.profile_counts:
            shown = f"data profile: {self.rules.profile_counts[evidence.ref]}"
            if _profile_count(evidence.ref, self.profile) is None:
                return False, shown, "the data profile does not record the rows of the file"
            return True, shown, ""
        shown = f"data column {evidence.ref}"
        if self.profile is None:
            return False, shown, "no data profile was given"
        if not self.profile.has_column(evidence.ref):
            return False, shown, f"the data has no column {evidence.ref!r}"
        return True, shown, ""

    def basis(self, evidence: Evidence) -> str:
        """The text in which a number written in a label must be found."""
        if evidence.kind == "text_span":
            return normalise(evidence.quote or "", self.rules)
        if evidence.kind == "fact" and self.facts and evidence.ref in self.facts:
            fact = self.facts[evidence.ref]
            pieces = [fact.definition, format_number(fact.value.number, fact.value.display_decimals, fact.value.unit),
                      " ".join(f"{pair.field} {pair.value}" for pair in [*fact.focus, *fact.subspace]), str(fact.params)]
            return normalise(" ".join(pieces), self.rules)
        return normalise(evidence.ref, self.rules)

    def date_in_column(self, date, column: str) -> tuple[bool, str]:
        """Is the date inside the time range the profile records for this column?"""
        found = self.profile.column(column) if self.profile is not None and self.profile.has_column(column) else None
        if found is None or found.type != "T" or not (found.time_start and found.time_end):
            return False, f"column {column!r} is not a time column with a recorded range"
        start, end = (parse_date(text[:10]) for text in (found.time_start, found.time_end))
        if not start <= date <= end:
            return False, f"date {date.isoformat()} is outside the range of column {column!r} ({found.time_start} to {found.time_end})"
        return True, ""

    def check(self, text: str, evidence: Evidence, extra_numbers: str = "") -> tuple[bool, str, str]:
        found, shown, why = self.find(evidence)
        if found:
            basis = self.basis(evidence)
            loose = [number for number in _NUMBER.findall(f"{text} {extra_numbers}") if number not in basis]
            if loose:
                return False, shown, f"number(s) {', '.join(loose)} are shown (label or date) but are not in the evidence"
        return found, shown, why


def states_number(text: str, number: int, rules: GroundingRules) -> bool:
    """Does the text give this number, in digits or written out?"""
    words = rules.number_words.get(number)
    return (re.search(rf"(?<![\d.,]){number}(?![\d]|[.,]\d)", text) is not None
            or words is not None and re.search(rf"(?<![^\W\d_])(?:{words})(?![a-z])", text, re.IGNORECASE) is not None)


def _check_items(spec: DiagramSpec, options: ReferenceChangeOptions, sources: _Sources) -> list[str]:
    """Items that no words of their own name must at least be counted by the text; a line needs a text about a line."""
    quotes = [e.quote or "" for e in [*(n.evidence for n in spec.nodes), *(v.evidence for v in options.views)]]
    problems = []
    shared: dict[str, int] = {}
    for node in spec.nodes:
        if normalise(node.label, sources.rules) not in sources.basis(node.evidence):
            shared[sources.basis(node.evidence)] = shared.get(sources.basis(node.evidence), 0) + 1
    for quote, count in shared.items():
        if count > 1 and not states_number(" ".join(quotes), len(spec.nodes), sources.rules):
            problems.append(f"{len(spec.nodes)} items are drawn, but the quoted words do not say that there are {len(spec.nodes)}")
            break
    # The rule may be stated once and the views quote its consequence, so the whole text may speak of the line.
    if len(options.views[0].basis) == 2 and not re.search(sources.rules.line_words, sources.reference or " ".join(quotes), re.IGNORECASE):
        problems.append("a line through two items would be drawn, but the text speaks of no line, slope or trend")
    return problems


def _statuses_said(quote: str, rules: GroundingRules) -> list[str]:
    """The statuses the words name; a denied one ("not recorded") is not named."""
    def named(status: str) -> bool:
        return any(status == "untested" or not (re.search(rules.denied_before, quote[:word.start()], re.IGNORECASE)
                                                or re.search(rules.denied_after, quote[word.end():], re.IGNORECASE))
                   for word in re.finditer(getattr(rules.status_words, status), quote, re.IGNORECASE))

    return [status for status in type(rules.status_words).model_fields if named(status)]


def unsupported_statuses(label: str, quote: str, rules: GroundingRules) -> list[str]:
    """What a label says about how something came about (recorded, simulated, untested ...) and its quote does not."""
    said = _statuses_said(quote, rules)
    return [status for status in _statuses_said(label, rules) if status not in said]


def _check_origin(label: str, evidence: Evidence, rules: GroundingRules) -> str:
    """Why this label of a way may not be drawn: a reader would take its word for how the result came about. "" when it may."""
    loose = unsupported_statuses(label, evidence.quote or "", rules) if evidence.kind == "text_span" else []
    return f"the label says {' and '.join(loose)}, but the quoted words do not" if loose else ""


def _check_status(lane: Lane, rules: GroundingRules) -> tuple[bool, bool, str]:
    """(may the lane be drawn, may it show its status, note).

    Only a quote can say how a result came about; a fact or a column does not. A simulation or a recalculation is made
    from records, so "recorded" beside one of them names what went in. "untested" beside another status speaks of
    something else than this result.
    """
    if lane.status is None:
        return True, False, ""
    if lane.evidence.kind != "text_span":
        return True, False, f"status {lane.status} left out: only quoted words can say it"
    said = _statuses_said(lane.evidence.quote or "", rules)
    if said and lane.status not in said:
        return False, False, f"it is given as {lane.status}, but the quoted words say {' and '.join(said)}"
    derived = [status for status in said if status in ("recalculated", "simulated")]
    meant = derived or [status for status in said if status == "recorded"] or said
    if meant == [lane.status]:
        return True, True, f"status {lane.status}: in the quoted words"
    return True, False, (f"status {lane.status} left out: the quoted words " +
                         (f"say {' and '.join(said)}" if said else "do not say it"))


def _check_marks(marks: Marks, sources: _Sources) -> tuple[bool, str, str]:
    found, shown, why = sources.check(marks.label or "", marks.evidence)
    if found:
        counts = {marks.total, *([marks.used] if marks.used else []), *([marks.used + marks.maybe] if marks.maybe else [])}
        unsaid = [str(n) for n in sorted(counts) if not states_number(sources.basis(marks.evidence), n, sources.rules)]
        if unsaid:
            return False, shown, f"the marks count {', '.join(unsaid)}, which the evidence does not state"
    return found, shown, why


def ground(spec: DiagramSpec, *, reference_text: str | None = None, ledger: FactLedger | None = None,
           profile: DataProfile | None = None, randomized: bool | None = None) -> tuple[DiagramSpec, GroundingReport]:
    """Check every node, line and labelled option against its evidence and apply the claim status rules.

    Returns the spec with lowered statuses, without lane statuses that no quote states, and the report. The report's `ok` says whether the diagram may be drawn.
    """
    sources = _Sources(reference_text, ledger, profile)
    rules = sources.rules
    report = GroundingReport(diagram_id=spec.id)
    options = load_spec(OPTION_MODELS[spec.template], spec.options, f"options of diagram {spec.id!r}")
    dates = options.dates if isinstance(options, TimelineOptions) else {}

    for node in spec.nodes:
        # A timeline's date is a number on the picture too: its year must be in the quote or the fact,
        # or the date must lie inside the time range of the data column it cites.
        date = parse_date(dates[node.id]) if node.id in dates else None
        in_words = date is not None and node.evidence.kind != "data"
        found, shown, why = sources.check(node.label, node.evidence, f"{date.year:04d}" if in_words else "")
        if found and date is not None and node.evidence.kind == "data":
            found, why = sources.date_in_column(date, node.evidence.ref)
        if found and isinstance(options, AlternativesOptions):
            why = _check_origin(node.label, node.evidence, rules)
            found = not why
        notes = [why] if why else []
        if found and node.evidence.kind == "text_span" and sources.reference is not None:
            notes.append("label is in the text word for word" if normalise(node.label, rules) in sources.reference
                         else "label is not in the text word for word")
        report.records.append(ElementRecord(f"node {node.id}", node.label, shown, node.claim_status, found, "; ".join(notes)))

    rule = rules.claim_status.cause_edge
    edges = []
    for edge in spec.edges:
        found, shown, why = sources.check(edge.label or "", edge.evidence)
        status, notes = edge.claim_status, [why] if why else []
        if edge.kind == "cause" and status != rule.lowered_to:
            fact = sources.facts.get(edge.evidence.ref) if sources.facts and edge.evidence.kind == "fact" else None
            supported = ((randomized is True or not rule.needs_randomized)
                         and edge.evidence.kind == rule.needs_evidence_kind
                         and (not rule.needs_fact_causal_language or (fact is not None and fact.causal_language_allowed)))
            if not supported:
                notes.append(f"lowered from {status} to {rule.lowered_to}: a cause needs random assignment and a fact that allows causal wording")
                status = rule.lowered_to
        if status in rules.claim_status.dashed:
            notes.append("drawn dashed")
        edges.append(edge if status == edge.claim_status else edge.model_copy(update={"claim_status": status}))
        report.records.append(ElementRecord(f"edge {edge.source} -> {edge.target}", edge.label or "", shown, status,
                                            found, "; ".join(notes)))

    unsaid: set[str] = set()                                    # lanes whose status is not shown
    for name, item in labelled_options(options):
        texts = " ".join(filter(None, [item.label, getattr(item, "low", ""), getattr(item, "high", ""), getattr(item, "result", "")]))
        found, shown, why = sources.check(texts, item.evidence)
        if found and isinstance(item, Lane):
            found, shows_status, why = _check_status(item, rules)
            if origin := _check_origin(item.label, item.evidence, rules):
                found, why = False, origin
            if not shows_status:
                unsaid.add(item.id)
        if found and name == "axis" and len(set(map(tuple, stated_sides(spec, options)))) > 1:
            why = "left out: the results do not say which way is up on this axis"
        report.records.append(ElementRecord(f"option {name}", texts if name.endswith("axis") or name.startswith("view") else item.label,
                                            shown, item.claim_status, found, why))
    if isinstance(options, AlternativesOptions):
        for node_id, marks in options.marks.items():
            found, shown, why = _check_marks(marks, sources)
            report.records.append(ElementRecord(f"marks {node_id}", marks.label or f"{marks.used} of {marks.total}", shown,
                                                "observed", found, why))
    if isinstance(options, ReferenceChangeOptions):
        report.problems.extend(_check_items(spec, options, sources))
        report.records.append(ElementRecord("positions", "", "invented by the engine to explain the idea; not data", "example", True))
    icons, left_out = usable_icons(spec, options)
    owners = {node.id: node.label for node in spec.nodes} | {lane.id: lane.label for lane in getattr(options, "lanes", [])}
    report.records.extend(ElementRecord(f"pictogram {place}", icon, f"stands for {owners[place]!r}", "example", True,
                                        "whether it depicts the thing was not checked") for place, icon in icons.items())
    report.records.extend(ElementRecord(f"pictogram {note.split(':')[0]}", "", "none", "example", True, f"left out: {note}")
                          for note in left_out)

    values, missing = node_values(spec, ledger, profile)
    report.problems.extend(missing)
    if spec.template == "count_flow":
        report.problems.extend(check_count_flow(spec, values))
    if spec.template == "driver_tree":
        report.problems.extend(check_driver_tree(spec, values))
    changes: dict = {"edges": edges}
    if unsaid:
        changes["options"] = spec.options | {"lanes": [lane | {"status": None} if lane["id"] in unsaid else lane
                                                       for lane in spec.options["lanes"]]}
    return spec.model_copy(update=changes), report
