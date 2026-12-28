"""Does the deck agree with itself? Every number can be right and the slides can still mislead when read together.

    check_semantic(deck, ledger, profile, analysis, question) -> SemanticReport
    check_semantic(deck, ledger, profile, analysis, None, sections={id: Scope(...)})      a deck merged by `compose`

  SEM-1  blocker  the limits call a sub-question unanswered, and another slide answers it by everything it asks for. A result
                  for a part of it (the largest category without its departments, one of four types) is no contradiction
  SEM-2  blocker  a breakdown leaves out part of the change, or its parts miss the total, and the slide does not say so
  SEM-3  warning  a mean over mostly zeros does not say which rows it covers
  SEM-4  blocker  subgroups are said to agree, and one with an interval that includes no difference is not mentioned
         warning  the slide says that some are uncertain, and not which
  SEM-5  warning  a contribution or share-change headline names a smaller part than the largest one and does not
                  mention the largest
  SEM-6  warning  one slide shows a lasting shift, another says nothing was unusual, and neither explains the difference
  SEM-7  blocker  the cover or the summary names a period (Q2, 상반기, 2025) and the data covers another one
         warning  the same, and the slide states the dates of the data; or two sections cover no common date
  SEM-8  warning  the source line gives the count of one part of the chart as its sample ("n = 540" of 1,050 rows)

A merged deck is held against each section's own facts, question and dates: the parts of a change in one section are
never added to those of another.

The thresholds and the words the checks look for are in `registry/story/rules.yaml`, section `semantic`. The notes that
keep an automatic deck clear of these findings are written by `story/planner.py: cautions`, from the same tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from ..analysis.registry import load_method_registry
from ..specs import Fact, FactLedger
from ..specs.base import Spec
from ..specs.deck import TextElement
from .numbers import rows_behind
from ..story.planner import (MISSING, answers_in_full, answers_question, contributions, is_calm, is_level_shift, missing_share, on_topic,
                             question_label, zero_share)
from ..story.wording import claim_kind, local_label, null_value, phrase, rules

HEADLINES = ("title", "card", "takeaway")            # where a slide says what matters most
EVIDENCE = ("conclusion", "section", "evidence", "appendix")       # the slides that can answer a sub-question

# Period words of a title, and the months each one means.
QUARTER = re.compile(r"(?<![A-Za-z0-9])Q([1-4])(?![A-Za-z0-9])|(?<!\d)([1-4])\s?분기(?!점)")
HALF = re.compile(r"(?<![A-Za-z0-9])H([12])(?![A-Za-z0-9])|(상반기)|(하반기)")
YEAR = re.compile(r"(?<![\d.,$€£¥₩-])((?:19|20)\d\d)(?![\d%]|[.,-]\d)")
SPAN_TO = re.compile(r"\s*(?:-|–|—|~|to|through|부터|에서)\s*")
MONTH = re.compile(r"(?<!\d)((?:19|20)\d\d)-(\d\d)(?!\d)")
SAMPLE_SIZE = re.compile(r"(?<![A-Za-z])n\s*=\s*(\d{1,3}(?:,\d{3})+|\d+)(?![.,]?\d)", re.I)


class SemanticIssue(Spec):
    rule: str = Field(pattern=r"^SEM-\d$")
    severity: Literal["blocker", "warning"]
    slide_id: str
    message: str
    detail: str = ""


class SemanticReport(Spec):
    issues: list[SemanticIssue] = Field(default_factory=list)
    passed: bool = True                              # no blocker


@dataclass
class Scope:
    """What one section of a merged deck was made from. The ids of its sub-questions carry the section ("s1:SQ1")."""

    title: str
    question: object
    profile: object


def _named_months(text: str) -> tuple[list[str], set[int], set[int]]:
    """(the period words of a text, their months, their years). "Q1-Q3" includes Q2, and a year alone has all months."""
    words, months, years = [], set(), set()
    for pattern, size, number in ((QUARTER, 3, lambda m: int(m[1] or m[2])),
                                  (HALF, 6, lambda m: int(m[1]) if m[1] else 1 if m[2] else 2)):
        found = list(pattern.finditer(text))
        for i, match in enumerate(found):
            first = last = number(match)
            if i and SPAN_TO.fullmatch(text[found[i - 1].end():match.start()]):
                first = min(first, number(found[i - 1]))
            words.append(match[0])
            months |= set(range((first - 1) * size + 1, last * size + 1))
    found = list(YEAR.finditer(text))
    for i, match in enumerate(found):
        first = last = int(match[1])
        if i and SPAN_TO.fullmatch(text[found[i - 1].end():match.start()]):
            first = min(first, int(found[i - 1][1]))
        words.append(match[0])
        years |= set(range(first, last + 1))
    return words, months or (set(range(1, 13)) if years else set()), years


def _data_months(scope: Scope) -> tuple[list[tuple[int, int]], str, str] | None:
    """Every (year, month) between the first and the last date a section analyses, and these two dates."""
    columns = [c for c in getattr(scope.profile, "columns", None) or [] if getattr(c, "time_start", None)
               and getattr(c, "time_end", None)]
    field, asked = getattr(scope.profile, "time_field", None), getattr(scope.question, "time", None)
    column = next((c for c in columns if c.name == field), columns[0] if columns else None)
    if column is None:
        return None
    start, end = column.name == field and getattr(scope.profile, "dates_analysed", None) or (column.time_start[:10], column.time_end[:10])
    if asked is not None:                            # the question can limit the analysis to a part of the data
        start = max(start, (asked.start or start)[:10])
        end = min(end, asked.end[:10]) if asked.end else end
    first, last = MONTH.match(start), MONTH.match(end)
    if not first or not last:
        return None
    a, b = (int(m[1]) * 12 + int(m[2]) - 1 for m in (first, last))
    return [(i // 12, i % 12 + 1) for i in range(a, b + 1)], start, end


@dataclass
class _Statement:
    """One sentence of a slide with the facts behind it. The texts of a card belong together."""

    slide: object
    part: str                                        # "title", "card", "takeaway", or the id of the element
    text: str
    facts: list[Fact]


class _Deck:
    def __init__(self, deck, ledger, profile, analysis, question, sections=None, tables=None):
        self.deck, self.ledger, self.analysis, self.tables = deck, ledger, analysis, tables or {}
        self.scopes: dict[str, Scope] = sections or {"": Scope("", question, profile)}
        self.known = {fact.id: fact for fact in ledger.facts}
        self.ledgers = {name: FactLedger.model_construct(facts=[f for f in ledger.facts if self.section(f) == name])
                        for name in self.scopes}
        self.limits = rules()["semantic"]
        self.slides = [slide for slide in deck.slides if slide.kind != "cover"]
        self.text = {slide.id: " ".join(e.text for e in self._texts(slide)) for slide in self.slides}
        self.statements = [s for slide in self.slides for s in self._statements(slide)]
        self.issues: list[SemanticIssue] = []

    # ------------------------------------------------------------ reading the slides

    def section(self, fact) -> str:
        """The section a fact comes from: "s1" for "s1:<fact>" and "@rows.s1", "" in the deck of a single run."""
        name = fact.id.rpartition(".")[2] if fact.id.startswith("@") else fact.id.partition(":")[0]
        return name if name in self.scopes else next(iter(self.scopes))

    @staticmethod
    def _texts(slide):
        return [e for e in slide.elements if isinstance(e, TextElement) and e.role != "page_number"]

    def _facts(self, ids) -> list[Fact]:
        return [self.known[fid] for fid in ids if fid in self.known]

    def _statements(self, slide):
        parts: dict[str, _Statement] = {}
        for e in self._texts(slide):
            if e.role in ("kicker", "source"):
                continue
            ids = [*e.fact_ids, *(span.fact_id for span in e.spans)]
            unit = re.match(r"(card|takeaway)_\d+|focus_", e.id)
            if unit:                                 # the name, the value and the context make one statement
                whole = parts.setdefault(unit[0], _Statement(slide, unit[1] or "card", "", []))
                whole.text = f"{whole.text} {e.text}".strip()
                whole.facts += [f for f in self._facts(ids) if f not in whole.facts]
                continue
            lines, start = e.text.split("\n"), 0
            for i, line in enumerate(lines):
                if e.spans and len(lines) > 1:       # a list with bound numbers: each line states its own
                    own = [span.fact_id for span in e.spans if start <= span.start < start + len(line)]
                else:
                    own = ids[i:i + 1] if len(ids) == len(lines) else ids
                parts[f"{e.id}/{i}"] = _Statement(slide, e.id, line, self._facts(own))
                start += len(line) + 1
        return list(parts.values())

    def shown(self, slide) -> list[Fact]:
        """The facts a slide states anywhere, each once."""
        ids = [*slide.fact_ids, *(fid for e in self._texts(slide) if e.role != "source" for fid in e.fact_ids)]
        return self._facts(dict.fromkeys(ids))

    def has(self, words: str, text: str) -> bool:
        return bool(re.search(self.limits[words], text, re.I))

    def report(self, rule, severity, slide, message, detail=""):
        issue = SemanticIssue(rule=rule, severity=severity, slide_id=slide.id, message=message, detail=detail)
        if issue not in self.issues:
            self.issues.append(issue)

    # ------------------------------------------------------------ the rules

    def unanswered_but_answered(self):
        """SEM-1"""
        lead = phrase(self.deck.language, "missing", question="").strip()
        for statement in self.statements:
            before, found, listed = statement.text.partition(lead)
            before = before.strip()
            if not found or (before and not before.endswith(":")):
                continue
            # In a merged deck the line starts with the title of the section(s) it is about.
            titles = before.removesuffix(":")
            named = [name for name, scope in self.scopes.items() if scope.title and scope.title in titles]
            for name in named or self.scopes:
                question = self.scopes[name].question
                labels: dict[str, list] = {}
                for sq in question.sub_questions:
                    labels.setdefault(question_label(sq, question, self.deck.language).casefold(), []).append(sq)
                    labels.setdefault(sq.text.casefold(), []).append(sq)
                for part in listed.split(" · "):
                    # "the result by department (shown by month): <question>" calls a part of it unanswered.
                    said = part.strip().casefold()
                    asked = {sq.id: sq for label, sqs in labels.items() if said == label or said.endswith(f"): {label}") for sq in sqs}
                    if len(asked) == 1:              # else no sub-question, or a wording several of them share
                        self._answered(statement, part.strip(), *asked.values(), name)

    def _answered(self, statement, part, sq, name):
        """Report the first slide that answers this sub-question of a section."""
        question = self.scopes[name].question
        for slide in (s for s in self.slides if s.kind in EVIDENCE):
            facts = [f for f in self.shown(slide) if self.section(f) == name and answers_question(f, sq, question)]
            facts += [f for s in self.statements if s.slide is slide and s.part in HEADLINES for f in s.facts
                      if self.section(f) == name and on_topic(f, sq, question)]
            # The analysis links a fact and a slide by the type of a result. Only one that covers what the question asks its
            # answer by, such as the department and the month, contradicts the limits.
            figures = [e.figure_id for e in slide.elements if e.kind == "figure"]
            drawn = [self.tables[figure_id] for figure_id in figures if figure_id in self.tables]
            linked = slide.sub_question_id == sq.id
            unread = linked and len(drawn) < len(figures)               # a picture nobody handed over can hold the answer
            if (linked or facts) and (unread or answers_in_full(sq, question, self.ledgers[name], facts, drawn)):
                self.report("SEM-1", "blocker", statement.slide, f"'{part}' is called unanswered, but {slide.id} answers it",
                            f"{sq.id} on {slide.id}" + (f" with {facts[0].id}" if facts else ""))
                return

    def incomplete_breakdowns(self):
        """SEM-2"""
        relative = load_method_registry().limits.get("decomposition.sum_tolerance")
        for slide in self.slides:
            if not any(e.kind == "figure" for e in slide.elements) or self.has("missing_explained", self.text[slide.id]):
                continue
            for fact in self.shown(slide):
                own = self.ledgers[self.section(fact)]
                share = missing_share(fact, own)
                if share >= self.limits["missing_share"]:
                    self.report("SEM-2", "blocker", slide,
                                f"{share:.1%} of the change is in rows with a missing category, and the slide does not say so",
                                fact.id)
                    break
                parts = contributions(fact, own)
                gap = sum(f.params["share_of_net_pct"] for f in parts) - 100
                if parts and gap == gap and abs(gap) > 100 * self._tolerance(parts, relative):
                    self.report("SEM-2", "blocker", slide,
                                f"the parts add up to {100 + gap:.1f}% of the total change, and the slide does not say so",
                                f"{fact.measure} by {fact.breakdown}: {len(parts)} parts")
                    break

    @staticmethod
    def _tolerance(parts, relative) -> float:
        """The rounding tolerance of the analysis is relative to the totals. Here it is a share of the net change."""
        net = abs(sum(f.value.number for f in parts))
        size = sum(abs(f.params.get("reference") or f.value.number) for f in parts)
        return relative * max(size / net, 1.0) if net else float("inf")

    def ambiguous_means(self):
        """SEM-3"""
        for s in self.statements:
            for fact in s.facts:
                share = zero_share(fact, self.scopes[self.section(fact)].profile)
                # A card stands alone. On other slides the source line can hold the note.
                text = s.text if s.part == "card" else self.text[s.slide.id]
                if share >= self.limits["zero_share"] and s.part in HEADLINES and not self.has("zeros_explained", text):
                    self.report("SEM-3", "warning", s.slide,
                                f"{share:.0%} of the values behind this mean are zero, and the slide does not say which rows "
                                "it covers", f"{fact.id}: {s.text}")

    def _doubtful(self, facts) -> list[str]:
        """The subgroups whose interval includes no difference, for the analyses these facts come from."""
        ids, names = {f.id for f in facts}, [name for f in facts for name in f.params.get("uncertain", ())]
        for result in self.analysis.results:
            table = result.tables.get("subgroup_effects")
            if table is None or (ids and not ids & set(result.fact_ids)):
                continue
            rows = table[~table["is_overall"].astype(bool)]
            crossing = rows[(rows["ci_low"] <= rows["null_value"]) & (rows["ci_high"] >= rows["null_value"])]
            names += list(crossing["label"])
        if not ids:                                  # a sentence without a fact: any subgroup estimate of the ledger
            names += [f.subspace[0].value for f in self.ledger.facts if f.subspace and "interaction_p" in f.params
                      and null_value(f) is not None and f.value.ci_low <= null_value(f) <= f.value.ci_high]
        return list(dict.fromkeys(names))

    def hidden_exceptions(self):
        """SEM-4"""
        for s in self.statements:
            counts = [f for f in s.facts if claim_kind(f) == "subgroup_count"]
            # A second picture of the same estimates can carry this fact under a title about its reference line.
            stated = any(re.search(rf"(?<![\d.]){f.value.number:g}(?![\d.]*\d)", s.text) for f in counts)
            if s.part not in HEADLINES or not (stated or self.has("subgroups_agree", s.text)):
                continue
            doubtful = self._doubtful(counts)
            text = self.text[s.slide.id] if s.part == "title" else s.text
            unnamed = [name for name in doubtful if not self._names(name.rpartition(" = ")[2], text)]
            if unnamed:
                hinted = len(unnamed) < len(doubtful) or self.has("subgroups_doubt", text)
                self.report("SEM-4", "warning" if hinted else "blocker", s.slide,
                            f"subgroups are said to agree, but the interval for {', '.join(unnamed)} includes no difference"
                            + (". The slide says that some are uncertain, and not which" if hinted else ""), s.text)

    @staticmethod
    def _names(name, text) -> bool:
        """Is this name in the text as a word of its own? "Mobile" is not named by "Mobile web" alone, but by "Mobile"."""
        shown = re.escape(name.replace("_", " ").casefold())
        return bool(re.search(rf"(?<![^\W_]){shown}(?![a-z0-9])", text.replace("_", " ").casefold()))

    def _rivals(self, fact) -> dict[str, float]:
        """{segment: size of its part of the change} for the breakdown this contribution belongs to, or the size of
        every share change in the same breakdown of the same rows: a department is no rival of a cost category. A part that moved against the whole and
        offset some of its change is negative where the analysis says so (`change_share`)."""
        own = self.ledgers[self.section(fact)]
        if fact.type == "F17" and fact.focus:
            return {f.focus[0].value: abs(f.value.number) for f in contributions(fact, own)}
        if fact.type == "F16" and fact.value.unit == "pp" and fact.focus:
            return {f.focus[0].value: abs(f.value.number) for f in own.facts
                    if (f.type, f.value.unit, f.measure, f.breakdown, f.subspace)
                    == ("F16", "pp", fact.measure, fact.breakdown, fact.subspace)
                    and f.focus and f.focus[0].field == fact.focus[0].field}
        if "change_share" in fact.params and fact.subspace:
            field = fact.subspace[0].field
            return {f.subspace[0].value: f.params["change_share"] for f in own.facts
                    if f.measure == fact.measure and "change_share" in f.params and f.subspace
                    and f.subspace[0].field == field}
        return {}

    def smaller_part_in_front(self):
        """SEM-5"""
        for s in self.statements:
            if s.part not in HEADLINES:
                continue
            for fact in s.facts:
                rivals = self._rivals(fact)
                if len(rivals) < 2:
                    continue
                name = (fact.focus or fact.subspace)[0].value
                top = max(rivals, key=lambda segment: abs(rivals[segment]))
                if top == MISSING or abs(rivals[top]) <= abs(rivals.get(name, rivals[top])):
                    continue
                text = self.text[s.slide.id].casefold()
                if not any(word.casefold() in text for word in (top, local_label(top.replace("_", " "), self.deck.language))):
                    self.report("SEM-5", "warning", s.slide,
                                f"{name} is in the headline, but {top} " + (
                                    "had the larger change in its share" if fact.type == "F16" else
                                    "changed more, against the change of the whole" if rivals[top] < 0 else
                                    "accounts for more of the change"), f"{fact.id}: {s.text}")

    def shift_against_calm(self):
        """SEM-6"""
        shifted = [(slide, f) for slide in self.slides for f in self.shown(slide) if is_level_shift(f)]
        for s in self.statements:
            calm = next((f for f in s.facts if is_calm(f)), None)
            if s.part not in HEADLINES or (calm is None and not self.has("nothing_unusual", s.text)):
                continue
            for slide, shift in shifted:
                about = {self.section(f) for f in ([calm] if calm else s.facts)} or {self.section(shift)}
                if slide is s.slide or (calm and calm.measure != shift.measure) or self.section(shift) not in about:
                    continue
                if not self.has("shift_explained", f"{self.text[slide.id]} {self.text[s.slide.id]}"):
                    self.report("SEM-6", "warning", s.slide,
                                f"{slide.id} shows a lasting shift, but this slide says nothing was unusual. "
                                "Say how the two differ", f"{shift.id}: {s.text}")
                    break

    def _is_the_finding(self, word, months, years, facts) -> bool:
        """Is the period part of the result itself ("costs peaked in 2023") instead of what the report covers?"""
        for fact in facts:
            if any(word in f.value for f in (*fact.focus, *fact.subspace)):
                return True
            dates = [(int(m[1]), int(m[2])) for value in fact.params.values() if isinstance(value, str)
                     for m in MONTH.finditer(value)]
            if dates and all(m in months and (not years or y in years) for y, m in dates):
                return True
        return False

    def period_mismatch(self):
        """SEM-7"""
        covered = {name: found for name, scope in self.scopes.items() if (found := _data_months(scope))}
        front = [s for s in self.deck.slides if s.kind in ("cover", "conclusion")]
        for slide in front if covered else ():
            texts = self._texts(slide)
            title = next((e for e in texts if e.id == "title" or e.role == "title"), None)
            words, months, years = _named_months(title.text) if title else ([], set(), set())
            facts = self._facts(title.fact_ids or slide.fact_ids[:1]) if title else []
            if not words or self._is_the_finding(words[0], months, years, facts):
                continue
            everything = " ".join(e.text for e in texts)
            for name, (actual, start, end) in covered.items():
                outside = [(y, m) for y, m in actual if m not in months or (years and y not in years)]
                if not outside:
                    continue
                disclosed = start[:7] in everything and end[:7] in everything
                what = f"the data of '{self.scopes[name].title}'" if self.scopes[name].title else "the data"
                self.report("SEM-7", "warning" if disclosed else "blocker", slide,
                            f"the title says {', '.join(dict.fromkeys(words))}, but {what} covers {start[:7]} to {end[:7]}",
                            title.text)
        for i, (a, first) in enumerate(covered.items()):
            for b, second in list(covered.items())[i + 1:]:
                if front and not set(first[0]) & set(second[0]):
                    self.report("SEM-7", "warning", front[0],
                                f"'{self.scopes[a].title}' covers {first[1][:7]} to {first[2][:7]} and "
                                f"'{self.scopes[b].title}' {second[1][:7]} to {second[2][:7]}: they have no month in common")


    def part_as_sample(self):
        """SEM-8"""
        for slide in self.slides:
            if not any(e.kind == "figure" for e in slide.elements):
                continue
            for e in self._texts(slide):
                printed = SAMPLE_SIZE.search(e.text) if e.role == "source" else None
                facts = self._facts(e.fact_ids or slide.fact_ids[:1])
                rows = rows_behind(facts[0], self.ledger) if printed and len(facts) == 1 else None
                size = int(printed[1].replace(",", "")) if printed else None
                if rows is not None and size == facts[0].value.number and size < rows:
                    self.report("SEM-8", "warning", slide,
                                f"the source says n = {size:,}, which is the count in the title, not the rows behind the chart "
                                f"({rows:,.0f} were analysed)", facts[0].id)


def check_semantic(deck, ledger, profile, analysis, question, tables: dict | None = None, *,
                   sections: dict[str, Scope] | None = None) -> SemanticReport:
    """`tables`: the table behind each picture of the deck, by the id of the picture. With them SEM-1 reads whether a picture
    covers what a question asks. Without them the link of a slide to a question counts as its answer."""
    checked = _Deck(deck, ledger, profile, analysis, question, sections, tables)
    checked.unanswered_but_answered()
    checked.incomplete_breakdowns()
    checked.ambiguous_means()
    checked.hidden_exceptions()
    checked.smaller_part_in_front()
    checked.shift_against_calm()
    checked.period_mismatch()
    checked.part_as_sample()
    checked.issues.sort(key=lambda issue: (issue.severity != "blocker", issue.rule))
    return SemanticReport(issues=checked.issues, passed=all(issue.severity != "blocker" for issue in checked.issues))


def issue_line(issue: SemanticIssue) -> str:
    """One line for the checks of the run: where, how serious and what."""
    return f"{issue.slide_id}: {issue.rule} {issue.severity}: {issue.message}"
