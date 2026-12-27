"""Which results of a report get a slide, seen over all of its sections at once.

    evidence = read_evidence(part, cited)                    one entry per picture a section drew
    plan = plan_report(evidence, max_slides=..., other_slides=...)

A section plans its own pictures without knowing the others, so a report made by joining sections repeats itself. Here
every picture is asked what it adds to the ones before it:

  the same numbers      A split as counts and as shares, or one median found by two methods, is one message. The picture
                        that shows most of what the author refers to stays, and after that the most detailed one.
  a further question    The first picture that answers a sub-question gets its own place.
  a companion           A picture that answers nothing new shares a slide with a related one when there is room. Beside
                        two pictures its result is stated in words.
  a value of the whole  Where the question asks how groups differ, one median or rate over all of them answers nothing
                        and gets no slide. A total does: the groups add up to it.
  a finding on the side What a scan of the data turned up, or the subgroups of a question that asks for none, gets no slide
                        once every question is answered. A subgroup that certainly goes against the whole is no side issue.
  a step of the method  Draws, tuning and learning curves give way to a picture of the data that answers the same question.

Of the pictures of moves between two states, the one that shows which state led to which stays: how many stayed, rose and
fell can be told in words beside it (`Evidence.owed`), and the paths cannot. Of two measures compared across the same groups,
the one that made the groups comes second: that shops which only grew have a higher trend than those which only shrank says
nothing new.

Related pictures stand side by side: the same breakdown of the same table, the same split of another table, or the same
view of another measure. Two measures the author asked to compare across the same groups come before any other partner. The
sizes of these groups stand in the source line of such a pair, so a picture that only counts the groups is told in words
there. The report's own limit (`max_slides`) is met by joining slides first and by leaving out second.
A drawing that explains a relation (`explanation_places`) goes where it costs the reader no page: into the picture's place on
a slide of the author's text, or beside a picture that has a slide to itself. Only then does it get a page of its own.

A picture that alone answers a sub-question, that was asked for by name or that holds a number the author refers to is
never left out for it: the plan then says how many slides are needed. Everything that has no slide is named with the reason.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from . import config
from .config import read_registry_yaml
from .render.style import line_height_px
from .story.material import scoped_id
from .story.planner import _has_time_axis
from .story.wording import number

PAIR_LAYOUT = "two_panel_compare"
PANELS = 2                                  # the pictures that layout holds (registry/layouts.yaml)
# Fact types that state a split itself: the values, their differences, their shares and their order. Each can be worked out
# from the values. Against a plan, over time or as a cause of a change (the other types) a split says something new.
_OF_THE_SPLIT = ("F01", "F02", "F04", "F06")
_SUBGROUPS, _TREND = "F18", "F08"           # fact types: how an effect holds in parts of the data, the slope of a series
_ESTIMATES = (_SUBGROUPS, _TREND)
_ADDS_UP = ("sum", "count", "count_distinct")              # over all groups, these are the total of the groups
# Analysis tables that hold steps of a method (resamples, trial settings, folds) and no row or group of the reader's data.
_WORKINGS = ("bootstrap", "regularization", "validation", "cv_scores", "learning", "cluster_validation")
_LABEL_ROLES = ("category", "label", "row", "group")      # chart roles that take a line of text per value


@dataclass
class Evidence:
    """A picture of a section and what it says. Ids are those of the merged report."""

    section: str
    figure_id: str
    slide_id: str                           # the slide it has in the deck of its section
    order: int                              # place in the whole report
    table: str                              # the data the section reads
    measure: str                            # "" for a count of rows
    aggregation: str | None                 # None: an estimate of a method, not a plain summary of rows
    dims: frozenset[str]                    # columns the data is broken down by
    view: tuple[str, ...]                   # method and analysis table: two with one view differ in the data only
    basis: str = ""                         # "" for the split itself, else what it is held against (its fact type)
    result: float | None = None             # the number of its title, unless it is a whole one, which can agree by chance
    facts: frozenset[str] = frozenset()     # facts whose number a reader finds in the picture or on its slide
    questions: frozenset[str] = frozenset()
    cited: int = 0                          # how many of its facts the author refers to
    answers_section: bool = False           # does it show the answer of its section?
    grain: int = 0                          # rows of the drawn table
    compares: bool = True                   # does it show the groups against each other, or one of them alone?
    priority: float = 0.0
    appendix: bool = False
    requested: bool = False                 # asked for by name
    asked: bool = False                     # its measure was named by the author (pairs, outcomes)
    flow: bool = False                      # moves between two states: the totals of both states can be read from it
    paths: bool = False                     # of the moves: does it show which state led to which, not only how many moved?
    restates: bool = False                  # its groups were made from its measure, so that they differ in it is no result
    aside: bool = False                     # found beside the question, and nothing in it goes against the answer
    cites: frozenset[str] = frozenset()     # the facts of its own numbers that the author refers to
    owed: frozenset[str] = frozenset()      # cited facts of pictures it stands for that it does not show itself
    fits_half: bool = True
    whole: bool = False                     # one value over all rows, where its section asks how groups differ
    workings: bool = False                  # it shows how the method got there, not the data the question is about

    def same_numbers(self, other: "Evidence") -> bool:
        """Would a second slide repeat the first?"""
        return self.same_split(other) or self.same_result(other) or self.same_estimate(other) or self.same_series(other)

    def same_series(self, other: "Evidence") -> bool:
        """Is one of them the trend of a series and the other one its change from the first period to the last? Two points
        of a series say less than all of them, and can say the opposite."""
        return (self.dims == other.dims == {"@time"} and (self.section, self.table, self.measure) == (
            other.section, other.table, other.measure) and {self.basis, other.basis} == {"", _TREND})

    def same_estimate(self, other: "Evidence") -> bool:
        """Did two sections estimate one thing, the effect in subgroups or the trend of a measure? The subgroups of the
        larger picture then hold those of the smaller one."""
        small, large = sorted((self.dims, other.dims), key=len)
        return (self.section != other.section and self.basis == other.basis and self.basis in _ESTIMATES
                and self.aggregation is None and other.aggregation is None and bool(small)
                and (self.table, self.measure) == (other.table, other.measure)
                and (small <= large if self.basis == _SUBGROUPS else small == large))

    def same_split(self, other: "Evidence") -> bool:
        """Can the numbers of one be worked out from the other?"""
        if self.aggregation is None or (self.table, self.measure, self.aggregation, self.basis) != (
                other.table, other.measure, other.aggregation, other.basis):
            return False
        if self.dims == other.dims:
            return bool(self.dims) or self.view == other.view
        small, large = sorted((self, other), key=lambda e: len(e.dims))
        return large.flow and bool(small.dims) and small.dims < large.dims

    def same_result(self, other: "Evidence") -> bool:
        """Do both lead with one number of one table, found in two ways (a column of differences, two paired columns)?"""
        return (self.result is not None and other.result is not None and self.table == other.table
                and math.isclose(self.result, other.result, rel_tol=1e-12))

    def related(self, other: "Evidence") -> bool:
        """Do the two belong side by side, because a reader compares them?"""
        if self.table == other.table and self.dims and self.dims == other.dims:
            return True
        if self.view != other.view or self.dims != other.dims:
            return False
        return (self.measure == other.measure) != (self.table == other.table)     # one of them differs, not both

    def asked_with(self, other: "Evidence") -> bool:
        """Did the author ask how the same groups differ in both of these measures?"""
        return (self.asked and other.asked and self.section == other.section and self.table == other.table
                and bool(self.dims) and self.dims == other.dims and self.view == other.view and self.measure != other.measure)

    def strength(self) -> tuple:
        """Of two pictures of the same numbers, the stronger one stays."""
        return (self.requested, not self.workings, len(self.dims), self.grain, self.answers_section, len(self.facts), -self.order)


@dataclass
class Panel:
    """A slide of one picture, or of two that are read together, with the results stated beside them."""

    pictures: list[Evidence]
    stated: list[Evidence] = field(default_factory=list)     # no picture here: their result is told in words
    appendix: bool = False


@dataclass
class Left:
    """A picture without a slide."""

    evidence: Evidence
    reason: str
    shown_by: str | None = None             # the picture that carries its message


@dataclass
class ReportPlan:
    panels: list[Panel]
    left: list[Left]
    needed: int = 0                         # slides of the whole report under this plan
    over: int = 0                           # how many of them exceed the limit the author set

    def as_record(self) -> dict[str, Any]:
        """The plan as plain data, for the record folder."""
        return {
            "slides": [{"pictures": [e.figure_id for e in panel.pictures], "stated": [e.figure_id for e in panel.stated],
                        "appendix": panel.appendix} for panel in self.panels],
            "without_a_slide": [{"picture": item.evidence.figure_id, "reason": item.reason, "shown_by": item.shown_by}
                                for item in self.left],
            "slides_needed": self.needed, "slides_over_the_limit": self.over}


# ---------------------------------------------------------------- reading what a section drew

def _states(shown: str, texts: Iterable[str]) -> bool:
    return any(re.search(rf"(?<![\d.,]){re.escape(shown)}(?!\d|[.,]\d)", text) for text in texts)


def _fits_half(spec, table) -> bool:
    """Is there room for the labels of this picture in half a slide? Every label may take two lines."""
    column = next((spec.fields[role] for role in _LABEL_ROLES if spec.fields.get(role) in table), None)
    if column is None:
        return True
    room = config.slot(PAIR_LAYOUT, "figure_left").height
    return 2 * table[column].nunique() * line_height_px(config.font_size("chart_text"), "default") <= room


def _shows_paths(spec, table) -> bool:
    """Does the picture have a place for both states of a move, and not one label per kind of move?"""
    texts = {c for c in spec.fields.values() if c in table and not pd.api.types.is_numeric_dtype(table[c])}
    return len(texts) > 1


def _is_aside(fact, figure, question, wanted: bool) -> bool:
    """Was this found beside the question? A scan of the data does that, and so does a split into subgroups that the question
    does not name, unless one of them certainly goes against the whole."""
    if wanted:
        return False
    if fact.params.get("detector") and not figure.sub_question_ids:
        return True
    against = set(fact.params.get("exceptions") or ()) - set(fact.params.get("uncertain") or ())
    asked = {b.field for b in question.breakdowns}
    return fact.type == _SUBGROUPS and not against and not {
        name.strip() for name in (fact.breakdown or "").split(",") if name.strip()} <= asked


def restated_measures(frame: pd.DataFrame, groups: Iterable[str], measures: Iterable[str]) -> frozenset[str]:
    """The measures these groups were made from: one group lies wholly above zero and another one wholly below. A few
    cases can fall like that by chance, so the chance must be under the significance level the engine uses everywhere."""
    alpha = read_registry_yaml("insight", "detectors.yaml")["significance_level"]["value"]
    found = set()
    for column in groups:
        for measure in measures:
            if column not in frame or measure not in frame or not pd.api.types.is_numeric_dtype(frame[measure]):
                continue
            sides = frame.dropna(subset=[column, measure]).groupby(column, observed=True)[measure].agg(["min", "max", "size"])
            above, below = sides.loc[sides["min"] > 0, "size"], sides.loc[sides["max"] < 0, "size"]
            if any(2 / math.comb(int(a + b), int(a)) < alpha for a in above for b in below):
                found.add(measure)
    return frozenset(found)


def _dimensions(fact, figure) -> frozenset[str]:
    names = {name.strip() for name in (fact.breakdown or "").split(",") if name.strip()}
    if names:                               # a count for two columns names the second one in its focus only
        names |= {part.field for part in fact.focus}
    names |= {f"{part.field}={part.value}" for part in fact.subspace}        # another part of the data
    if _has_time_axis(figure.table):
        names.add("@time")
    return frozenset(names)


def read_evidence(part, cited: set[str], start: int = 0) -> list[Evidence]:
    """The pictures of one analysed section, in the order it shows them. `cited` are the facts the author refers to."""
    run, found = part.run, []
    slide_of = {e.figure_id: slide for slide in run.deck.slides for e in slide.elements if e.kind == "figure"}
    plain = {f.spec.id for f in run.plan.figures}
    roles = {role: column for column, role in run.inputs.column_roles.items()}
    states = [roles[name] for name in ("state_from", "state_to") if name in roles]
    named = {column for pair in run.inputs.pairs for column in (pair.before, pair.after)}
    named |= {column for column, role in run.inputs.column_roles.items() if role == "outcome"}
    chosen = run.plan.answer                # without a fact in it, the first slide tells what else the data say, and no answer
    answer = set(run.answer_slide().fact_ids) if chosen is None or chosen.main.fact_ids else set()
    grouped = bool(run.question.breakdowns)
    posed = {sq.id for sq in run.question.sub_questions if sq.source == "user"}
    for figure in run.plan.figures:
        slide = slide_of.get(figure.spec.id)
        if slide is None:                   # it could not be drawn; the section says so
            continue
        fact = run.ledger.get(figure.title_fact_id)
        texts = [*run.story.audit.figures.get(figure.spec.id, ()), *(e.text for e in slide.elements if e.kind == "text")]
        near = [f for f in run.ledger.facts if f.id in figure.fact_ids or f.method_id == fact.method_id]
        shown = {fact.id, *slide.fact_ids}
        shown |= {f.id for f in near if not f.id.startswith("FIG.") and _states(number(f, run.inputs.language), texts)}
        dims = _dimensions(fact, figure)
        if fact.measure in states and fact.aggregation is None:      # a result about the moves from one state to the other
            dims = frozenset(states)
        moves = bool(states) and dims == frozenset(states)
        counts = moves or fact.aggregation in ("count", "count_distinct")
        value = fact.value.number
        facts = frozenset(scoped_id(fid, run.id) for fid in shown)
        found.append(Evidence(
            section=run.id, figure_id=f"{run.id}_{figure.spec.id}", slide_id=slide.id, order=start + len(found),
            table=f"{run.spec.table}", measure="" if counts else fact.measure or "",
            aggregation="count" if counts else fact.aggregation,
            dims=dims, view=(fact.method_id or "", str(figure.record.profile_snapshot.get("table"))),
            basis="" if moves or fact.type in _OF_THE_SPLIT else fact.type,
            result=None if value is None or float(value).is_integer() else float(value),
            facts=facts, questions=frozenset(f"{run.id}:{sq}" for sq in figure.sub_question_ids), cited=len(facts & cited),
            answers_section=bool(shown & answer), grain=len(figure.table), priority=fact.scores.get("priority", 0.0),
            appendix=figure.placement == "appendix", requested=figure.record.path == "requested",
            compares=not dims or len(figure.table) > 1 or bool(fact.params.get("baseline")), asked=fact.measure in named,
            flow=moves, paths=moves and _shows_paths(figure.spec, figure.table),
            restates=bool(dims) and fact.measure in getattr(run, "restated", ()),
            aside=_is_aside(fact, figure, run.question, figure.record.path == "requested" or bool(facts & cited)),
            cites=facts & cited, fits_half=_fits_half(figure.spec, figure.table),
            workings=figure.record.profile_snapshot.get("table") in _WORKINGS,
            whole=(grouped and not dims and fact.aggregation is not None and fact.aggregation not in _ADDS_UP
                   and not posed & set(figure.sub_question_ids))))
    for name, slide in slide_of.items():    # a diagram states relations, not results, so no chart can stand for it
        if name not in plain and slide.kind == "evidence":
            found.append(Evidence(
                section=run.id, figure_id=f"{run.id}_{name}", slide_id=slide.id, order=start + len(found), requested=True,
                table=f"{run.spec.table}", measure=name, aggregation=None, dims=frozenset(), view=("diagram", name)))
    return found


# ---------------------------------------------------------------- the plan

def _without_repeats(evidence: list[Evidence], left: list[Left]) -> list[Evidence]:
    """One picture per message. It takes over the sub-questions of the ones it stands for."""
    kept: list[Evidence] = []
    for item in evidence:
        rivals = [k for k in kept if k.same_numbers(item) and not (k.requested and item.requested)]
        if not rivals:
            kept.append(item)
            continue
        # The author refers to a result, however it was found. Two views of one split differ in how much of it they show,
        # and one group alone answers no question about the split.
        group = [*rivals, item]
        split = any(item.same_split(k) for k in rivals)
        estimate, series = (any(getattr(item, same)(k) for k in rivals) for same in ("same_estimate", "same_series"))
        if split:
            winner = max(group, key=lambda e: (e.requested, e.paths, e.compares, e.cited, *e.strength()))
        elif estimate:                      # the one that its own section answers with, in the parts that were asked for
            winner = max(group, key=lambda e: (e.requested, e.answers_section, e.cited, not e.appendix, -len(e.dims), -e.order))
        elif series:
            winner = max(group, key=lambda e: (e.requested, e.basis == _TREND, *e.strength()))
        else:
            winner = max(group, key=Evidence.strength)
        place = kept.index(rivals[0])
        kept = [k for k in kept if k not in rivals]
        kept.insert(place, winner)
        winner.order = min(e.order for e in group)
        winner.appendix = all(e.appendix for e in group)
        for loser in group:
            if loser is winner:
                continue
            winner.questions |= loser.questions
            if split:
                winner.owed = (winner.owed | loser.owed | loser.cites) - winner.facts
            winner.cited = max(winner.cited, loser.cited)
            for other in left:
                if other.shown_by == loser.figure_id:
                    other.shown_by = winner.figure_id
            left.append(Left(loser, "the same numbers in another form", winner.figure_id))
    return kept


def _without_wholes(evidence: list[Evidence], left: list[Left]) -> list[Evidence]:
    """Leave out a value over all rows whose measure another picture of the section shows group by group."""
    kept = []
    for item in evidence:
        groups = item.whole and not item.requested and not item.cited and any(
            e.dims and e.compares and not e.appendix and (e.section, e.table, e.measure) == (item.section, item.table, item.measure)
            for e in evidence)
        if groups:
            left.append(Left(item, "one value over all groups, where the question asks how the groups differ"))
        else:
            kept.append(item)
    return kept


def _without_asides(evidence: list[Evidence], left: list[Left]) -> list[Evidence]:
    """Leave out what was found beside the question, and the workings of a method, where the other pictures answer every
    question it answers."""
    main = [e for e in evidence if not e.aside and not e.workings]
    answered, sections = {sq for e in main for sq in e.questions}, {e.section for e in main}
    kept = []
    for item in evidence:
        minor = item.aside or item.workings and not item.requested and not item.cited
        if minor and item.questions <= answered and item.section in sections:
            left.append(Left(item, "a step of the method, where other pictures show the data" if item.workings else
                             "found beside the question, which other pictures answer"))
        else:
            kept.append(item)
    return kept


def _news_first(evidence: list[Evidence]) -> None:
    """Of measures asked for by the same groups, those the groups were made from come after the others."""
    for item in evidence:
        partners = [e for e in evidence if item.asked_with(e) and e.appendix == item.appendix]
        if partners and item.restates:
            places = sorted(e.order for e in (item, *partners))
            for place, e in zip(places, sorted((item, *partners), key=lambda e: (e.restates, e.order))):
                e.order = place


def _fit_together(panel: Panel, item: Evidence) -> bool:
    return (len(panel.pictures) < PANELS and not panel.appendix
            and all(e.fits_half and not e.requested for e in (*panel.pictures, item)))


def _place(evidence: list[Evidence], left: list[Left]) -> list[Panel]:
    """The pictures that answer something new, related neighbours together, then their companions."""
    answered: set[str] = set()
    leads: list[Evidence] = []
    companions: list[Evidence] = []
    for item in sorted(evidence, key=lambda e: (e.appendix, e.order)):
        fresh = item.questions - answered or not any(lead.section == item.section for lead in leads)
        (leads if fresh or item.requested else companions).append(item)
        answered |= item.questions
    panels: list[Panel] = []
    for item in leads:                      # body first, then the appendix
        before = panels[-1] if panels else None
        partners = [e for e in evidence if item.asked_with(e) and not e.appendix]
        if (before and not item.appendix and _fit_together(before, item) and all(item.related(e) for e in before.pictures)
                and (not partners or before.pictures[0] in partners)):
            before.pictures.append(item)
        else:
            panels.append(Panel([item], appendix=item.appendix))
    for item in companions:
        homes = [p for p in panels if not p.appendix and any(item.related(e) for e in p.pictures)]
        homes.sort(key=lambda p: not any(item.asked_with(e) for e in p.pictures))
        home = next((p for p in homes if _fit_together(p, item)), None)
        full = next((p for p in homes if len(p.pictures) == PANELS), None)
        # From the appendix comes only another measure the author named, not one more view of a measure that is shown.
        if item.appendix and not (home and item.asked and all(item.measure != e.measure for e in home.pictures)):
            left.append(Left(item, "a further detail of a question that is answered already"))
        elif home:
            home.pictures.append(item)
        elif full:
            full.stated.append(item)
            left.append(Left(item, "its result is told in words on the slide of the related pictures, or in its notes",
                             full.pictures[0].figure_id))
        else:
            place = [i for i, p in enumerate(panels) if not p.appendix and p.pictures[0].order < item.order]
            panels.insert(max(place, default=-1) + 1, Panel([item]))
    for panel in list(panels):
        host = next((p for p in panels if _states_the_sizes(p, panel)), None)
        if host:
            host.stated += panel.pictures
            panels.remove(panel)
            # How many of the groups the words name is known only when the slide is laid out (compose.py adds it).
            left.append(Left(panel.pictures[0], "its result is told in words beside the pictures that compare the same groups",
                             host.pictures[0].figure_id))
    return panels


def _states_the_sizes(host: Panel, panel: Panel) -> bool:
    """Is `panel` a mere count of the groups that the two pictures of `host` compare?"""
    first, item = host.pictures[0], panel.pictures[0]
    return (len(host.pictures) == PANELS and first.asked_with(host.pictures[1]) and not host.stated and not host.appendix
            and len(panel.pictures) == 1 and not panel.stated and not panel.appendix and not item.requested
            and item.aggregation == "count" and not item.basis and not item.flow
            and (item.table, item.dims) == (first.table, first.dims))


def _irreplaceable(panel: Panel, panels: list[Panel]) -> bool:
    """Would leaving this slide out lose an answer, a picture asked for by name or a number the author refers to?"""
    others = [e for p in panels if p is not panel for e in p.pictures]
    answered = {sq for e in others for sq in e.questions}
    return any(e.requested or e.cited or e.questions - answered or e.section not in {o.section for o in others}
               for e in panel.pictures)


def _join(panels: list[Panel], alike) -> bool:
    """Put the first two neighbours that are alike on one slide."""
    for before, after in zip(panels, panels[1:]):
        if (not after.appendix and len(after.pictures) == 1 and not after.stated
                and _fit_together(before, after.pictures[0]) and alike(before.pictures[0], after.pictures[0])):
            before.pictures += after.pictures
            panels.remove(after)
            return True
    return False


def plan_report(evidence: list[Evidence], *, max_slides: int | None = None, other_slides: int = 0) -> ReportPlan:
    """The slides of the results. `other_slides` are the ones a report has besides them: cover, summary, checks, the
    author's own slides, the closing."""
    left: list[Left] = []
    kept = _without_asides(_without_repeats(_without_wholes(evidence, left), left), left)
    _news_first(kept)
    panels = _place(kept, left)

    def excess() -> int:
        return max(0, other_slides + len(panels) - max_slides) if max_slides is not None else 0

    # Joining the pictures of one section loses nothing, so it comes first. Then the least important slides go, appendix
    # before body. Pictures of different sections share a slide only when that was not enough.
    while excess() and _join(panels, lambda a, b: a.section == b.section):
        pass
    for panel in sorted(panels, key=lambda p: (not p.appendix, max(e.priority for e in p.pictures), -p.pictures[0].order)):
        if excess() and not _irreplaceable(panel, panels):
            panels.remove(panel)
            left += [Left(e, "left out to keep the report within max_slides") for e in panel.pictures]
    while excess() and _join(panels, lambda a, b: True):
        pass
    return ReportPlan(panels, left, needed=other_slides + len(panels), over=excess())


# ---------------------------------------------------------------- drawings that explain

@dataclass(frozen=True)
class Spot:
    """Where a drawing can stand: in the author's text of a section, beside the one picture of a panel, or on its own page."""

    section: str
    how: str                                # "text", "beside" or "page"
    panel: Panel | None = None
    pages: int = 0                          # how many slides the report grows by


def ways_apart(item) -> list[tuple[str, list[str], list[str]]]:
    """[(name of a way, what only this way does, the words of the report behind it)] of a drawing that compares ways of
    working, or [] for any other drawing. What no way did or measured tells them apart in nothing."""
    lanes = [lane for lane in item.options.get("lanes") or [] if isinstance(lane, dict)]
    missing = set(item.options.get("missing") or [])
    steps = [[node for node in item.nodes if node.group == lane.get("id") and node.id not in missing] for lane in lanes]
    everywhere = set.intersection(*({node.label for node in lane} for lane in steps)) if len(steps) > 1 else set()
    found = [(str(lane.get("label")), [node for node in own if node.label not in everywhere]) for lane, own in zip(lanes, steps)]
    return [(name, [node.label for node in own], [node.evidence.quote for node in own if node.evidence.quote])
            for name, own in found] if len(found) > 1 and any(own for _, own in found) else []


def explanation_places(wanted: Iterable[str], panels: list[Panel], written: Iterable[str], folded: str | None = None, *,
                       home: str | None = None, room: int | None = None) -> list[Spot]:
    """The spots for a drawing that helps in the sections `wanted` (best first), in the order to try them. `written` are the
    sections of the author's text whose slide has no picture yet. `folded` is the one whose text stands on the closing slide:
    with a drawing it needs a slide of its own. `home`: the section of the author's text whose words the drawing shows; it
    comes first, whatever it costs, for a drawing away from its words explains nothing. `room`: slides that can still be
    added, None without a limit; a spot that costs none is there in a report that is full or too long as well."""
    wanted, written = list(dict.fromkeys([*filter(None, [home]), *wanted])), set(written)
    free, paid = [], []
    for section in wanted:
        body = [p for p in panels if not p.appendix and any(e.section == section for e in p.pictures)]
        if section in written:
            free.append(Spot(section, "text"))
        elif section == folded:
            (free if section == home else paid).append(Spot(section, "text", pages=1))
        elif body:
            free += [Spot(section, "beside", p) for p in body
                     if len(p.pictures) == 1 and not p.stated and p.pictures[0].fits_half and not p.pictures[0].requested]
            paid.append(Spot(section, "page", body[0], 1))
    return [spot for spot in (*free, *paid) if not spot.pages or room is None or room >= spot.pages]
