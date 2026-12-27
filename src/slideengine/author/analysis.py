"""Has the data computed on until the question is answered.

The model decides what has to be found out and writes the code; the engine runs it, checks what comes back and shows it to
the model, which corrects itself or says that it is enough. Then an expert who did not do the work tests the answer with code of
their own on the raw data and objects to what does not hold. The model answers to that with better code or a more careful finding,
and the expert looks once more at what became of it.

What the pages turn out to need later is worked out in the same way and added (`extended`): every number of a report comes from its code.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd

from . import sandbox
from .ask import GaveUp, Model, Unusable, lines, need, prompt, settings
from .brief import Brief, describe
from .evidence import BASES, FACTS_MAX, ROWS_MAX, TABLES_MAX, Evidence, Known, crowded, describe_facts, describe_tables, differences, fill, known_numbers, read_evidence

UNDERSTANDING = ("wants", "ideas", "whiteboard", "tests", "doubts", "turning_points", "lacks")
NO_TESTS = "(none of the tests ran)"
LACKS = "records that are not in the data and would settle or show more:"
PRINTED = "\n\nPRINTED\n"               # stands between a code and what it printed
SHIFT = 1e-9                            # share of a value: far more than a calculation with decimals loses, far less than anybody measures


@dataclass
class Findings:
    understanding: dict[str, Any]
    steps: list[str]                # what was found, in the order that explains it
    answer: str
    evidence: Evidence
    code: str
    runs: int = 0
    conditions: list[str] = field(default_factory=list)     # what the answer hangs on: kept apart, so that it can be one plain sentence
    tested: str = NO_TESTS                                  # what an expert's tests of the answer on the raw data gave

    def thought(self, about: str) -> list[str]:
        """One part of the understanding, line by line."""
        return lines(self.understanding, about)

    def in_words(self) -> str:
        parts = [("What the person wants", self.thought("wants")), ("What a newcomer must grasp", self.thought("ideas")),
                 ("How an expert would explain it", self.thought("whiteboard")), ("Which result shows what", self.thought("tests")),
                 ("What could be wrong", self.thought("doubts")), ("What would change the answer", self.thought("turning_points")),
                 ("Records that are not in this data and would settle or show more", self.thought("lacks")),
                 ("Found, step by step", self.steps), ("Answer", [self.answer]), ("What the answer hangs on", self.conditions),
                 ("Notes of the analysis", self.evidence.notes)]
        return "\n".join(f"{name}:\n" + "\n".join(f"- {line}" for line in said) for name, said in parts if said)


@dataclass
class _Run:
    faults: str                     # why it cannot be used; empty when it ran and everything it returned can
    outcome: str
    evidence: Evidence = field(default_factory=Evidence)
    chance: dict[str, str] = field(default_factory=dict)        # facts that the last digit of the computer decides, and how

    @property
    def sound(self) -> bool:
        return not self.faults


def analyse(model: Model, brief: Brief, record: Path, told: tuple[Findings, str] | None = None) -> Findings:
    """Findings that the model itself judged right and sufficient after seeing them. `told`: those of a plan, and what the person who read it says of it. They are
    answered like an objection: with better code, or as they are."""
    with model.step():
        return _analysed(model, brief, record, told)


def _analysed(model: Model, brief: Brief, record: Path, told: tuple[Findings, str] | None) -> Findings:
    rounds = settings()["rounds"]
    words, data = brief.words(), describe(brief.sources)
    size = {"facts_most": FACTS_MAX, "tables_most": TABLES_MAX, "rows_most": f"{ROWS_MAX:,}"}
    number, runs, held, objected, expert = 0, rounds["analysis"], None, "", _Expert(model, brief, data, record)
    if told:
        held, said = told
        understanding, code, number, runs = held.understanding, held.code, held.runs, held.runs + 1 + rounds["objections"]
        size["facts_most"] = max(FACTS_MAX, len(held.evidence.facts))       # the pages use what was added for them too
        objected, expert.looks, expert.open, expert.tested = prompt("corrected", said=said), 1, [f"- The person who asked, after reading the plan: {said}"], held.tested
    else:
        understanding, code = model.ask("analysis", prompt("analysis", data=data, **size, **words), _read_code)
        if lacks := lines(understanding, "lacks"):          # said now, and not after hours: whoever has these records can begin again with them
            model.say("\n    - ".join([f"  {LACKS}", *lacks]))
    del words["audience"]

    def judged(run: _Run, last: bool) -> dict[str, Any] | tuple[dict[str, Any], str]:
        end = "This was the last run. Answer with done: true and name what stays open among the conditions." if last else ""
        known = known_numbers(brief.question, brief.context, brief.sources, run.evidence)
        return model.ask("analysis", prompt("analysis_again", data=data, understanding=json.dumps(understanding, ensure_ascii=False, indent=1), code=code,
                                            outcome="\n\n".join(filter(None, [run.outcome, objected, end])), **size, **words),
                         lambda answer: _read_verdict(answer, run, last, known, held.conditions if held else ()))

    while number < runs + rounds["repair"]:
        number += 1
        run = _run(code, brief, record / f"analysis_{number}", adds=bool(told))
        model.say(f"  run {number} of the analysis: " + (f"{len(run.evidence.facts)} facts, {len(run.evidence.tables)} tables" if run.sound else "has errors"))
        if not run.sound and number >= runs + rounds["repair"]:
            break                                           # another correction would not run any more
        try:
            said = judged(run, number >= runs and run.sound)
            while isinstance(said, dict):                   # to its author it is right and sufficient
                understanding = {**understanding, **said["lacks"]}
                held = Findings(understanding, said["findings"], said["answer"], run.evidence, code, number, said["conditions"])
                if told and (held.code, held.answer, held.conditions) == (told[0].code, told[0].answer, told[0].conditions):
                    return _doubted(held, expert)           # what was said is about the pages, and there is nothing here for the expert to look at
                if not expert.objects(run, held):
                    return _doubted(held, expert)
                objected, runs = prompt("objected", objections="\n".join(expert.open), tested=expert.tested), max(runs, number + rounds["objections"])
                said = judged(run, False)
        except GaveUp:
            if held is None or told and held is told[0]:    # nothing answers what the person said, and numbers of before would pass for the answer
                raise
            break
        understanding, code = {**understanding, **said[0]}, said[1]          # what is not said again still holds
    if held is None or told and held is told[0]:
        raise GaveUp(f"the analysis code still fails after {number} runs:\n{run.outcome}")
    model.say("  no sound results after the objections; the ones before them stay")
    expert.left += [f"An expert objected, and it was not settled: {point.removeprefix('- ')}" for point in expert.open]
    return _doubted(held, expert)


def _doubted(findings: Findings, expert: _Expert) -> Findings:
    """The findings with what the expert's tests gave, and with what is left to doubt after them: the writer of the pages and the summary for the
    person get to know it."""
    doubts = [*findings.thought("doubts"), *expert.left]
    return replace(findings, tested=expert.tested.rpartition(PRINTED)[2], understanding={**findings.understanding, "doubts": doubts} if doubts else findings.understanding)


class _Expert:
    """Somebody who did not do the work and looks for what is wrong with it while it can still be computed anew: an editor of the
    finished pages could only reword it. The first time they test the answer with code of their own, for by reading alone one finds
    only what contradicts itself; the next time they look what became of their objections."""

    def __init__(self, model: Model, brief: Brief, data: str, record: Path) -> None:
        self.model, self.brief, self.record, self.looks = model, brief, record, 0
        self.asked = {"question": brief.question, "context": brief.words()["context"], "data": data}
        self.tested = NO_TESTS                              # the code of the tests and what it printed
        self.open: list[str] = []                           # the objections of the last look
        self.left: list[str] = []                           # what somebody who relies on the answer has to know about its checking

    def objects(self, run: _Run, findings: Findings) -> bool:
        """Whether something has to be answered before the findings can stand; it is in `open`."""
        self.looks += 1
        if self.looks > settings()["rounds"]["expert"]:
            return self._unchecked()
        try:
            self._object(run, findings) if self.looks == 1 else self._look_again(run, findings)
        except GaveUp:                                      # no usable answer is not the same as no objections
            self.model.say("  the expert who was to check the analysis gave no usable answer")
            if self.looks > 1:
                return self._unchecked()
            self.left = ["Nobody but its author checked the analysis: the expert who was asked gave no usable answer"
                         + ("" if self.tested == NO_TESTS else ". Tests of the expert ran on the raw data; what they printed is in record/author/tests.txt, and nobody judged it")]
            return False
        return bool(self.open)

    def _unchecked(self) -> bool:
        """The author has answered, and nobody looks at the answer any more: every objection goes with the findings as it was made."""
        self.left += [f"The expert's last objection; its author answered it, and nobody checked that: {point.removeprefix('- ')}" for point in self.open]
        return False

    def _object(self, run: _Run, findings: Findings) -> None:
        work = {"code": findings.code, "outcome": run.outcome, "findings": findings.in_words()}
        try:
            self.tested = tested(self.model, "tests", prompt("tests", **work, **self.asked), self.brief, self.record / "tests")
        except GaveUp:
            self.model.say("  the expert's tests do not run; they object to what they read")
            self.left = ["The expert only read the analysis: their own tests on the raw data did not run"]
        self._ask("objections", "objections", prompt("objections", tested=self.tested, **work, **self.asked))
        self.model.say(f"  an expert objects to {len(self.open)} points of the analysis")

    def _look_again(self, run: _Run, findings: Findings) -> None:
        self._ask("settled", "open", prompt("settled", tested=self.tested, objections="\n".join(self.open), outcome=run.outcome, findings=findings.in_words(), **self.asked))
        self.model.say(f"  the expert looks again: {len(self.open)} points are still open")

    def _ask(self, task: str, key: str, words: str) -> None:
        def read(answer: dict[str, Any]) -> dict[str, Any]:
            for item in need(answer, key, list):
                if not isinstance(item, dict) or not all(isinstance(item.get(part), str) for part in ("about", "what", "instead")):
                    raise Unusable("every objection needs 'about', 'what' and 'instead'")
            return answer

        said = self.model.ask(task, words, read)
        (self.record / f"{task}.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        self.open = [f"- {item['about']}: {item['what']} Instead: {item['instead']}" for item in said[key]]


def tested(model: Model, task: str, words: str, brief: Brief, path: Path) -> str:
    """The code of the tests an expert wrote on the raw data, and what it printed. Both stay in the record."""
    code, printed = model.ask(task, words, lambda answer: run_tests(answer, brief))
    keep_tests(path, code, printed)
    return f"{code}{PRINTED}{printed}"


def run_tests(answer: dict[str, Any], brief: Brief) -> tuple[str, str]:
    """The code of an answer that tests something on the raw data, and what it printed."""
    code = _allowed(need(answer, "code", str), "test")
    done = sandbox.run("tests", code, {"tables": brief.tables()}, settings()["sandbox"], entry="test")
    if not done["ok"] or not done["printed"].strip():
        raise Unusable(f"Your tests did not run to their end. {done.get('error') or 'They printed nothing.'}\nPrinted before that:\n{done['printed'] or '(nothing)'}")
    if done["cut"]:                                         # the test that decides may be among what nobody would see
        raise Unusable(f"Your tests ran, but print too much: the last {done['cut']:,} characters are cut off and reach nobody. Print for every test one line "
                       "with the numbers that decide, and no rows of the data.")
    return code, done["printed"]


def keep_tests(path: Path, code: str, printed: str) -> None:
    path.with_suffix(".py").write_text(code, encoding="utf-8")
    path.with_suffix(".txt").write_text(printed, encoding="utf-8")


def _allowed(code: str, entry: str) -> str:
    if problems := sandbox.problems_in(code, entry):
        raise Unusable("The code may not run:\n" + "\n".join(f"- {problem}" for problem in problems))
    return code


def _read_code(answer: dict[str, Any]) -> tuple[dict[str, Any], str]:
    understanding, code = need(answer, "understanding", dict, optional=True) or {}, _allowed(need(answer, "code", str), "analyse")
    return {key: understanding[key] for key in UNDERSTANDING if lines(understanding, key) or key == "lacks" and key in understanding}, code       # what was missed at first may have been found


def _read_verdict(answer: dict[str, Any], run: _Run, last: bool, known: Known | None = None, before: Sequence[str] = ()) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """The findings, or better code. `before` are the conditions of the findings that an objection was made to."""
    if not need(answer, "done", bool):
        if last:
            raise Unusable("There are no more runs. Answer with done: true, findings and answer, on the results you have.")
        return _read_code(answer)
    if not run.sound:
        raise Unusable("These results cannot be used yet: correct what is listed under WHAT IT GAVE and answer with done: false and the code.")
    findings, conditions, said = need(answer, "findings", list), lines(answer, "conditions"), need(answer, "answer", str)
    if before and answer.get("conditions") is None:         # silence does not say that they no longer hold
        raise Unusable("'conditions' is missing. So far the answer hung on this:\n" + "\n".join(f"- {line}" for line in before)
                       + "\nGive the list as it is now, or [] when the answer hangs on nothing any more.")
    unknown = [problem for text in [*map(str, findings), said] for problem in fill(text, run.evidence).wrong]
    unknown += [problem for text in conditions for problem in fill(text, run.evidence, known).wrong]        # they reach the person as they are, the others only the writer
    if unknown:
        raise Unusable("\n".join(dict.fromkeys(unknown)))
    return {"findings": [str(line) for line in findings], "answer": said, "conditions": conditions, "lacks": {"lacks": lines(answer, "lacks")} if "lacks" in answer else {}}


def _run(code: str, brief: Brief, path: Path, *, adds: bool = False) -> _Run:
    """One run of the code, with its outcome in words. Code and outcome stay in the record. `adds`: it adds to an analysis that is finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".py").write_text(code, encoding="utf-8")
    tables = brief.tables()
    with ThreadPoolExecutor(3) as pool:
        done, *moved = pool.map(lambda by: run_code(code, _moved(tables, by) if by else tables), (0, SHIFT, -SHIFT))
    printed = f"{PRINTED}{done['printed']}" if done["printed"].strip() else ""
    if not done["ok"]:
        run = _Run(done["error"], f"The code failed.\n{done['error']}{printed}")
    else:
        evidence, wrong = read_evidence(done["result"])
        notes = "\n".join(f"- {note}" for note in evidence.notes) or "(none)"
        unsaid = [f"fact {name}: say in 'basis' where it comes from: {', '.join(BASES)}" for name, fact in evidence.facts.items() if not fact.basis]
        faults = "\n".join(f"- {line}" for line in [*wrong, *unsaid, *([] if adds else crowded(evidence))])
        told = "\n\n".join([f"FACTS\n{describe_facts(evidence)}", f"TABLES\n{describe_tables(evidence, rows=5)}", f"NOTES\n{notes}"])
        chance = _by_chance(evidence, [read_evidence(other["result"])[0] for other in moved if other["ok"]])
        run = _Run(faults, told + printed + _warned(chance) + (f"\n\nMUST BE CORRECTED\n{faults}" if faults else ""), evidence, chance)
    path.with_suffix(".txt").write_text(run.outcome, encoding="utf-8")
    return run


def _moved(tables: dict[str, pd.DataFrame], by: float) -> dict[str, pd.DataFrame]:
    """The data with every decimal larger by this share of itself. Whole numbers stay: they are counted, or they are names."""
    def decimals(column: pd.Series) -> bool:
        return pd.api.types.is_float_dtype(column) and bool((column.dropna() % 1 != 0).any())
    return {name: table.assign(**{column: table[column] * (1 + by) for column in table.columns if decimals(table[column])}) for name, table in tables.items()}


def _by_chance(evidence: Evidence, moved: list[Evidence]) -> dict[str, str]:
    """Facts that the last digit of the computer decides. Where many cases lie exactly at a limit, a calculated decimal such as 308.6 − 300.0
    comes out a hair above it for some and a hair below it for others. With all data a hair larger, and then a hair smaller, all of them
    lie on one side and then on the other, so a number that reads otherwise both times counts some of them by chance. (Milling: 43 jobs
    at exactly 8.6 K, 7.2% where the data say 6.8% or 8.1%.)"""
    found = {}
    for name, fact in evidence.facts.items() if len(moved) == 2 else ():
        larger, smaller = (run.facts.get(name) for run in moved)
        if larger and smaller and fact.text not in (larger.text, smaller.text):
            found[name] = f"{{{name}}} is {fact.text}, but {larger.text} with every decimal of the data a billionth larger and {smaller.text} with it a billionth smaller"
    return found


def _warned(chance: dict[str, str]) -> str:
    return ("\n\nDECIDED BY THE LAST DIGIT OF THE COMPUTER\n" + "\n".join(f"- {line}" for line in chance.values()) + "\nMost often many cases lie exactly at a limit, "
            "and a difference or a sum of decimals falls on either side of it by chance: round what is calculated to the digits of the data before it is compared, and "
            "say whether the limit itself is in. Where it comes from a method with chance in it, state the number no more exactly than it holds.") if chance else ""


def check_again(code: str, evidence: Evidence, tables: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Whether the code gives the same facts and tables when it runs once more: a report whose numbers move cannot be traced."""
    done = run_code(code, tables)
    if not done["ok"]:
        return {"failures": [f"the analysis failed when it ran again: {done['error']}"]}
    again, wrong = read_evidence(done["result"])
    return {"failures": [f"when the analysis runs again, {line}" for line in [*wrong, *differences(evidence, again)]]}


def run_code(code: str, tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return sandbox.run("analysis", code, {"tables": tables}, settings()["sandbox"], entry="analyse")


# ---------------------------------------------------------------- numbers that the pages turn out to need

def next_entry(code: str) -> str:
    """The function that the next addition to this analysis has to define."""
    names = _bound(code)
    return next(name for number in count(1) if (name := f"more_{number}") not in names)


def extended(findings: Findings, code: str, brief: Brief, record: Path) -> tuple[Findings, str]:
    """The findings with what this code adds to them, and in words what that is. It only adds: another value under an old name would change every
    page that uses it, and leave the sentence around it as it was. A code that cannot be used goes back to its writer."""
    entry = next_entry(findings.code)
    before, added = _bound(findings.code), _bound(_allowed(code, entry))
    if taken := sorted(name for name in added if name in before and not (added[name] and added[name] == before[name])):
        raise Unusable(f"The code above uses these names already, and what they stand for must not change: {', '.join(taken)}. Use them as they are, or choose others.")
    whole = f"{findings.code.rstrip()}\n\n\n{code.strip()}\n"
    run = _run(whole, brief, record / entry, adds=True)
    if not run.sound:
        raise Unusable(f"Your code cannot be used.\n{run.faults}")
    if other := differences(Evidence(findings.evidence.facts, findings.evidence.tables), _only(run.evidence, findings.evidence)):
        raise Unusable("What is there already stays as it is, for the pages and the pictures use it. Give what is new a name of its own:\n" + "\n".join(f"- {line}" for line in other))
    facts = [name for name in run.evidence.facts if name not in findings.evidence.facts]
    tables = [name for name in run.evidence.tables if name not in findings.evidence.tables]
    if not facts and not tables:
        raise Unusable(f"{entry}() gives nothing that is not there already.")
    told = [*([f"FACTS\n{describe_facts(run.evidence, facts)}"] if facts else []), *([f"TABLES\n{describe_tables(run.evidence, tables, rows=5)}"] if tables else [])]
    return replace(findings, code=whole, evidence=run.evidence), "\n\n".join(told) + _warned({name: line for name, line in run.chance.items() if name in facts})


def _only(evidence: Evidence, names: Evidence) -> Evidence:
    """Those facts and tables that have a name of these."""
    return Evidence({name: fact for name, fact in evidence.facts.items() if name in names.facts}, {name: table for name, table in evidence.tables.items() if name in names.tables})


def _bound(code: str) -> dict[str, str]:
    """The names a script gives at its top level, and of the imported ones what they stand for."""
    found: dict[str, str] = {}
    for node in ast.parse(code).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update({alias.asname or alias.name.split(".")[0]: f"{getattr(node, 'module', '')}.{alias.name}" for alias in node.names})
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = ""
        else:
            found.update({item.id: "" for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)})
    return found
