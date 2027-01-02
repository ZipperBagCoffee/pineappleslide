"""Has the data computed on until the question is answered.

The model decides what has to be found out and writes the code; the engine runs it, checks what comes back and shows it to
the model beside the numbers that somebody else got from the raw data in a way of their own. The model corrects its code, or says that it is enough.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from . import sandbox
from .ask import GaveUp, Model, Unusable, lines, need, prompt, settings
from .brief import Brief, describe
from .evidence import BASES, ROWS_MAX, Evidence, Known, describe_facts, describe_tables, differences, fill, known_numbers, of_nothing, read_evidence

NO_TESTS = "(none of the tests ran)"
PRINTED = "\n\nPRINTED\n"               # stands between a code and what it printed


@dataclass
class Findings:
    steps: list[str]                # what was found, in the order that explains it
    answer: str
    evidence: Evidence
    code: str
    runs: int = 0
    conditions: list[str] = field(default_factory=list)     # what the answer hangs on: kept apart, so that it can be one plain sentence
    lacks: list[str] = field(default_factory=list)          # records that are not in the data and would change the answer
    doubts: list[str] = field(default_factory=list)         # what nobody could check
    tested: str = NO_TESTS                                  # what somebody else got from the raw data

    def in_words(self) -> str:
        parts = [("Answer", [self.answer]), ("Found", self.steps), ("What the answer depends on, and what would change it", self.conditions), ("What could be wrong", self.doubts), ("Notes of the analysis", self.evidence.notes)]
        return "\n".join(f"{name}:\n" + "\n".join(f"- {line}" for line in said) for name, said in parts if said)


@dataclass
class _Run:
    faults: str                     # why it cannot be used; empty when it ran and everything it returned can
    outcome: str
    evidence: Evidence = field(default_factory=Evidence)

    @property
    def sound(self) -> bool:
        return not self.faults


def analyse(model: Model, brief: Brief, record: Path, told: tuple[Findings, str] | None = None) -> Findings:
    """Findings that the model itself judged right and sufficient after seeing them. `told`: those of a plan or a report, and what somebody who read it says of them.
    They are answered with better code, or stay as they are."""
    with model.step():
        return _analysed(model, brief, record, told)


def _analysed(model: Model, brief: Brief, record: Path, told: tuple[Findings, str] | None) -> Findings:
    rounds, words, data = settings()["rounds"], brief.words(), describe(brief.sources)
    rules = prompt("analysis_code", rows_most=f"{ROWS_MAX:,}", language=words.pop("language"))
    if told:
        held, wish = told
        code, number, counted, doubts = held.code, held.runs, held.tested, held.doubts
    else:
        code, number, wish, counted, doubts = model.ask("analysis", prompt("analysis", data=data, rules=rules, **words), _read_code), 0, "", None, []
    beside = code                                           # the code whose results somebody else counted
    del words["audience"]
    runs = number + rounds["analysis"]
    while number < runs + rounds["repair"]:
        number += 1
        run, last = _run(code, brief, record / f"analysis_{number}"), number >= runs
        model.say(f"  run {number} of the analysis: " + (f"{len(run.evidence.facts)} facts, {len(run.evidence.tables)} tables" if run.sound else "has errors"))
        if not run.sound and number >= runs + rounds["repair"]:
            break                                           # another correction would not run any more
        if run.sound and (counted is None or last and beside != code):       # after the last run there is no other to judge it by
            otherwise = "" if told or counted else prompt("tests_otherwise")        # once: every further count would find one more way to try
            (counted, doubts), beside = _counted(model, prompt("tests", outcome=run.outcome, data=data, otherwise=otherwise, **words), brief, record / "tests"), code
        end = "This was the last run. Answer with done: true and name what stays open among the conditions." if last and run.sound else ""
        known = known_numbers(brief.question, brief.context, brief.sources, run.evidence)

        def judged() -> Findings | str:
            before = "(These were counted beside the results of an earlier code.)\n" * (beside != code and counted not in (None, NO_TESTS))        # noqa: B023 - asked before the loop goes on
            return model.ask("analysis", prompt("analysis_again", data=data, code=code, outcome="\n\n".join(filter(None, [run.outcome, wish, end])),      # noqa: B023
                                                counted=before + (counted or NO_TESTS), rules=rules, **words),     # noqa: B023
                             lambda answer: _read_verdict(answer, run, last and run.sound, known, code, number))        # noqa: B023
        said = judged()
        if isinstance(said, Findings) and beside != code:   # nobody else has counted what the report would rest on
            (counted, doubts), beside = _counted(model, prompt("tests", outcome=run.outcome, data=data, otherwise="", **words), brief, record / "tests"), code
            said = judged() if counted != NO_TESTS else said
        if isinstance(said, Findings):                      # to its author it is right and sufficient
            if said.lacks and not told:                     # told at once: who has these records can still hand them over
                model.say(f"  records that are not in the data and would settle or show more: {'; '.join(fill(line, run.evidence).text for line in said.lacks)}")
            return replace(said, tested=counted or NO_TESTS, doubts=doubts)
        code = said
        if told and number == held.runs + 1:                # what was counted belongs to the answer of before
            counted = None
    raise GaveUp(f"the analysis code still fails after {number} runs:\n{run.outcome}")


def _counted(model: Model, words: str, brief: Brief, path: Path) -> tuple[str, list[str]]:
    """What somebody who did not do the work gets from the raw data in a way of their own, while the answer can still be computed anew, and what has to be told where they get nothing."""
    try:
        return tested(model, "tests", words, brief, path).rpartition(PRINTED)[2], []
    except GaveUp:
        model.say("  the count by somebody else does not run")
        return NO_TESTS, ["Nobody else counted the answer in the raw data before the pages were written: their code did not run"]


def tested(model: Model, task: str, words: str, brief: Brief, path: Path) -> str:
    """The code of the tests an expert wrote on the raw data, and what it printed. Both stay in the record, and those of an earlier answer go."""
    for name in (".py", ".txt"):
        path.with_suffix(name).unlink(missing_ok=True)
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


def _read_code(answer: dict[str, Any], before: str = "") -> str:
    """The code of an answer. One that corrects a code gives only what changes in it: writing all of it anew took longer than everything else."""
    if not before or "changes" not in answer:
        return _allowed(need(answer, "code", str), "analyse")
    changes = need(answer, "changes", list)
    if not changes or not all(isinstance(one, dict) and isinstance(one.get("old"), str) and one["old"].strip() and isinstance(one.get("new"), str) for one in changes):
        raise Unusable("'changes' must hold at least one entry, each with 'old', lines of your code as they stand there, and 'new', what takes their place")
    for number, one in enumerate(changes, start=1):
        if (times := before.count(one["old"])) != 1:
            raise Unusable(f"change {number}: its 'old' stands {times} times in your code. Give lines that stand there once, letter by letter, or the whole code as 'code'.\n{one['old'][:400]}")
        before = before.replace(one["old"], one["new"])
    return _allowed(before, "analyse")


def _read_verdict(answer: dict[str, Any], run: _Run, last: bool, known: Known, code: str, number: int) -> Findings | str:
    """The findings of this run, or better code."""
    if not need(answer, "done", bool):
        if last:
            raise Unusable("There are no more runs. Answer with done: true, findings and answer, on the results you have.")
        return _read_code(answer, code)
    if not run.sound:
        raise Unusable("These results cannot be used yet: correct what is listed under WHAT IT GAVE and answer with done: false and the code.")
    findings, conditions, said = lines(answer, "findings"), lines(answer, "conditions"), need(answer, "answer", str)
    unknown = [problem for text in [*findings, said] for problem in fill(text, run.evidence).wrong]
    unknown += [problem for text in conditions for problem in fill(text, run.evidence, known).wrong]        # they reach the person as they are, the others only the writer
    if unknown:
        raise Unusable("\n".join(dict.fromkeys(unknown)))
    return Findings(findings, said, run.evidence, code, number, conditions, lines(answer, "lacks"))


def _run(code: str, brief: Brief, path: Path) -> _Run:
    """One run of the code, with its outcome in words. Code and outcome stay in the record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".py").write_text(code, encoding="utf-8")
    done = run_code(code, brief.tables())
    printed = f"{PRINTED}{done['printed']}" if done["printed"].strip() else ""
    if not done["ok"]:
        run = _Run(done["error"], f"The code failed.\n{done['error']}{printed}")
    else:
        evidence, wrong = read_evidence(done["result"])
        notes = "\n".join(f"- {note}" for note in evidence.notes) or "(none)"
        unsaid = [f"fact {name}: say in 'basis' where it comes from: {', '.join(BASES)}" for name, fact in evidence.facts.items() if not fact.basis]
        faults = "\n".join(f"- {line}" for line in [*wrong, *unsaid, *of_nothing(evidence)])
        told = "\n\n".join([f"FACTS\n{describe_facts(evidence)}", f"TABLES\n{describe_tables(evidence, rows=5)}", f"NOTES\n{notes}"])
        run = _Run(faults, told + printed + (f"\n\nMUST BE CORRECTED\n{faults}" if faults else ""), evidence)
    path.with_suffix(".txt").write_text(run.outcome, encoding="utf-8")
    return run


def check_again(code: str, evidence: Evidence, tables: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Whether the code gives the same facts and tables when it runs once more: a report whose numbers move cannot be traced."""
    done = run_code(code, tables)
    if not done["ok"]:
        return {"failures": [f"the analysis failed when it ran again: {done['error']}"]}
    again, wrong = read_evidence(done["result"])
    return {"failures": [f"when the analysis runs again, {line}" for line in [*wrong, *differences(evidence, again)]]}


def run_code(code: str, tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return sandbox.run("analysis", code, {"tables": tables}, settings()["sandbox"], entry="analyse")
