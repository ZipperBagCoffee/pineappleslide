"""Command line entry: `python -m slideengine run --question ... --data ... [--data ...] --out ...`."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import get_args

import yaml

from . import __version__, config
from .specs import RunInputs, SpecError, load_report, load_spec, read_data_file
from .specs.inputs import CausalDesign, ColumnRole, DomainDesign, LlmMode, ModelDesign, TargetKind

ROLE_HELP = ", ".join(get_args(ColumnRole))
TOOLS = [name for name in get_args(LlmMode) if name not in ("auto", "replay", "none")]
TARGET_HELP = ", ".join(get_args(TargetKind))
STRICT_HELP = ("exit with code 1 when a check fails: numbers on the slides, slide rules, slides that contradict each other "
               "(blockers in record/semantic.json), html/pdf/pptx differences, or a picture that is redrawn differently. "
               "The report is written either way. Without it a failed check does not change the exit code")

RUN_STRICT_HELP = ("exit with code 1 when the expert of the engine still calls a statement on a slide wrong or not shown, or when a check of the files "
                   "fails: numbers that come out otherwise when they are worked out again, html/pdf/pptx differences, or a picture that is redrawn "
                   "differently. The report is written either way. Without it nothing of this changes the exit code")

OPEN_HELP = "The exit code is 3 when something you asked stays unanswered; the output says first what that is."
UNANSWERED = 3      # `quick` and `compose`: the files are there, and something the person asked stays open


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slideengine",
        description=(
            "Give a question and data files; get a report in one folder: "
            "deck.html, deck.pdf, deck.pptx (same look), deck_data.xlsx (the data behind every picture) "
            "and make_charts.py (draws the pictures again)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"slideengine {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")

    reach = commands.add_parser("reachability", help="count chart kinds and verify automatic choices on example slides")
    examples = Path(__file__).resolve().parents[2] / "examples" / "cases"
    reach.add_argument("--examples", nargs="?", type=Path, default=examples, const=examples,
                       help="example case or directory of cases containing question_spec*.yaml")
    reach.add_argument("--details", action="store_true", help="show each selection path, method, table, drawing and final slide")

    make = commands.add_parser(
        "run",
        help="make a report that answers a question from one or several data files",
        description=(
            "Make a report that answers a question from one or several data files. A language model works out the answer, tests it on "
            "the raw data, writes the pages and draws the pictures; the engine runs the calculations, puts in every number, checks "
            "the pages and has them read and corrected. Started again with the same question, data and folder, it goes on where "
            "it stopped."
        ),
        epilog="Options such as --role, --target or --chart belong to `quick`, which answers one question on one table by fixed rules.",
    )
    make.add_argument("--question", required=True, help="what the report has to answer, in your own words; it may have several parts")
    make.add_argument("--data", required=True, type=Path, action="append", metavar="FILE",
                      help="data file (.csv, .tsv, .txt, .dat, .xlsx or .json) with the records as they were recorded, one row for each case, and not averages or percentiles of them; "
                           "repeat it for several files")
    make.add_argument("--out", required=True, type=Path, help="folder to write the report into")
    make.add_argument("--lang", default="en", help=f"report language (default: en; available: {', '.join(config.available_languages())})")
    make.add_argument("--audience", default="", metavar="TEXT", help="who reads it and what they know (default: colleagues who work with data and technology and are new to this analysis)")
    make.add_argument("--context", default="", metavar="TEXT",
                      help="what the data do not say: what one row is, how it was measured, what has to be decided; words, or a .md or .txt file")
    make.add_argument("--plan", action="store_true",
                      help="stop before anything is drawn and show the answer, what it assumes and the titles of the pages; the same command without it goes on from there")
    make.add_argument("--change", default="", metavar="TEXT",
                      help="what is to be otherwise in the plan that lies in the folder of --out, such as an assumption that is wrong or a page that is missing; words, or a .md or .txt file. "
                           "Only what it touches is worked out again. With --plan the changed plan is shown")

    change = commands.add_parser("change", help="change chosen pages of a finished report made with `run`, and nothing else",
                                 description="Change chosen pages of a finished report. The others stay as they are, and the output says which are the same and which had to change too, and why. It is written into another folder.")
    change.add_argument("--report", required=True, type=Path, metavar="FOLDER", help="the folder of the finished report")
    change.add_argument("--page", required=True, nargs=2, action="append", metavar=("NUMBER", "TEXT"), help="the number of a page and what has to change on it, in your own words; repeat it for several pages")
    change.add_argument("--out", required=True, type=Path, help="another folder to write the changed report into")
    for command in (make, change):
        command.add_argument("--llm", choices=TOOLS, help=f"command line tool the model is asked through; you must be signed in to it (default: the first of {', '.join(TOOLS)} that is installed)")
        command.add_argument("--model", metavar="NAME", help="model to ask, as that tool names it (default: what the tool uses)")
        command.add_argument("--effort", metavar="LEVEL", help="reasoning effort, as that tool names it, such as high (default: what the tool uses)")
        command.add_argument("--strict", action="store_true", help=RUN_STRICT_HELP)

    run = commands.add_parser(
        "quick",
        help="answer one question on one table by fixed rules, in a few minutes",
        description="Answer one question on one table: fixed rules pick the statistics and the charts. See `run` for a report that explains. "
                    + OPEN_HELP,
    )
    run.add_argument("--question", required=True, help="the question the report should answer")
    run.add_argument("--data", required=True, type=Path, help="data file (.csv, .tsv, .txt, .dat, .xlsx or .json)")
    run.add_argument("--out", required=True, type=Path, help="folder to write the report into")
    run.add_argument("--inputs", type=Path, metavar="FILE",
                     help="a .yaml file holding any of the optional inputs below (field names of the run "
                          "inputs); options given on the command line win. File paths inside it are "
                          "read relative to that file")
    run.add_argument("--lang",
                     help=f"report language (default: en; available: {', '.join(config.available_languages())})")
    run.add_argument("--audience", choices=["executive", "practitioner", "expert"],
                     help="who reads the deck (default: practitioner)")
    run.add_argument("--purpose", choices=["present", "read"],
                     help="shown in a meeting or read alone (default: present)")
    run.add_argument("--row-meaning", help="what one row of the data is, e.g. 'one order'")
    run.add_argument("--randomized", choices=["yes", "no"],
                     help="were the groups assigned at random? Not given: the engine assumes no "
                          "and does not word results as causes")
    run.add_argument("--role", action="append", default=[], metavar="COLUMN=ROLE",
                     help=f"Roles: {ROLE_HELP}. Pair an outcome with paired_measurement for agreement. "
                          "Repeat feature for PCA or predictor for regression. Pair predicted_score with "
                          "true_label on held-out data. For learning curves supply train_size, train_score "
                          "and validation_score. Use normality for a distribution check and group for comparisons. "
                          "Pair state_from with state_to for moves between grades (optionally count or weight). "
                          "Give several before-after pairs with `pairs` in the --inputs file.")
    run.add_argument("--causal-design", choices=get_args(CausalDesign),
                     help="Declare an outcome and treatment (0 control, 1 treated) except for rd. "
                          "For DiD supply integer period and ever-treated status, plus cohort_time for "
                          "staggered adoption (ignored for controls). For ipw, aipw or uplift supply "
                          "numeric baseline covariates. For bayesian_ab supply randomized yes and a 0/1 outcome.")
    run.add_argument("--treatment-time", type=int, help="first treated period in common-start DiD")
    run.add_argument("--cutoff", type=float, help="rd assigns treatment at or above this running_var value")
    run.add_argument("--bandwidth", type=float, help="rd window on each side of the cutoff in running_var units")
    run.add_argument("--prior-alpha", type=float, help="beta prior success shape for both Bayesian arms")
    run.add_argument("--prior-beta", type=float, help="beta prior failure shape for both Bayesian arms")
    run.add_argument("--domain-design", choices=get_args(DomainDesign),
                     help="Use unit_id, visit or time and outcome for longitudinal data, feature columns "
                          "for clustering or embedding, part, appraiser, reference and outcome for gage, "
                          "or factors and an outcome for DOE. For finance, operations and inference studies, "
                          "see examples/cases/d4_* for roles and parameters.")
    run.add_argument("--domain-param", action="append", default=[], metavar="KEY=VALUE",
                     help="Override a design parameter, e.g. window=20 or cutoff=650. Repeat for other keys.")
    run.add_argument("--model-design", choices=get_args(ModelDesign),
                     help="Fit a declared model or evaluate supplied held-out predictions")
    run.add_argument("--detailed-explanations", action="store_true", default=None,
                     help="Report permutation importance and the full SHAP analysis for a tree ensemble")
    run.add_argument("--regularization", choices=["ridge", "lasso"],
                     help="select the penalty by cross-validation on predictors or declared covariates")
    run.add_argument("--reference-period", help="baseline value of monitor_period for monitor_value or predicted_score")
    run.add_argument("--target", action="append", default=[], metavar="MEASURE:KIND=VALUE",
                     help=f"Repeatable. Kinds: {TARGET_HELP}. Margins are symmetric in outcome units. "
                          "For two-arm planning supply planned_effect and planned_sd, optionally target_power. "
                          "On predicted_score set threshold or both error costs (calibrated probabilities).")
    run.add_argument("--lower-is-better", action="append", default=[], metavar="MEASURE",
                     help="a measure where lower is the good direction (costs, defects); repeatable")
    run.add_argument("--reference-text", type=Path, help="a text file a diagram may be drawn from")
    run.add_argument("--boundary", type=Path, help="map boundary file; map charts need it")
    run.add_argument("--chart", action="append", default=[], metavar="CHART_ID",
                     help="ask for a chart by its registry id; repeatable")
    run.add_argument("--ask", action="append", default=[], metavar="QUESTION",
                     help="a sub-question the report must answer, in your own words; repeatable, the order is kept. "
                          "Limit one to some columns or name its decision with `agenda` in the --inputs file")
    run.add_argument("--agenda-mode", choices=["replace", "extend"],
                     help="your sub-questions replace the standard ones (default) or follow them")
    run.add_argument("--llm", choices=get_args(LlmMode),
                     help=f"language model use: {', '.join(TOOLS)} (ask the model through this command line tool), auto (the first of them that is installed; "
                          "default), replay (recorded answers), none (needs --question-spec)")
    run.add_argument("--replay-dir", type=Path, help="folder of recorded model answers (with --llm replay)")
    run.add_argument("--question-spec", type=Path, help="a ready question spec file (.json or .yaml)")
    run.add_argument("--strict", action="store_true", help=STRICT_HELP)

    export = commands.add_parser(
        "export",
        help="write the files of a report again from its record, without the model",
        description=(
            "Write deck.html, deck.pdf, deck.pptx, deck_data.xlsx and make_charts.py again from what the record of a report "
            "holds in record/bundle, then compare the three formats. The numbers of a report made with `run` are worked out once "
            "more from the data in its record. If they come out otherwise, nothing is written."
        ),
    )
    export.add_argument("--bundle", required=True, type=Path, help="the folder record/bundle of a report")
    export.add_argument("--out", required=True, type=Path, help="folder to write the outputs into")
    export.add_argument("--lang", help="another language for a report made with `quick` or `compose`")
    export.add_argument("--purpose", choices=["present", "read"],
                        help="for a report made with `quick` or `compose`: shown in a meeting or read alone (default: what it was "
                             "made for, else present; text to present is never shrunk below the presenting minimum size)")
    export.add_argument("--no-verify", action="store_true",
                        help="skip the three-format comparison and the script re-run, and write a report made with `run` without "
                             "working out its numbers again")
    export.add_argument("--strict", action="store_true", help="exit with code 1 when a check fails or, in a report made with `run`, the expert of the engine still calls a "
                        "statement wrong or not shown. The files are written either way. What --no-verify skips is not judged")

    inspect = commands.add_parser(
        "inspect",
        help="show the sheets, columns, types, missing values and possible keys of data files",
        description=("Show what one or several data files hold, before writing a report file for `compose`. With several "
                     "tables it also lists the columns that could join two of them: which side repeats the key (1:1, 1:N, "
                     "N:M) and which values find no match. It joins nothing."),
    )
    inspect.add_argument("--data", required=True, type=Path, action="append", metavar="FILE",
                         help="data file (.csv, .tsv, .txt, .dat, .xlsx or .json); repeat it to look at several files together")
    inspect.add_argument("--sheet", help="one sheet of an .xlsx file, by name (default: every sheet); with one --data only")
    inspect.add_argument("--json", action="store_true", help="print json instead of tables")

    compose = commands.add_parser(
        "compose",
        help="make one report from several questions and tables named in a report file",
        description=(
            "Analyse every section of a report file on its own table, check its numbers against that table's "
            "results, and write one deck. Paths in the file are relative to it. " + OPEN_HELP
        ),
    )
    compose.add_argument("report", type=Path, metavar="REPORT_YAML", help="report file (.yaml or .json)")
    compose.add_argument("--out", required=True, type=Path, help="folder to write the report into")
    compose.add_argument("--plan", action="store_true",
                         help="stop after the analysis: write plan.json (findings, charts, fact ids, open questions) "
                              "and facts.json, no slides")
    compose.add_argument("--from-plan", type=Path, metavar="DIR",
                         help="make the report from the plan that --plan wrote into DIR: the model is not asked again, and "
                              "the report stops when an input, a number, a title or a chart is not the planned one. "
                              "Author text, section titles and their order may change. With --plan: check new author text "
                              "against the same results")
    compose.add_argument("--no-compare", action="store_true",
                         help="skip the three-format comparison and the script re-run")
    compose.add_argument("--strict", action="store_true",
                         help=STRICT_HELP + ". With --plan: when a number of a section or a text of the author is wrong. "
                                            "Comparisons skipped by --no-compare are not judged")
    return parser


def _parse_roles(items: list[str]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for item in items:
        column, sep, role = item.partition("=")
        if not sep or not column or not role:
            raise SpecError(f"--role {item!r}: write it as COLUMN=ROLE, e.g. --role arm=group")
        roles[column] = role
    return roles


def _parse_targets(items: list[str]) -> list[dict[str, object]]:
    targets: list[dict[str, object]] = []
    for item in items:
        left, sep, value = item.partition("=")
        measure, sep2, kind = left.rpartition(":")
        if not sep or not sep2 or not measure or not kind:
            raise SpecError(
                f"--target {item!r}: write it as MEASURE:KIND=VALUE, e.g. --target diameter:upper_spec=10.2"
            )
        try:
            number = float(value)
        except ValueError:
            raise SpecError(f"--target {item!r}: {value!r} is not a number") from None
        targets.append({"measure": measure, "kind": kind, "value": number})
    return targets


PATH_FIELDS = ("reference_text_path", "boundary_path", "replay_dir", "question_spec_path")


def _inputs_file(path: Path | None) -> dict[str, object]:
    """Optional inputs from a .yaml file; paths in it are relative to the file's folder."""
    if path is None:
        return {}
    data = read_data_file(path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SpecError(f"{path}: must hold field names and values, e.g. 'language: en'")
    for reserved in ("question", "data_path", "out_dir"):
        if reserved in data:
            raise SpecError(f"{path}: give {reserved!r} on the command line, not in the inputs file")
    for field in PATH_FIELDS:
        if data.get(field) is not None:
            data[field] = (path.parent / str(data[field])).resolve()
    return data


def inputs_from_args(args: argparse.Namespace) -> RunInputs:
    """Turn command line arguments into validated run inputs. The one place they are parsed.

    Order: engine defaults, then the --inputs file, then options given on the command line.
    """
    data = _inputs_file(args.inputs)
    for item in args.domain_param:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip() or not raw.strip():
            raise SpecError("--domain-param requires KEY=VALUE")
        params = data.setdefault("domain_params", {})
        if not isinstance(params, dict):
            raise SpecError("domain_params must be a mapping")
        try:
            params[key.strip()] = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise SpecError(f"invalid --domain-param {item!r}: {exc}") from None
    if args.ask:                    # questions on the command line follow those of the file
        agenda = data.setdefault("agenda", [])
        if not isinstance(agenda, list):
            raise SpecError("agenda must be a list of items with an ask")
        agenda.extend({"ask": ask} for ask in args.ask)
    given: dict[str, object] = {
        "agenda_mode": args.agenda_mode,
        "language": args.lang,
        "audience": args.audience,
        "purpose": args.purpose,
        "row_meaning": args.row_meaning,
        "randomized": None if args.randomized is None else args.randomized == "yes",
        "column_roles": _parse_roles(args.role) or None,
        "causal_design": args.causal_design,
        "treatment_time": args.treatment_time,
        "cutoff": args.cutoff,
        "bandwidth": args.bandwidth,
        "prior_alpha": args.prior_alpha,
        "prior_beta": args.prior_beta,
        "domain_design": args.domain_design,
        "model_design": args.model_design,
        "detailed_explanations": args.detailed_explanations,
        "regularization": args.regularization,
        "reference_period": args.reference_period,
        "targets": _parse_targets(args.target) or None,
        "lower_is_better": args.lower_is_better or None,
        "reference_text_path": args.reference_text,
        "boundary_path": args.boundary,
        "requested_charts": args.chart or None,
        "llm": args.llm,
        "replay_dir": args.replay_dir,
        "question_spec_path": args.question_spec,
    }
    data.update({name: value for name, value in given.items() if value is not None})
    data.update({"question": args.question, "data_path": args.data, "out_dir": args.out})
    inputs = load_spec(RunInputs, data, "run inputs")
    config.load_text(inputs.language)      # unknown language stops here, with the list of known ones
    for label, path in (("data file", inputs.data_path), ("reference text", inputs.reference_text_path),
                        ("boundary file", inputs.boundary_path), ("question spec", inputs.question_spec_path)):
        if path is not None and not path.is_file():
            raise SpecError(f"{label} not found: {path}")
    return inputs


def _make(args: argparse.Namespace) -> int:
    """`run`: the report, its answer and where to read what it rests on. The steps are told on stderr."""
    from .author import ask
    from .author.report import make_report
    from .render.export import failed_checks

    def words(given: str, option: str) -> str:
        """The words of an option, or of the text file it names. A file name may hold spaces, and a sentence may end in one."""
        if Path(given).suffix.lower() not in (".md", ".txt"):
            return given
        if Path(given).is_file():
            return Path(given).read_text(encoding="utf-8-sig")
        if len(given.split()) > 1:
            return given
        raise SpecError(f"{option}: there is no file {given}")
    result = make_report(args.question, args.data, args.out, language=args.lang, audience=words(args.audience, "--audience"),
                         context=words(args.context, "--context"), client=ask.model_client(args.llm, args.model, args.effort), say=lambda line: print(line, file=sys.stderr, flush=True),
                         plan=args.plan, change=words(args.change, "--change"))
    if isinstance(result, Path):
        _write_out(f"{result.read_text(encoding='utf-8')}\nPlan ready: {result.as_posix()}\nThe same command without --plan goes on from here and draws the report. If something is not as it should be, "
                   "add --change \"...\" to it: what it does not touch is kept. Another --question, --context or --data begins anew.\n")
        return 0
    _print_report(result, [config.phrase(result.language, "cli", "what_it_rests_on"), config.phrase(result.language, "cli", "where_numbers_come_from")])
    return _strict_code(args.strict, failed_checks(result))


def _change(args: argparse.Namespace) -> int:
    """`change`: the report with chosen pages changed, and which of the others are the same."""
    from .author import ask
    from .author.report import change_report
    from .render.export import failed_checks

    if wrong := [number for number, _wish in args.page if not number.isdigit()]:
        raise SpecError(f"--page {wrong[0]}: write the number of a page and then what has to change on it")
    wishes: dict[int, str] = {}
    for number, wish in args.page:
        wishes[int(number)] = " ".join(filter(None, [wishes.get(int(number)), wish]))
    result, lines = change_report(args.report, wishes, args.out, client=ask.model_client(args.llm, args.model, args.effort), say=lambda line: print(line, file=sys.stderr, flush=True))
    _print_report(result, [*lines, config.phrase(result.language, "cli", "what_it_rests_on")])
    return _strict_code(args.strict, failed_checks(result))


def export_from_args(args: argparse.Namespace) -> int:
    """`export`: write a deck bundle's outputs and say where they are and what needs a look."""
    from .author import output          # imported here so `--help` does not load the renderers
    from .render import export
    output.mend(args.out.resolve())     # an export that was killed may have moved aside the very record that is to be read
    if (args.bundle / output.BUNDLE_FILE).is_file():
        if args.lang or args.purpose:
            raise SpecError("--lang and --purpose do not apply to this report: its pages were written in one language, to be read alone")
        result = output.write_again(args.bundle, args.out, verify=not args.no_verify)
    else:
        result = export.export_bundle(args.bundle, args.out, language=args.lang, purpose=args.purpose,
                                      verify=not args.no_verify)
    _print_report(result)
    return _strict_code(args.strict, export.failed_checks(result))


def _print_report(result, extra_lines: list[str] | None = None, unanswered: list[str] | None = None) -> None:
    """Say where the report is and what needs a look. `unanswered`: what the person asked and
    the report does not say. It comes first, and such a report is not called ready. Nor is one whose answer is not settled."""
    language, unsettled = result.language, result.unsettled
    lines = [
        *_open_lines(unanswered or [], language),
        *([config.phrase(language, "cli", "not_settled"), *(f"  - {line}" for line in unsettled)] if unsettled else []),
        config.phrase(language, "cli", "report_draft" if unsettled else "report_open" if unanswered else "report_ready", folder=result.out_dir.as_posix()),
        config.phrase(language, "cli", "deck_files", n=result.slide_count),
        config.phrase(language, "cli", "data_file", n=result.chart_count),
        config.phrase(language, "cli", "script_file"),
    ]
    if look := [item for item in result.needs_attention if item.message not in unsettled]:
        lines.append(config.phrase(language, "cli", "needs_your_attention", n=len(look)))
        lines.extend(f"  - {item.line()}" for item in look)
    lines.extend(extra_lines or [])
    _write_out("\n".join(lines) + "\n")


def _open_lines(unanswered: list[str], language: str) -> list[str]:
    return [config.phrase(language, "cli", "not_answered"), *(f"  - {text}" for text in unanswered)] if unanswered else []


def _strict_code(strict: bool, failures: list[str]) -> int:
    """The exit code of a finished report: 1 with --strict when a check failed, and the failures on stderr."""
    if not strict or not failures:
        return 0
    lines = [f"strict: {len(failures)} failed check(s)", *(f"  - {text}" for text in failures)]
    print("\n".join(lines).encode(sys.stderr.encoding or "utf-8", "replace").decode(sys.stderr.encoding or "utf-8"),
          file=sys.stderr)
    return 1


def _write_out(text: str) -> None:
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:          # a pipe whose code page lacks the report language: send UTF-8
        sys.stdout.flush()
        sys.stdout.buffer.write(text.encode("utf-8"))


def _inspect(args: argparse.Namespace) -> int:
    from .question.inspect import inspect_data, inspect_files, inspection_text

    if len(args.data) > 1 and args.sheet is not None:
        raise SpecError("--sheet names a sheet of one file: give it with a single --data")
    result = inspect_files(args.data) if len(args.data) > 1 else inspect_data(args.data[0], sheet=args.sheet)
    _write_out(json.dumps(result, ensure_ascii=False, indent=2) + "\n" if args.json else inspection_text(result))
    return 0


def _compose(args: argparse.Namespace) -> int:
    from . import plan_io
    from .compose import compose_report
    from .render.export import failed_checks

    report, plan = load_report(args.report), plan_io.Plan(args.from_plan) if args.from_plan else None
    inputs = plan_io.report_inputs(report, args.out)
    if plan:
        report = plan.locked(report, inputs, args.out)
    runs = []

    def analysed(sections):
        runs.extend(sections)
        if plan:
            plan.check(sections)

    outcome = compose_report(report, args.out, plan_only=args.plan, compare_formats=not args.no_compare,
                             on_sections=analysed)
    open_code = UNANSWERED if outcome.unanswered else 0
    plan_io.record_report(args.report, report, inputs, args.out, plan)
    if args.plan:
        plan_io.save_plan(report, inputs, runs, args.out)
    notes = [f"  note: {text}" for text in plan.notes(report)] if plan else []
    if outcome.export:
        _print_report(outcome.export, [
            config.phrase(report.language, "cli", "why_each_chart", path="record/decisions.md"),
            config.phrase(report.language, "cli", "where_numbers_come_from"),
            *notes,
        ], outcome.unanswered)
        return _strict_code(args.strict, failed_checks(outcome.export)) or open_code
    lines = [*_open_lines(outcome.unanswered, report.language),
             f"{'Plan written' if outcome.unanswered else 'Plan ready'}: {outcome.files['plan'].as_posix()}"]
    for section in outcome.plan["sections"]:
        lines.append(f"  {section['id']}: {section['answer']['text']}")
        lines.append(f"    {len(section['findings'])} findings, {len(section['charts'])} charts, "
                     f"{len(section['facts'])} facts, {len(section['unanswered'])} unanswered questions, "
                     f"{len(section['appendix_only'])} answered in the appendix only")
        lines.extend(f"    wrong number: {text}" for text in section["number_check_failures"])
    lines.extend(f"  to decide: {text}" for text in outcome.plan["warnings"])
    lines.extend(f"  to fix: {text}" for text in outcome.plan["problems_in_author_text"])
    lines.extend(notes)
    if not outcome.plan["problems_in_author_text"]:
        lines.append(f"Make the report from this plan with: compose {args.report.as_posix()} --from-plan "
                     f"{args.out.as_posix()} --out <another folder>")
    _write_out("\n".join(lines) + "\n")
    wrong = [f"{section['id']}: {text}" for section in outcome.plan["sections"] for text in section["number_check_failures"]]
    return _strict_code(args.strict, [*wrong, *outcome.plan["problems_in_author_text"]]) or open_code


def _example_inputs(folder: Path):
    """Include translations that reuse a question spec with a different question and language."""
    paths = sorted(folder.glob("question_spec*.yaml")) or sorted(folder.glob("*/question_spec*.yaml"))
    if not paths:
        raise SpecError(f"No example question specs found under {folder}")
    for path in paths:
        case = path.parent
        options = _inputs_file(case / "inputs.yaml")
        supplied = read_data_file(path)
        if not isinstance(supplied, dict):
            raise SpecError(f"{path}: expected a question specification")
        suffix = path.stem.removeprefix("question_spec")
        name = case.name + suffix
        options.update(question=supplied.get("raw"), data_path=case / "data.csv",
                       out_dir=case, question_spec_path=path, llm="none")
        yield name, load_spec(RunInputs, options, str(case))
        for lang in config.available_languages():
            translation = case / f"question{suffix}_{lang}.txt"
            if translation.is_file() and path.with_stem(f"{path.stem}_{lang}") not in paths:
                localized = dict(options, question=translation.read_text(encoding="utf-8").strip(), language=lang)
                yield f"{name}_{lang}", load_spec(RunInputs, localized, str(translation))


def example_evidence(folder: Path):
    """Build each deck offline from the same case files used by quick --question-spec."""
    from . import pipeline
    from .question import build_question_spec
    from .story.material import StoryReport, size

    for name, inputs in _example_inputs(folder):
        frame, profile = pipeline.profile_data(inputs.data_path, inputs)
        question = build_question_spec(inputs, profile, None)
        if inputs.requested_charts or question.requested_chart or question.diagnostic_charts:
            continue
        analysis = pipeline.run_analysis(frame, profile, question, inputs)
        plan = pipeline.plan_figures(analysis, question, profile, inputs, size("evidence"), frame=frame)
        pipeline._bind_evidence(plan, inputs.language)
        diagrams = pipeline._diagrams(inputs, profile, plan.ledger, None)
        report = StoryReport()
        deck = pipeline.build_deck(inputs, question, profile, analysis, plan, diagrams, report=report)
        for row in report.slide_evidence(deck):
            yield {"case": name, **row}
        for figure in plan.figures:
            for error in figure.record.profile_snapshot["drawing_errors"]:
                print(f"{name} {figure.spec.registry_id} excluded: {error}", file=sys.stderr)


def _reachability(args):
    from .analysis.registry import load_method_registry
    from .charts.registry import load_chart_registry

    rows = list(example_evidence(args.examples))
    counts = load_chart_registry().reachability(load_method_registry(), rows, include_paths=True)
    width = max(map(len, counts))
    headers = ("Catalog", "Drawable", "Linked", "Auto", "Shown", "Body", "Appendix", "Method", "Intent")
    print(f"{'Chart kinds':<{width}}  " + "  ".join(headers))
    for name, values in counts.items():
        print(f"{name:<{width}}  " + "  ".join(f"{n:{len(h)}}" for h, n in zip(headers, values, strict=True)))
    if args.details:
        table = [("Example", "Path", "Method", "Table", "Chart", "Figure", "Slide", "Placement", "Same data from")]
        fields = ("case", "path", "method", "table", "chart", "figure", "slide", "placement", "shared")
        table.extend(tuple(row[k] for k in fields) for row in rows)
        widths = [max(map(len, column)) for column in zip(*table)]
        for row in table:
            print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        with _alone(getattr(args, "out", None)):
            return _done(args)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped" + ". Everything answered so far is kept; the same command goes on from here" * (args.command == "run"), file=sys.stderr)
        return 130


def _alone(folder: Path | None) -> AbstractContextManager[None]:
    """No two commands write into one folder at the same time."""
    from .author.turns import alone
    return alone(folder) if folder else nullcontext()


def _done(args: argparse.Namespace) -> int:
    if args.command == "reachability":
        return _reachability(args)
    if args.command == "export":
        return export_from_args(args)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "compose":
        return _compose(args)
    if args.command == "run":
        return _make(args)
    if args.command == "change":
        return _change(args)
    inputs = inputs_from_args(args)
    from . import pipeline          # imported here so `--help` does not load every stage
    from .render.export import failed_checks
    outcome = pipeline.run(inputs)
    _print_report(outcome.export, [
        config.phrase(inputs.language, "cli", "why_each_chart", path="record/decisions.md"),
        config.phrase(inputs.language, "cli", "where_numbers_come_from"),
    ], outcome.unanswered)
    return _strict_code(args.strict, failed_checks(outcome.export)) or (UNANSWERED if outcome.unanswered else 0)


if __name__ == "__main__":
    sys.exit(main())
