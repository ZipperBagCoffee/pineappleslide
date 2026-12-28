"""Claims come from a fact, never from a model-supplied number."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import cache
from string import Template

from .. import config
from ..draw import decimals_apart, format_number
from ..draw._base import CURRENCY_SIGNS
from ..question.llm import LlmError
from ..render.textfit import fit_text, line_breaks
from ..specs import Fact, FactValue, TextElement
from ..units import name_and_unit


NOT_A_CLAIM = "expected a claim"


@cache
def pack(language):
    return config.read_registry_yaml("story", language + ".yaml")


@cache
def rules():
    return pack("rules")


def ascii_minus(text):
    """Slide text writes minus as "-": PowerPoint takes U+2212 from another font than the browser in Korean decks."""
    return text.replace("−", "-")


def particle(word, form, language="ko"):
    """The form of a particle ("을" or "를") that follows this word, by its final consonant.

    A Hangul syllable shows its final consonant. A number, a unit or a Latin name is judged by how it is read.
    """
    rule = pack(language)["particles"]
    pair = next(pair for pair in rule["pairs"] if form in pair)
    text = re.sub(r"[^\w%]+$", "", word)
    if not text:
        return form
    if "가" <= text[-1] <= "힣":
        final = (ord(text[-1]) - ord("가")) % 28          # 28 finals per vowel in the Unicode syllable block, 8 = ㄹ
        closed, liquid = final > 0, final == 8
    else:
        last = re.search(r"[A-Za-zµ%]+$|\d$", text)
        last = last.group() if last else text[-1]
        unit = next((kind for kind, names in rule["units"].items() if last in names), None) if re.search(r"\d", text) else None
        if unit:
            closed, liquid = unit != "open", unit == "liquid"
        elif last.isalpha() and last.isupper():
            closed, liquid = last[-1] in rule["letters"], last[-1] in "LR"       # 엘 and 알 end in ㄹ
        else:
            closed, liquid = (bool(re.search(rule[key], last.casefold())) for key in ("final", "liquid"))
    if pair[1] == "로":
        closed = closed and not liquid
    return pair[0] if closed else pair[1]


def _agree(form, language, words):
    """The template with each particle right after a placeholder in the form that the placeholder's word takes."""
    if "particles" not in pack(language):
        return form
    known = "|".join(sorted((p for pair in pack(language)["particles"]["pairs"] for p in pair), key=len, reverse=True))
    return re.sub(r"\{(\w+)\}(" + known + r")(?![가-힣])",
                  lambda m: "{" + m.group(1) + "}" + particle(str(words.get(m.group(1), "")), m.group(2), language), form)


def fill(form, language, **words):
    return ascii_minus(_agree(form, language, words).format(**words))


def phrase(language, key, **args):
    return fill(pack(language)["templates"][key], language, **args)


def match_rule(group, text):
    return next((k for k, pattern in rules()[group].items() if re.search(pattern, text)), None)


def local_label(text, language):
    wording = pack(language)
    for prefix, template in wording.get("metric_subjects", {}).items():
        if text.startswith(prefix):
            return template.format(feature=text[len(prefix):].replace("_", " "))
    return wording["subjects"].get(text.casefold(), text)


def missing_question(text, language):
    key = match_rule("unanswered", text)
    if key:
        return pack(language)["unanswered"][key]
    if foreign(text, language):
        return config.phrase(language, "deck", "unknown_question")
    return text.replace("_", " ")


def foreign(text, language):
    """Is this an English sentence in a Korean deck? A Korean sentence may hold names such as USD, ROI or Engineering."""
    return language == "ko" and bool(re.search("[a-zA-Z]", text)) and not re.search("[가-힣]", text)


def _unspecified_currency(fact):
    return (not fact.value.unit and fact.aggregation in ("mean", "sum")
            and re.search(rules()["money"]["fields"], fact.measure or "", re.I))


def null_value(fact):
    """The no-effect value the interval of this fact is read against (1 for a ratio, 0 for a difference), or None."""
    if fact.value.ci_low is None:
        return None
    stated = fact.params.get("null_value")
    if isinstance(stated, (int, float)):
        return float(stated)
    return {"ratio": 1.0, "difference": 0.0}.get(match_rule("effects", fact.definition))


def display(fact, language):
    """Keep reporting precision independent of the stored estimate.

    An estimate or bound that differs from the no-effect value never prints as that value (1.043 is not 1.0), and a trend
    that is not flat never prints as zero.
    """
    v, share = fact.value, rules()["shares"]
    decimals, stated = v.display_decimals, [x for x in (v.number, v.ci_low, v.ci_high) if x is not None]
    if _unspecified_currency(fact):
        return min(decimals, rules()["money"]["decimals"]), v.unit
    if v.unit in share["units"] and abs(v.number) >= share["from"]:
        # Nothing but the whole prints as 0% or 100%.
        decimals = min(decimals, decimals_apart((v.number,), (0, 100), share["decimals"]))
    elif v.unit in CURRENCY_SIGNS and all(float(f"{x:.{decimals}f}").is_integer() for x in stated):
        decimals = 0                            # "71,644.0 USD" says no more than "71,644 USD"
    null = 0.0 if fact.type == "F08" else null_value(fact)
    return decimals if null is None else decimals_apart(stated, (null,), decimals), v.unit


def _amount(value, decimals, unit):
    """The number as `format_number` prints it, with a Korean counter set directly behind it ("17.0건", but "17.0 pp")."""
    text = format_number(value, decimals, unit)
    return text.replace(f" {unit}", unit) if re.match("[가-힣]", unit or "") else text


def number(fact: Fact, language="en"):
    value = fact.value
    return _amount(value.number + 0.0, *display(fact, language))        # + 0.0: no "-0.00" for a flat slope


def size(fact: Fact, language="en"):
    """The number without its minus sign, for wording whose verb already says that it fell ("2.8 pp 감소")."""
    return _amount(abs(fact.value.number), *display(fact, language))


def counting_unit(label, language):
    """The counter of a measure whose name says that it counts things: "건" of "배송 건수", "부" of "구입량(부)", else ""."""
    rule = pack(language).get("counters")
    if not rule:
        return ""
    if brackets := re.search(r"\(([^()]+)\)\s*$", label):
        return brackets[1].strip() if brackets[1].strip() in rule["units"] else ""
    return next((counter for ending, counter in rule["names"].items() if label.strip().endswith(ending)), "")


def _singular(noun):
    return next((re.sub(ending, one, noun) for ending, one in pack("en")["counted_step"]["singular"] if re.search(ending, noun)), noun)


def _one_more(name, language):
    """"copy per new release" of "copies per new release", or "" where the name does not show that it counts things."""
    rule = pack(language).get("counted_step")
    head = re.match(rule["head"], name, re.I) if rule else None
    if head is None or re.search(rule["not_counted"], head["noun"], re.I) or (one := _singular(head["noun"])) == head["noun"]:
        return ""
    return one[:1].lower() + one[1:] + name[head.end():]


def slope_step(fact, language):
    """(kind, unit) of what a slope is counted per: ("unit", "mg") for a measure with a unit, ("counted", "copy per new
    release") for one that counts things, or ("plain", "") when nothing tells what one more of it is."""
    column, label = fact.params["x"], str(fact.params.get("x_label") or "")
    if unit := name_and_unit(column, label)[1]:
        return "unit", _singular(unit) if language == "en" and re.fullmatch("[a-z]{3,}s", unit) else unit
    names = [column.replace("_", " "), label]
    one = next((word for name in names if (word := counting_unit(name, language) or _one_more(name, language))), "")
    return ("counted", one) if one else ("plain", "")


# A number that does not run on into another one.
def _printed(value):
    return r"(?<![\d.,-])" + re.escape(value) + r"(?![\d.,]*\d)"


def _says_fall(text, language):
    return bool(re.search(pack(language)["direction"]["decrease"], text, re.I))


def _signed(text, fact, language):
    """Give a stated fall its minus sign back: "2.8 pp 감소" states a change of -2.8 pp. The verb must stand in the same
    part of the text and the fact itself must have fallen, so a bare magnitude is still an error."""
    if fact.value.number >= 0 or fact.direction not in ("decrease", "lower"):
        return text
    pattern, value = _printed(ascii_minus(size(fact, language))), ascii_minus(number(fact, language))
    return " · ".join(re.sub(pattern, lambda _: value, part, count=1)
                      if _says_fall(_without_names(part, _names(fact)), language) else part
                      for part in text.split(" · "))


def share_counts(fact):
    """(rows counted, all rows) behind a share of rows, or None. A share of money or a weighted share counts no rows."""
    v, p = fact.value, fact.params
    if v.unit != "%" or fact.type not in ("F01", "F04", "F05", "F06") or p.get("weighted"):
        return None
    if fact.aggregation not in ("rate", "count") or (fact.type == "F01" and fact.aggregation != "rate"):
        return None
    whole = v.n or p.get("whole")               # the same two numbers the number check accepts (verify/numbers.py)
    if not whole or whole != round(whole):
        return None
    # Only the rounding error of the stored percentage may be left: anything else is no share of this many rows.
    part = v.number * whole / 100
    return (round(part), round(whole)) if abs(part - round(part)) <= 1e-9 * whole else None


def share_amounts(fact, ledger):
    """(amount, whole) behind a share of a sum as facts of the ledger, or None. "70.1% of the loads" does not say how many
    loads, and a reader who finds another total in the deck takes that one for the whole."""
    if (ledger is None or fact.type not in ("F04", "F05") or fact.aggregation != "sum" or fact.value.unit != "%"
            or match_rule("gross_sides", fact.definition)):
        return None
    peers = [f for f in ledger.facts if f.aggregation == "sum" and (f.measure, f.subspace) == (fact.measure, fact.subspace)]
    whole = next((f.params["whole"] for f in [fact, *peers] if f.type == "F04" and f.breakdown == fact.breakdown and f.params.get("whole")), None)
    amounts = [f for f in peers if f.type in ("F01", "F06") and f.value.unit != "%"]
    if not whole or whole <= 0 or not amounts or not 0 < fact.value.number < 100:
        return None

    def stated(key, words, value, categories):
        """The fact that states this sum already, else a new one in the unit and precision of the others."""
        for f in amounts:
            if (f.breakdown if f.focus else None) == (fact.breakdown if categories else None) and [
                    part.value for part in f.focus] == categories and math.isclose(f.value.number, value):
                return f
        return ledger.add(Fact(
            id=f"{fact.id}.{key}", type="F01", definition=words, measure=fact.measure, aggregation="sum", subspace=fact.subspace,
            value=FactValue(number=value, unit=amounts[0].value.unit, display_decimals=amounts[0].value.display_decimals),
            code_ref="slideengine.story.wording:share_amounts"))

    held = [str(name) for name in fact.params.get("categories") or [part.value for part in fact.focus]]
    return (stated("amount", f"Total {fact.measure} of {', '.join(held)}", fact.value.number * whole / 100, held),
            stated("whole", f"Total {fact.measure} that the share is taken of", whole, []))


def states_amounts(text, amounts, language):
    """Does the text already give the amount and the whole of a share?"""
    return all(re.search(_printed(format_number(f.value.number, display(f, language)[0])), text) for f in amounts)


def basis_amounts(amounts, language, key, **words):
    """(words, facts in the order the words state them) for "435 of 785"."""
    part, whole = amounts
    text = phrase(language, key, part=format_number(part.value.number, display(part, language)[0]) if language == "en" else number(part, language),
                  whole=number(whole, language), **words)
    return text, sorted(amounts, key=lambda f: text.rfind(format_number(f.value.number, display(f, language)[0])))


def counted_rows(fact, count, language):
    """"76 repair jobs" when the person said what one row is, in the language of the deck, else "76 rows"."""
    unit = (fact.params.get("row_unit") or {}).get("one" if count == "1" else "many")
    if not unit or foreign(unit, language):
        return phrase(language, "counted_rows", value=count)
    return phrase(language, "counted_units", value=count, units=unit)


def names_thing(text, name):
    """Does the text name this thing, in the singular or the plural, by its last word ("machine" of "ticket machine")?"""
    noun = re.escape(name.split()[-1])
    return bool(re.search(rf"(?<![A-Za-z]){noun}(?![A-Za-z])" if name.isascii() else noun, text, re.I))


def is_share(fact):
    """Is this a share of rows, or a difference between two of them?"""
    return fact.value.unit in ("%", "pp") and (fact.aggregation == "rate" or fact.params.get("scale") == "pp_difference")


def thing_not_counted(text, fact, language):
    """The things a text gives a share of although the rows are not these things, or "".

    One row is a repair job on a machine: 14.9% of the jobs says nothing about 14.9% of the machines, because one machine
    can stand in several rows. The machines may be named once the text says that the share is one of jobs."""
    unit = fact.params.get("row_unit") or {}
    if not unit.get("other") or not is_share(fact) or not any(names_thing(text, unit[key]) for key in ("other", "others")):
        return ""
    own = "|".join(re.escape(word) + r"(?:e?s)?" for word in unit["one"].split())
    noun = re.escape(unit["other"].split()[-1])
    counted = re.search(pack(language)["names"]["share_of"].replace("OWN", own).replace("OTHER", noun), text, re.I)
    return "" if counted else unit["others"]


def interval(fact, language, *, with_unit=True):
    """`with_unit=False`: for a place right behind the value, which has the unit already."""
    v = fact.value
    if v.ci_low is None:
        return ""
    decimals, unit = display(fact, language)
    return phrase(language, "interval", level=format_number(v.ci_level * 100, 0, "%"),
                  kind=pack(language)["intervals"][v.ci_kind],
                  low=format_number(v.ci_low + 0.0, decimals),
                  high=_amount(v.ci_high + 0.0, decimals, unit if with_unit else ""))


@cache
def _printed_interval(language):
    """What `interval` prints without its unit, alone or in brackets, with the mark that joins it to its number."""
    words = pack(language)
    kinds = "|".join(map(re.escape, words["intervals"].values()))
    form = re.escape(re.sub(r"\{(\w+)\}", r"<\1>", words["templates"]["interval"]))
    for name, pattern in dict(level=r"[\d.]+%", kind=f"(?:{kinds})", low=r"[-−]?[\d.,]*\d", high=r"[-−]?[\d.,]*\d").items():
        form = form.replace(re.escape(f"<{name}>"), pattern)
    return re.compile(rf"\s*(?:·\s*)?(?:\({form}\)|{form})")


def without_intervals(text, language):
    """The text as a guide for its length counts it: the bounds of an interval belong to the number they qualify and are no
    words of their own. A guide that counts them makes a slide keep an estimate and drop how sure it is."""
    return _printed_interval(language).sub("", text)


def signed_line(fact, language, question=None, *, measure_told=False):
    """The estimate with its sign and its interval in brackets, the unit once: "Hill changed by -6.8 per month (95% CI -7.0 to
    -6.7)". A verb that states a fall leaves the sign to the interval alone, and the two then seem to disagree.
    `measure_told`: the title names the measure of a trend already, so that the line says only whose trend it is."""
    bounds, kind = interval(fact, language, with_unit=False), wording_kind(fact)
    if not bounds:
        return ""
    key = "slope_signed" if kind == "correlation_slope" else "F08_signed_brief" if kind == "F08" and measure_told else ""
    if key:
        return _sentence(pack(language)["templates"][key], language, dict(_claim_words(fact, language, question, kind), interval=bounds))
    name, value, context = metric_parts(template(fact, language, question), fact, language, question)
    return phrase(language, "signed_estimate_in" if context else "signed_estimate", name=name, value=value, interval=bounds, context=context)


def with_interval(line, fact, language, question=None):
    """The line with the interval of its estimate in brackets. A line that has the interval stays as it is, and one that tells
    a fall by its size gives way to `signed_line`."""
    bounds = interval(fact, language, with_unit=False)
    if not bounds or bounds in line:
        return line
    # The digits alone are looked for: a model sentence can write the unit in another way ("27.9 percentage points").
    stated, plain = (ascii_minus(format_number(x + 0.0, display(fact, language)[0])) for x in (fact.value.number, abs(fact.value.number)))
    if not re.search(_printed(stated), line):
        if re.search(_printed(plain), line):
            return signed_line(fact, language, question)
        bounds = f"{ascii_minus(number(fact, language))}, {bounds}"           # "not clearly different from the goal" gives no number that the interval is of
    return f"{line[:-1]}, {bounds})" if line.endswith(")") else f"{line} ({bounds})"


def as_name(words):
    """The words of a question that name a measure, or "" when they are a piece of the question itself.

    "How many support tickets" names support tickets. "share of orders could the new plan save" is half a sentence, and
    no title, card or action can be built around it.
    """
    language = "ko" if re.search("[가-힣]", words or "") else "en"
    rule = pack(language)["names"]
    name = re.sub(rule["question_lead"], "", (words or "").strip(), flags=re.I).strip(" ?.,:;")
    return "" if re.search(rule["clause"], name, re.I) else name


def column_label(column, fact, question=None):
    """What a reader calls a column. The unit in a name ("Leak rate (kPa/min)", "leak_kPa") goes when the number of the
    fact prints one."""
    items = [item for kind in ("measures", "breakdowns") for item in getattr(question, kind, None) or ()]
    label = next((name for item in items if item.field == column and (name := as_name(item.evidence_span))), "")
    if fact.value.unit and fact.value.unit != "pp":
        label = name_and_unit(column, label)[0]
        found = re.fullmatch(r"(.*\S)\s*\(([^()]+)\)", label)
        return found[1] if found and found[2].replace(" per ", "/").casefold() == fact.value.unit.casefold() else label
    return label or column.replace("_", " ")


def label_for(fact, question=None):
    return _own_statistic(fact, column_label(fact.measure, fact, question)) if fact.measure else ""


def _pack_of(label):
    """The words of the language a label is written in: a Korean deck can hold the English name of a question."""
    return pack("ko" if re.search("[가-힣]", label) else "en")


def _own_statistic(fact, label):
    """The label with the statistic this number is, where the words of the question name another one: a difference of two means
    is not one in "median waiting time". A column whose own name says so ("median_income") keeps it."""
    words = _pack_of(label)
    kinds = words["names"]["statistic_words"]
    said = next((kind for kind, pattern in kinds.items() if re.search(pattern, label, re.I)), None)
    stated = fact.params.get("statistic") or ("mean" if re.search(rules()["of_means"], fact.definition) else fact.aggregation)
    if said in (None, stated) or stated not in kinds or re.search(kinds[said], fact.measure.replace("_", " "), re.I):
        return label
    return words["statistics"][stated].format(label=re.sub(kinds[said], "", label, flags=re.I).strip())


def _own_part(name, other):
    """What tells this name apart from the other one: "station dispatch" of "On time, station dispatch" and "On time,
    regional dispatch". The whole name when nothing but a number is left."""
    words, others = name.split(), [word.casefold() for word in other.split()]
    shared = 0
    while shared < min(len(words), len(others)) and words[shared].casefold() == others[shared]:
        shared += 1
    rest = " ".join(words[shared:])
    return rest if shared and re.search(r"[^\W\d_]", rest) else name


def compared_groups(fact):
    """(A, B) of a difference that was taken as A minus B, by the names of the data, or None when the fact does not say."""
    base = fact.params.get("baseline")
    if isinstance(base, str) and fact.focus:
        return fact.focus[0].value, base
    # The effects inside subgroups and their count name both groups in the definition only.
    found = re.search(r" for \S+, (.+) vs (.+?)(?:, where |, points the same way)", fact.definition)
    return found.groups() if found else None


def subtraction(fact, language):
    """"Four weeks minus Three weeks": which group was taken from which, so that the sign of a difference can be read."""
    groups = compared_groups(fact)
    return phrase(language, "minus", **{key: local_label(str(name).replace("_", " "), language)
                                        for key, name in zip(("other", "base"), groups)}) if groups else ""


def _unclear_by_period(fact):
    """Is this number clear when every row counts as a case, and no longer clear when every period counts as one?"""
    low, high = fact.params.get("period_fit_low"), fact.params.get("period_fit_high")
    return separated(fact) and None not in (low, high) and low <= 0 <= high


def row_level_only(fact):
    """Is this a trend that is clear by row only? A step at a date can be too: `wording_kind` tells it."""
    return claim_kind(fact) == "stretch_trend" and _unclear_by_period(fact)


def by_period(fact):
    """The same estimate with every period counted as one case, where that takes back what the rows alone show, else None. It is
    a result of its own, so that a slide which says "unclear by month" can print the interval this rests on and the number
    check can trace it. Its n is the number of periods."""
    if not _unclear_by_period(fact) or claim_kind(fact) not in ("stretch_trend", "stretch_jump"):
        return None
    p = {key: value for key, value in fact.params.items() if key not in ("period_fit_low", "period_fit_high", "p_value", "n_rows")}
    return fact.model_copy(deep=True, update={
        "id": f"{fact.id}.by_{p['per']}", "definition": f"{fact.definition}, with every {p['per']} counted as one case", "direction": None,
        "params": {**p, "rejects_null": False, "favorable": None, "standard_errors": "least squares on period values"},
        "value": fact.value.model_copy(update={"ci_low": fact.params["period_fit_low"], "ci_high": fact.params["period_fit_high"],
                                               "n": p.get("n_periods")}),
        "answers": [], "scores": {}, "checks": {"interval_excludes_zero": False}, "cross_checks": [], "limitations": []})


def counted_as(fact, language, *, period=False):
    """What counts as one case for an interval of this trend: "repair job" where the author named the rows, else "row", or the
    period ("month")."""
    if period:
        return pack(language)["period_cases"][fact.params["per"]]
    unit = (fact.params.get("row_unit") or {}).get("one")
    return unit if unit and not foreign(unit, language) else pack(language)["period_cases"]["row"]


def stretch_limit(fact, language, question=None):
    """The limit of a trend that depends on how the cases are counted, with the trend it is about."""
    return _sentence(pack(language)["templates"]["stretch_limit"], language, _claim_words(fact, language, question, claim_kind(fact)))


def _from_to(before, after, decimals, unit, language):
    """"10% to 80%", "1,200 to 900 USD": the two values of a change, without decimals where neither needs them."""
    places = 0 if all(float(f"{v:.{decimals}f}").is_integer() for v in (before, after)) else decimals
    return phrase(language, "from_to", first=format_number(before, places, "%" if unit == "%" else ""), last=_amount(after, places, unit))


def _subgroups(fact, param, language):
    """The subgroups a count lists ("district = East") as a reader names them: "East, Card reader and Power". A value that two
    columns share ("Yes") is told with its column."""
    names, labels = [], {label for key in ("agreeing", "exceptions", "uncertain") for label in fact.params.get(key) or ()}
    levels = [label.partition(" = ")[2] for label in labels]
    for label in dict.fromkeys(fact.params.get(param) or ()):
        if param == "exceptions" and label in (fact.params.get("uncertain") or ()):
            continue                            # an interval that includes no difference shows no opposite direction
        field, _, value = label.partition(" = ")
        name = (value or field).replace("_", " ")
        alone = re.search(r"[^\W\d_]", name) and levels.count(value) < 2
        names.append(local_label(name, language) if alone else f"{local_label(field.replace('_', ' '), language)} {name}")
    return listed(names, language)


def listed(names, language):
    if len(names) < 2 or language == "ko":
        return ", ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def leading_categories(fact, language):
    """The categories that hold a concentration, largest first, as a reader calls them. A name that is only a number says
    which column it is from ("store 12")."""
    if fact.type != "F05":
        return []
    names = [_category_name(fact.breakdown, name, language) for name in fact.params.get("categories") or ()]
    return [_with_role(name, fact) for name in names[:1]] + names[1:]       # "출발 거점 서울, 광주": one column for all of them


def _with_role(name, fact):
    """"출발 거점 광주" where the same name stands in another column too, as a place that goods leave and reach."""
    role = fact.params.get("role_label")
    return f"{role} {name}" if role and role.casefold() not in name.casefold() else name


def _category_name(column, value, language):
    name = str(value).replace("_", " ")
    return local_label(f"{(column or '').replace('_', ' ')} {name}".strip() if name.isnumeric() else name, language)


def group_and_part(fact, language):
    """{group, part} of a share taken within one group ("Printer" of "North"), else {}. Its whole is the group, not all rows."""
    if fact.type != "F04" or not fact.subspace or not fact.focus:
        return {}
    return {key: _category_name(of.field, of.value, language) for key, of in (("group", fact.subspace[0]), ("part", fact.focus[0]))}


def _nameless_whole(fact, label, language):
    """Would "of {label}" name no whole: a raw column name in a Korean sentence, or the counted id column ("of order id")?"""
    column = fact.measure or ""
    if foreign(label, language) or fact.aggregation == "count" and label == column.replace("_", " "):
        return True
    # "61.4% of actual": the bare name of a column such as actual_usd, which nobody has given the reader.
    return column.isascii() and column.isidentifier() and wording_kind(fact) == "F04_sum" and label in (
        column.replace("_", " "), name_and_unit(column)[0])


def fact_context(fact, language):
    """Numeric labels are valid only as complete phrases bound to this estimate."""
    p = fact.params
    words = pack(language)
    context = {f"leader_{place}": name for place, name in enumerate(leading_categories(fact, language), 1)}
    context.update(group_and_part(fact, language))
    grain = p.get("grain") or next(iter(re.findall(r" from that (\w+) on\b", fact.definition)), None)
    if grain and isinstance(p.get("periods"), int):
        n = p["periods"]
        unit = words["grains"].get(grain, words["templates"]["default_per"])
        context["horizon"] = f"{n} {unit}" + ("s" if n != 1 else "") if language == "en" else f"{n}{unit}"
    if grain and p.get("at"):
        context["at"] = p["at"][:7] if grain == "month" else p["at"]
        context["grain"] = words["frequency"].get(grain, words["templates"]["default_per"])
    if fact.subspace and "interaction_p" in p and p.get("scale"):
        field = fact.subspace[0]
        name = field.value.replace("_", " ")
        if name.isnumeric() or p.get("shared_name"):
            name = field.field.replace("_", " ") + " " + name
        context["segment"] = local_label(name, language)
    # The names a pair or a move was declared with ("Month 6", "Grade 1"), and the column the number was computed from.
    if p.get("origin") and p.get("destination"):
        context.update(move=f"{p['origin']} → {p['destination']}", origin=str(p["origin"]), destination=str(p["destination"]))
    if p.get("pair_label"):
        context.update(pair=str(p["pair_label"]), pair_from=str(p.get("pair_from") or ""))
        context.update(pair_name=name_and_unit(str(p["pair_label"]), str(p["pair_label"]))[0], base_short=_own_part(
            str(p.get("baseline_name") or p.get("pair_from") or ""), str(p.get("declared_name") or fact.measure or "").replace("_", " ")))
    if p.get("of_units"):                       # "8 teams": what a count of units is a count out of
        noun = p.get("units") or ""
        context["base"] = local_label(str(p.get("baseline") or ""), language)
        names = p.get("names") or ()                # so few are told by name: a count of one only raises the question who it is
        context["who"] = phrase(language, "units_who", names=listed(names, language)) if 0 < len(names) <= 3 else ""
        context["whole"] = phrase(language, "units_whole", n=format_number(p["of_units"], 0),
                                  units=noun if noun and not foreign(noun, language) else phrase(language, "units"))
    if p.get("first_period") and p.get("last_period"):
        context.update(first=p["first_period"], last=p["last_period"])
        context["stretch"] = (p["first_period"] if p["first_period"] == p["last_period"] else
                              phrase(language, "stretch_label", first=p["first_period"], last=p["last_period"]))
    if claim_kind(fact) == "change" and "first_value" in p:
        for key, end in (("was", "first_value"), ("now", "last_value")):          # printed as the facts of the two periods are
            level = FactValue(number=p[end], unit=p["level_unit"], display_decimals=p["level_decimals"])
            context[key] = number(fact.model_copy(update={"type": "F01", "value": level}), language)
    if p.get("span_from") and p.get("span_to"):
        context["span"] = phrase(language, "stretch_label", first=p["span_from"], last=p["span_to"])
    if fact.type == "F16":                      # the two stretches a share is compared between, "2025-01\nto 2025-06" on the axis
        for key in ("first_window", "last_window"):
            if ends := re.split(r"\s*\n\s*to\s+", str(p.get(key) or "")) if p.get(key) else []:
                context[key] = ends[0] if len(ends) < 2 else phrase(language, "stretch_label", first=ends[0], last=ends[1])
    if p.get("at") and not grain:
        context["at"] = str(p["at"])
    if minus := subtraction(fact, language) if fact.type in ("F02", "F18") else "":
        context["minus"] = minus
    if claim_kind(fact) == "subgroup_count":
        context.update({key: named for key, param in (("against", "exceptions"), ("unclear", "uncertain"), ("clear", "agreeing"))
                        if (named := _subgroups(fact, param, language))})
    if claim_kind(fact) == "adjusted_tests":
        context.update({key: named for key, named in tested_columns(fact, language).items() if named})
    if isinstance(p.get("x"), str):
        context["x_name"] = p["x"].replace("_", " ")
        context["x_label"] = str(p.get("x_label") or context["x_name"])
    if claim_kind(fact) == "goal_gap":
        side = "limit_label" if p.get("goal_side") == "at_most" else "goal_label"
        context["goal"] = phrase(language, side, goal=f"{p['goal']:g}%")
        group = next((local_label(part.value.replace("_", " "), language) for part in fact.focus), "")
        context["achieved"] = phrase(language, "goal_actual" if group else "goal_actual_alone", subject=group,
                                     actual=format_number(p["rate_pct"], fact.value.display_decimals, "%"))
    if p.get("share_before") is not None:       # a change between two periods, split: the share a category had and has
        context["share_ends"] = _from_to(p["share_before"], p["share_after"], 1, "%", language)
    if "value_unit" in p and p.get("before") is not None and p.get("after") is not None:
        context["ends"] = _from_to(p["before"], p["after"], fact.value.display_decimals, p["value_unit"], language)
    if fact.measure:
        context["column"] = fact.measure.replace("_", " ")
    if p.get("declared_name"):                  # what the person calls the column ("Finished within 24 hours")
        context["declared"] = p["declared_name"]
    # The category a number is about and the one it is compared with keep the digits of their names ("Site 12").
    for key, name in (("category", next((part.value for part in fact.focus), p.get("category"))), ("compared", p.get("baseline"))):
        if isinstance(name, str):
            context[key] = name.replace("_", " ")
    return context


def context_labels(fact, language):
    """The names of this fact that hold digits, longest first. A name that is only a number could stand for any number,
    so it does not count, except the period a change starts from ("2025-07") and the two values it lies between."""
    names = {str(label).replace("_", " ") for key, label in fact_context(fact, language).items()
             if key != "grain" and (key in ("at", "first", "last", "span", "first_window", "last_window", "was", "now")
                                    or re.search(r"[^\d\s.,%+-]", str(label)))}
    return sorted((name for name in names if re.search(r"\d", name)), key=lambda name: (-len(name), name))


def without_context(text, fact, language):
    """The text as the number check reads it: without the digits of the fact's own names, and with the sign of a fall
    that the verb states instead of the number."""
    for label in context_labels(fact, language):
        text = re.sub(r"(?<![\d.])" + re.escape(label) + r"(?![\d.])", " ", text, count=1, flags=re.I)
    return _signed(text, fact, language)


def claim_kind(fact):
    kind = match_rule("definitions", fact.definition)
    if fact.subspace and "interaction_p" in fact.params and fact.params.get("scale"):
        return "subgroup_ratio" if fact.params["scale"] == "hazard_ratio" else "subgroup_gap"
    if kind == "logrank" and "rejects_null" in fact.params:
        return "separated" if fact.params["rejects_null"] else "uncertain_separation"
    if kind == "gross" and fact.params.get("net_gap"):
        return "gross_above" if fact.params["net_gap"] > 0 else "gross_below"
    if kind == "error" and "folds" in fact.params:
        return "rolling_error"
    return kind or fact.type


def separated(fact):
    """Is this number told apart from no effect?"""
    return _separated(fact)


def _separated(fact):
    """Is this difference told apart from none? The verdict corrected for several tests counts before the interval."""
    if isinstance(fact.params.get("rejects_null"), bool):
        return fact.params["rejects_null"]
    v = fact.value
    return v.ci_low is None or not v.ci_low <= 0 <= v.ci_high


def wording_kind(fact):
    """The kind of claim, told apart further where the same kind of number needs other words: a share of the gross
    overruns, the share of a single leading category, a trend of the gap to a plan, an uncertain subgroup count."""
    kind = claim_kind(fact)
    if kind == "F01" and fact.focus and fact.measure:
        kind = ("F01_count" if fact.aggregation == "count" and not fact.value.unit else
                "F01_statistic" if fact.params.get("statistic") else "F01_group")
    elif kind == "F12" and fact.params.get("both_ways"):
        kind = "F12_both_ways"
    elif kind == "F06" and fact.params.get("rank") not in (None, 1):
        kind = "F06_other"                      # only the first of a ranking leads it
    elif kind == "F06" and fact.aggregation == "count" and not fact.value.unit:
        kind = "F06_count"
    elif kind in ("pair_difference", "stretch_trend", "stretch_jump", "correlation") and not _separated(fact):
        kind += "_uncertain"
    elif kind in ("stretch_trend", "stretch_jump") and _unclear_by_period(fact):
        kind += "_rows"
    elif kind == "subgroup_gap" and not _separated(fact):
        kind = "subgroup_gap_unclear"
    elif kind == "goal_gap" and not _separated(fact):
        kind = "goal_gap_unclear"
    elif kind == "pair_change" and _measures_pair(fact):
        kind = "pair_change_named"
    elif kind == "mix_part" and fact.params.get("category"):        # of two categories one says it all, of more it is one of them
        kind += "_two" if fact.params.get("categories_seen") == 2 else "_several"
    elif kind == "within_part" and fact.params.get("inside") in ("rose", "fell"):
        kind += "_" + fact.params["inside"]
    elif kind == "category_change" and fact.params.get("largest"):
        kind += "_most"
    if kind == "F04" and fact.aggregation == "sum" and fact.measure and not match_rule("gross_sides", fact.definition) and not group_and_part(fact, "en"):
        kind = "F04_sum"                        # a share of an amount says what it is a share of
    elif kind in ("F04", "F05"):
        side = match_rule("gross_sides", fact.definition)
        kind += (f"_gross_{side}" if side else "_within" if group_and_part(fact, "en") else "") + ("_one" if kind == "F05" and fact.params.get("k") == 1 else "")
    elif kind == "F08" and re.search(rules()["gap_series"], fact.definition):
        kind = "F08_gap"
    elif kind == "F08" and not _separated(fact):
        kind = "F08_uncertain"                  # the interval of the slope includes no change
    elif kind == "subgroup_count":
        # Some point the other way, some have an interval that includes no difference: a bare count hides both.
        against, unclear = (_subgroups(fact, param, "en") for param in ("exceptions", "uncertain"))
        clear, p = _subgroups(fact, "agreeing", "en"), fact.params
        few = clear and not against and len(p["agreeing"]) < len(p.get("uncertain") or ())
        kind += ("_few" if few else "_mixed" if against and unclear else "_against" if against else
                 "_split" if clear and unclear else "_unclear" if unclear else "_clear" if clear else "")
    elif kind == "adjusted_tests":              # a count of tests tells nobody whether the groups differ, and by what
        kind += "_none" if not fact.value.number else "_all" if fact.value.number == len(fact.params["adjusted_interaction_p"]) else ""
    return kind


def _measures_pair(fact):
    """Is the pair named after what both columns measure ("Finished within 24 hours"), and not after a moment ("Month 6")?"""
    name = name_and_unit(str(fact.params.get("pair_label") or ""), str(fact.params.get("pair_label") or ""))[0]
    return bool(name) and str(fact.params.get("declared_name") or "").casefold().startswith(name.casefold())


def plan_name(fact, language):
    """What the gap of this fact is measured from: a budget, a target or a plan."""
    return pack(language)["plan_names"][match_rule("plan_names", fact.definition) or "plan"]


def possessive(name):
    return name + ("'" if name.endswith("s") else "'s")


def _says_statistic(label):
    names = _pack_of(label)["names"]
    return any(re.search(pattern, label, re.I) for pattern in (names["self_described"], *names["statistic_words"].values()))


def named_statistic(fact, label, language):
    """The label with the statistic its number is ("total waiting time"), where the deck marked that a reader has to be told
    (story/deck.py `_state_quantities`). A label that says so itself stays as it is."""
    form = pack(language)["statistics"].get(fact.params.get("statistic"))
    if form is None or _says_statistic(label):
        return label
    if language == "en" and label[1:2].islower():
        label = label[:1].lower() + label[1:]
    return form.format(label=label)


def slope_period(fact):
    """The period a trend is counted per ("month"): stated by the analysis, else read from the definition it gave, or None."""
    found = re.search(r"\bper (day|week|month|quarter|year)\b", fact.definition) if fact.type == "F08" else None
    return fact.params.get("per") or (found[1] if found else None)


def _names_metric(fact, args, language):
    """Can a sentence about a category say which measure changed? Not by a raw column name, and not twice."""
    about, label, column = fact.subspace or fact.focus, args["label"], fact.measure or ""
    raw = foreign(label, language) or "_" in column and label in (column.replace("_", " "), name_and_unit(column)[0])
    return bool(about and about[0].field != "metric" and label and not raw) and label.casefold() not in args["subject"].casefold()


def _whole_trend(fact, label, language, question):
    """"Deliveries across every site": whose trend it is where the question asks by category and this one is of all of them
    together, or "". A filter on that column leaves only some of the categories, and then nothing is claimed of all."""
    if question is None or fact.type != "F08" or fact.focus or fact.subspace or re.search(rules()["gap_series"], fact.definition):
        return ""
    kept = {part.field for part in getattr(question, "filters", None) or ()}
    split = next((item.field for item in getattr(question, "breakdowns", None) or () if item.field != fact.measure), None)
    if split is None or split in kept:
        return ""
    field = local_label(column_label(split, fact, question), language)
    if language == "en":
        field = field[:1].lower() + field[1:] if field[1:2].islower() else field
        label = label[:1].lower() + label[1:] if label[1:2].islower() else label
    return phrase(language, "whole_trend_plain" if foreign(field, language) else "whole_trend", label=label, field=field)


def tested_columns(fact, language):
    """{"varies": the columns by which a difference clearly varies, "alike": the others that were tested}. The number of the
    fact says how many tests held after the correction: those with the smallest p-values."""
    tested, held = fact.params["adjusted_interaction_p"], int(fact.value.number)
    names = [local_label(column.replace("_", " "), language) for column in sorted(tested, key=tested.get)]
    return {"varies": listed(names[:held], language), "alike": listed(names[held:], language)}


def _claim_words(fact, language, question, kind):
    """The words the placeholders of a template or of a card stand for."""
    words = pack(language)["templates"]
    measure = (fact.measure or words["value"]).replace("_", " ")
    label = named_statistic(fact, local_label(label_for(fact, question) or measure, language), language)
    focus = fact.subspace or fact.focus
    subject = local_label(focus[0].value.replace("_", " "), language) if focus else (
        _whole_trend(fact, label, language, question) or label)
    if focus and not fact.subspace:
        subject = _with_role(subject, fact)
    pair = fact.params.get("paired_measurement")
    paired = local_label(column_label(pair, fact, question), language) if isinstance(pair, str) else ""
    model = fact.params.get("model") if kind == "error" else fact.params.get("baseline")
    model = pack(language)["models"].get(str(model), pack(language)["models"]["model"])
    if kind == "error" and fact.params.get("model") in ("naive", "seasonal_naive"):
        model = phrase(language, "baseline_name", model=model)
    context = fact_context(fact, language)
    if "x_name" in context:                     # two names in one sentence: without the units that belong to an axis title
        label = name_and_unit(fact.measure or "", label)[0]
        context["x_name"] = local_label(name_and_unit(fact.params["x"], context["x_label"] if question else context["x_name"])[0], language)
        context["x_name"] = context["x_name"][:1].lower() + context["x_name"][1:]
        step, unit = slope_step(fact, language)
        if step == "counted":
            context["x_name"] = context["x_name"].removesuffix(f"({unit})").rstrip()
        for key, form in (("x_step", f"step_{step}"), ("x_more", f"step_more_{step}")):
            context[key] = phrase(language, form, unit=unit, x_name=context["x_name"]) if form in words else ""
    per = slope_period(fact)
    leaders =leading_categories(fact, language)
    field = fact.definition.partition(" ")[2].partition(" over ")[0].replace("_", " ")
    unit = (fact.params.get("row_unit") or {}).get("many")
    split = local_label(column_label(fact.breakdown, fact, question), language) if fact.breakdown else ""
    return dict({"minus": words["default_minus"], **context}, model=model, leaders=listed(leaders, language), lead=next(iter(leaders), ""),
                split=split, rows=unit if unit and not foreign(unit, language) else words["every_row"],
                quantity="" if fact.value.unit else local_label(measure, language),
                series=fact.params.get("series"), subject=subject, measure=measure, label=label,
                value=number(fact, language), size=size(fact, language), paired=paired, plan=plan_name(fact, language),
                field=label if field == measure else field,
                index=fact.definition.partition(" ")[0],
                base=local_label(str(fact.params.get("baseline") or words["default_base"]), language),
                per=per or words["default_per"], every=pack(language).get("every", {}).get(per, words.get("default_every", "")))


def _sentence(form, language, args):
    text = " ".join(fill(form, language, **args).split())
    return text[:1].upper() + text[1:]


def _described(fact, language, args):
    """What the number is, from the definition the analysis gave it, with the reader's name for the column.

    For a number the wording file has no sentence for. A definition is an English phrase, so a Korean deck has none.
    """
    if language != "en":
        return ""
    name = re.sub(r"\s+over all rows analysed$", "", fact.definition)
    name = re.sub(r"\bwhere (?=\w+ = )", "for ", name)
    name = re.sub(r"\b\w+ = (?=\D)", "", name)                     # "region = East" is East
    if fact.measure:
        if _says_statistic(args["label"]):          # "Change in median wait_minutes" with "median waiting time"
            name = re.sub(rf"\b(?:mean|median|lowest|highest) (?={re.escape(fact.measure)})", "", name)
        name = name.replace(fact.measure, args["label"])
    return name.replace("_", " ")


def _unsupported(text, fact, language, args):
    """Does the text hold a digit besides those of the fact's value and names? A category or field can contain one."""
    return bool(re.search(r"\d", without_context(text, fact, language).replace(ascii_minus(args["value"]), "", 1)))


def form_for(name, label, language):
    """The wording for a label that already says what it measures: "The repeat rate was", not "The repeat rate share was"."""
    words = pack(language)
    named = "described_label" if name.startswith("summary_") else name + "_named"
    return named if named in words["templates"] and re.search(words["names"]["self_described"], label, re.I) else name


def template(fact, language, question=None, *, key=None, suffix=""):
    """The engine's own sentence for this fact. `suffix` is what the caller adds behind it, so that both fit a title."""
    words = pack(language)["templates"]
    kind = key or wording_kind(fact)
    name = f"{kind}_{fact.direction}" if f"{kind}_{fact.direction}" in words else kind
    # A long name can push a claim past the title limits, and a name in the reader's words can hold a digit nothing
    # supports. Then the column's own name takes its place, before any wording that says less.
    options = [_claim_words(fact, language, question, kind)]
    if question:
        options.append(_claim_words(fact, language, None, kind))
    forms = [form for end in ("", "_brief", "_short", "_unnamed") if (form := words.get(name + end))]
    if fact.type == "F05" and not leading_categories(fact, language):
        forms = forms[-1:]                      # the analysis did not say which categories they are
    if len(forms) > 1 and name in pack(language)["names"].get("own_language", ()) and foreign(options[0]["label"], language):
        forms = forms[1:]                       # a raw column name cannot be the topic of a Korean sentence
    named = words.get(name + "_of")             # the trend of a category, with the measure that changed
    for form in (*([named] if named else []), *forms, "described", "fallback"):
        for args in options:
            if form == named and not _names_metric(fact, args, language) or "{was}" in form and "was" not in args:
                continue
            if (fact.type == "F05" or kind == "F04_sum") and "{label}" in form and _nameless_whole(fact, args["label"], language):
                continue
            if kind == "F04_within" and "{label}" in form and (fact.aggregation == "count" or foreign(args["label"], language)):
                continue                        # the counts in brackets behind the sentence name what was counted
            if form == "described":
                if not (described := _described(fact, language, args)):
                    continue
                text = _sentence(words[form], language, dict(args, name=described))
            elif form == "fallback":
                text = _sentence(words[form], language, args)
            else:
                text = _sentence(words[form_for(name, args["label"], language)] if form == words.get(name) else form,
                                 language, args)
            if not (_unsupported(text, fact, language, args) or title_errors(text + suffix, language)
                    or direction_errors(text, fact, language)):
                return text
    return ascii_minus(words["short"].format(value=options[0]["value"]))


def _card(fact, language, question):
    """(name, context) the wording file gives the card of this kind of claim, or None."""
    cards, kind = pack(language)["cards"], wording_kind(fact)
    percent = ("_pct", "") if fact.value.unit == "%" else ("",)
    form = next((cards[key] for base in (f"{kind}_{fact.aggregation}", f"{kind}_{fact.direction}", kind) for end in percent
                 if (key := base + end) in cards), None)
    if form is None:
        return None
    args = _claim_words(fact, language, question, kind)
    nameless = not _names_metric(fact, args, language) if fact.type in ("F08", "F16") else _nameless_whole(fact, args["label"], language)
    whole = "context_brief" if "context_brief" in form and nameless else "context"
    context = " ".join(fill(form[whole], language, **args).split())
    names = [form[key] for key in ("name", "name_short", "name_unnamed") if key in form]
    if fact.type == "F05" and not leading_categories(fact, language):
        names = names[-1:]
    for name in names:
        name = _sentence(name, language, args)
        text = f"{name} {context}"
        # A list of categories longer than a title would push the other cards off the slide.
        if not (_unsupported(text, fact, language, dict(args, value="")) or direction_errors(text, fact, language)
                or len(names) > 1 and _title_faults(name, language)):
            break
    else:
        return None
    if _unspecified_currency(fact):
        context = f"{context} {phrase(language, 'currency_unknown')}".strip()
    return name, context


def _without_particle(name, language):
    """A Korean name ends on its noun: "전체 비중이" is "전체 비중". A particle agrees with the noun before it, and a noun
    such as "차이" only looks as if it had one."""
    rule = pack(language).get("particles")
    found = re.fullmatch(r"(.*\S)([을를이가의])", name) if rule else None
    if not found or name.endswith(tuple(rule["not_particles"])):
        return name
    noun, last = found.groups()
    return noun if last == "의" or particle(noun, last, language) == last else name


def _is_loose(name, language):
    """Is this the start of a sentence that needs its number to be complete ("The new plan could save", "In the test")?"""
    rule = pack(language)["names"]
    return bool(re.search(rule["loose_end"], name, re.I) or re.search(rule["loose_start"], name, re.I))


def metric_parts(claim, fact, language, question=None):
    """(name, value, context) of a metric card.

    The name is a noun phrase, never the start of a sentence: "Budget overrun", not "Costs exceeded plan by". Common kinds
    of claims have their own in the wording file. Any other claim is split around its number: "The mean gap was 1.9 pp"
    gives "Mean gap". A card always names its metric and what it is compared with.
    """
    patterns = config.load_text(language)["metric_patterns"]
    value = number(fact, language)
    measure = local_label(label_for(fact, question), language)
    focus = fact.subspace or fact.focus
    subject = local_label(focus[0].value.replace("_", " "), language) if focus else measure
    found = re.search(_printed(value), claim) or re.search(_printed(size(fact, language)), claim)
    counts = share_counts(fact) or ()
    if found and re.search(r"\d", re.sub("|".join(_printed(format_number(n, 0)) for n in counts) or r"(?!)", "",
                                         without_context(claim[:found.start()] + claim[found.end():], fact, language))):
        # The sentence states other numbers too. A card holds one, so it takes the wording of its own fact alone.
        claim = template(fact, language, question)
        found = re.search(_printed(value), claim) or re.search(_printed(size(fact, language)), claim)
    if not found or claim.startswith(phrase(language, "short", value=value)):
        # The short wording names no metric, so the measure does.
        name, context = measure or claim, ""
    else:
        name, context = claim[:found.start()].strip(), claim[found.end():]
        # Letters set directly after the number are its counter ("10개"), less the ending of the sentence.
        attached = re.match(r"[^\s(]*", context).group()
        # "17.0건씩" is an amount for each period, which the card says in words of its own.
        value += re.sub(patterns["value_tail"], "", attached.removeprefix(pack(language).get("counters", {}).get("each", "")))
        context = re.sub(patterns["context_tail"], "", context[len(attached):].strip()).strip()
        name = _without_particle(re.sub(patterns["name_tail"], "", name), language)
        name = re.sub(patterns["name_lead"], "", name).strip()
        if re.fullmatch(r"\([^()]*\)", context):
            context = context[1:-1]
        if name.count("(") > name.count(")"):
            name = name.replace("(", "· ")
        if not name and context and not _is_loose(context, language):
            name, context = context, ""             # "540 visits ended early" names what was counted after the number
        elif not name or _is_loose(name, language):
            # The measure and the category name the number. What follows it in the sentence still says what it is of.
            name = " · ".join(dict.fromkeys(part for part in (subject if focus else "", measure) if part)) or name
    card = _card(fact, language, question)
    if card:
        plus = "+" if claim_kind(fact) in rules()["signed_cards"] and (fact.value.number or 0) > 0 else ""
        return card[0], plus + value, card[1]
    if name.casefold() == subject.casefold():
        # Only the entity is named so far: add what was measured, and how it was summarized.
        summarized = config.load_text(language)["aggregations"].get(fact.aggregation) if fact.type == "F01" else None
        extra = [part for part in (measure if measure.casefold() != name.casefold() else "", summarized) if part]
        name = " · ".join([name, *extra])
    return name[:1].upper() + name[1:], value, context


def is_generic(claim, fact, language):
    """Did no wording fit this fact, so that the claim only repeats the number or a column name?"""
    words, value = pack(language)["templates"], number(fact, language)
    measure = (fact.measure or words["value"]).replace("_", " ")
    if claim.casefold().startswith((words["short"].format(value=value).casefold(),
                                    words["fallback"].format(measure=measure, value=value).casefold())):
        return True
    kind = wording_kind(fact)
    lead = fact.definition.partition(fact.measure or " ")[0].strip().casefold()
    return not {kind, f"{kind}_{fact.direction}"} & words.keys() and bool(lead) and claim.casefold().startswith(lead)


def direction_errors(text, fact, language):
    if not fact.direction:
        return []
    expected = {"higher": "increase", "lower": "decrease"}.get(fact.direction, fact.direction)
    text = _without_names(text, _names(fact))           # a group called "Only shrank" says nothing about this number
    if claim_kind(fact) in ("hazard", "hazard_change"):
        text = re.sub(r"\bshorter\b", " ", text, flags=re.I)          # the time until the event is, where its hazard is higher
    return [f"{m.group()} contradicts {fact.direction}" for direction, pattern in pack(language)["direction"].items()
            if direction != expected and (m := re.search(pattern, text, re.I))]


def is_statement(text, language):
    """Does the text say something, or is it only a label ("Sales by group")? Titles have to say something.

    Any finite verb counts. The wording file describes them by their form and their place in the sentence, because no
    list of verbs is ever complete. "Pairs that differ: 3" is a label with a number behind it.
    """
    patterns = pack(language)
    text = re.sub(r"\s*\([^()]*\)$", "", text.strip())            # what stands in brackets adds to a statement
    if text.endswith(("?", "!")) or re.search(patterns["label"], text, re.I):
        return False
    return any(re.search(p, text, re.I)
               for p in [patterns["verbs"], *patterns["statements"], *patterns["direction"].values()])


def tidy(text, language):
    """A sentence as a title: one line, without the quotes and the final period a model may put around it."""
    text = " ".join(text.split()).strip("\"'“”‘’` ") if text.count('"') != 1 else " ".join(text.split())
    if re.search(pack(language)["abbreviations"], text, re.I):
        return text
    return re.sub(r"(?<!\.)[.。]$", "", text).rstrip()


def formal_ending(text, language):
    """A model may end a sentence plainly ("많았다", "늘어난다"), and the engine's own sentences end formally ("많았습니다"). One deck
    keeps one style, so a plain ending takes the form of the wording file. An ending on a noun stays as it is."""
    rule = pack(language).get("formal_ending")
    if not rule or not re.search(rule["plain"], text) or re.search(rule["not_plain"], text):
        return text
    if re.search(rule["closed_verb"], text) and (ord(text[-3]) - ord("가")) % 28:       # 먹는다 -> 먹습니다
        return text[:-2] + rule["after_final"]
    stem, final = text[:-1], (ord(text[-2]) - ord("가")) % 28           # 0 none, 4 ㄴ, 8 ㄹ, 17 ㅂ (Unicode finals)
    if final in (0, 4, 8):                                              # 이다, 늘어난다, 길다 -> 입니다, 늘어납니다, 깁니다
        return stem[:-1] + chr(ord(stem[-1]) - final + 17) + rule["after_open"]
    return stem + rule["after_final"]


def _title_faults(text, language):
    """Errors in the form of a title, whatever it says."""
    limits = config.load_limits()["title"]
    errors = []
    inner = re.sub(pack(language)["abbreviations"].replace("$", r"(?=\s)"), " ", text, flags=re.I)
    ends = text.endswith(".") and not re.search(pack(language)["abbreviations"], text, re.I)
    if not text.strip() or ends or "\n" in text or re.search(r"[.!?]\s", inner):
        errors.append("expected one title without a final period")
    if len(text.split()) > limits["max_words"].get(language, float("inf")):
        errors.append("title exceeds max_words")
    # max_chars is what the model is asked to aim for. Whether a title is too long is decided by the lines it takes on
    # the slide, below: Korean mixed with Latin names and numbers is narrower than its count of characters says.
    element = TextElement(id="title", role="title", box=config.slot("evidence", "title"), text=text,
                          font_size_pt=config.font_size("title"), bold=True, color=config.color("text_primary"))
    fit = fit_text(element, tuple(config.fonts_for(language)), "default", "", **line_breaks(language))
    if not fit.fits or len(fit.lines) > limits["max_lines"]:
        errors.append("title exceeds line limit")
    return errors


def title_errors(text, language, *, claim=True):
    errors = _title_faults(text, language)
    if claim and not is_statement(text.removesuffix(" " + phrase(language, "currency_unknown")), language):
        errors.append(NOT_A_CLAIM)
    return errors


def _naming_errors(text, fact, language):
    """Rules for a translated deck. A category keeps one name on every slide, the one the charts and the templates show,
    and a rank is told by its value ("가장 높습니다"), not as "순위 11,730,951 USD를 차지"."""
    rule = pack(language).get("model_wording")
    if not rule:
        return []
    errors = ["the rank is worded as an amount"] if re.search(rule["awkward_rank"], text) else []
    focus = fact.subspace or fact.focus
    if focus and focus[0].field != "metric":            # a model statistic is a description, not a name
        label = local_label(focus[0].value.replace("_", " "), language)
        if label.casefold() not in text.casefold():
            errors.append(f"call the category {label!r}, as on the other slides")
    return errors


def rank_errors(raw, facts, language):
    """Amounts told as places and places the data does not give, in a model sentence whose numbers are still markers.

    An amount is no place, whatever stands between the two ("rank: {fact:x}", "순위({fact:x})"), unless the number is a rank
    itself. A category that is first is not the second or the lowest, and one that is not first does not lead."""
    rule, errors = pack(language)["rank_wording"], []
    for fact in facts:
        marker = re.escape("{fact:" + fact.id + "}")
        if not re.search(r"\brank", fact.definition.partition(" (rank ")[0], re.I) and re.search(
                rule["labels_value"].replace("VALUE", marker), raw, re.I):
            errors.append("the rank is worded as an amount")
    place, of = (facts[0].params.get(key) for key in ("rank", "of"))
    if facts[0].type not in ("F04", "F06") or not isinstance(place, int) or not isinstance(of, int):
        return errors                               # the other kinds rank by something else than their own number
    text = _without_names(MARKER.sub(" ", raw), [name for fact in facts for name in _names(fact)])
    later = re.search(rule["later"], text, re.I)
    wrong = (later if place == 1 else None if later else re.search(rule["first"], text, re.I)) or (
        re.search(rule["last"], text, re.I) if place != of else None)
    if wrong:
        errors.append(f"{wrong.group()!r} contradicts place {place} of {of}")
    return errors


def _names(fact, question=None):
    """Every name the data gives to what this fact is about: columns, categories, pairs, and the reader's own words."""
    p = fact.params
    names = [fact.measure, fact.breakdown, *(text for part in [*fact.focus, *fact.subspace] for text in (part.field, part.value)),
             *(p.get(key) for key in ("category", "baseline", "comparison", "paired_measurement", "pair_label", "pair_from", "origin",
                                      "destination"))]
    names += p.get("categories") or () if fact.type == "F05" else ()
    names += [as_name(measure.evidence_span) for measure in (question.measures if question else ()) if measure.field == fact.measure]
    return [name.replace("_", " ") for name in names if isinstance(name, str) and name]


def _without_names(text, names):
    """The text without the names of the data, also hyphenated ("only-shrank shops").

    A name of one word only counts as written in the data and with a capital: "Down" can be a category, "went down" is
    a verb whatever the categories are called.
    """
    for name in sorted(set(names), key=len, reverse=True):
        words = name.split()
        if len(words) == 1 and name == name.lower() and name.isascii():
            continue
        pattern = r"(?<![A-Za-z0-9])" + r"[\s-]+".join(map(re.escape, words)) + r"(?![A-Za-z0-9])"
        text = re.sub(pattern, " ", text, flags=re.I if len(words) > 1 else 0)
    return text


def causal_wording(text, fact, language, question=None):
    """The words of the text that claim a cause, or "". A name of the data claims none.

    A column called "effect_size" or a category called "Impact test" may be named. "The effect of ads on sales" still
    claims a cause, whatever the columns are called.
    """
    wording, names = pack(language), _names(fact, question)
    text = _without_names(text, [name for name in names if len(name.split()) > 1])
    if relation := re.search(wording["causal_relation"], text, re.I):
        return relation.group()
    for found in re.finditer(wording["causal"], text, re.I):
        word = found.group().casefold()
        named = re.fullmatch(wording["causal_nouns"], word) and any(word.removesuffix("s") in name.casefold() for name in names)
        if not named:
            return found.group()
    return ""


FALLING = "lower|shorter|fewer|below"       # a comparison right after its size: "2.8 pp lower"
FELL = "down|fell|falls?|fallen|dropped|drops?|declined|declines?|decreased|decreases?"        # a verb right before it: "fell 2.8 pp"
MARKER = re.compile(r"\{fact:([^{}]+)\}")


class NotAClaim(ValueError):
    """The sentence is true to its facts, but only labels them."""

    def __init__(self, sentence):
        super().__init__(NOT_A_CLAIM)
        self.sentence = sentence


def _compose(raw, fact, language, related=(), question=None):
    """(text, facts in the order their numbers stand) of a model sentence, or an error that says what is wrong with it."""
    if not isinstance(raw, str):
        raise ValueError("expected a sentence string")
    raw = formal_ending(tidy(raw, language), language)
    known = {fact.id: fact, **{other.id: other for other in related}}
    stated, marker = MARKER.findall(raw), "{fact:" + fact.id + "}"
    other = MARKER.sub("", raw)
    if (stated.count(fact.id) != 1 or not known.keys() >= set(stated) or len(set(stated)) != len(stated)
            or "{" in other or "}" in other):
        raise ValueError(f"unknown or missing fact id, expected {marker}")
    if any(c.isdigit() for c in without_context(other, fact, language)) or re.search(r"[-+−]\s*\{fact:", raw) or "%" in other:
        raise ValueError("typed number or sign")
    if not fact.causal_language_allowed and (cause := causal_wording(other, fact, language, question)):
        raise ValueError(f"causal wording without randomization ({cause!r})")
    if wrong := thing_not_counted(_without_names(raw, _names(fact, question)), fact, language):
        raise ValueError(f"the number counts {fact.params['row_unit']['many']}, not {wrong}")
    # In Korean a falling verb with a minus sign reads as a double negative ("-2.8 pp 감소").
    # In English "fell by -2.8 pp", "fell -2.8 pp" and "-2.8 hours shorter" do, but "a change of -2.8 pp" does not.
    def falls(item, own):
        if item.direction not in ("decrease", "lower"):
            return False
        if item is not fact:        # another fact of the sentence: only a verb right before its number is surely its own
            return bool(re.search(rf"\b(?:{FELL})\s+(?:by\s+)?{own}", raw, re.I))
        worded = "particles" in pack(language) or re.search(
            rf"\b(?:by|{FELL})\s+(?:(?:an?\s+)?(?:average|mean|median|total)\s+(?:of\s+)?)?{own}|{own}(?:\s+\w+)?\s+(?:{FALLING})\b", raw, re.I)
        return bool(worded) and _says_fall(_without_names(other, _names(fact, question)), language)
    form, words = raw, {}
    for i, fid in enumerate(stated):
        item, place = known[fid], "{fact:" + fid + "}"
        unit = display(item, language)[1]
        if unit:            # the formatted ledger value already carries its unit
            # A Korean ending follows without a space ("{fact}건씩", "{fact} USD를"), so only a longer Latin word is no unit.
            form = re.sub(re.escape(place) + r"\s*" + re.escape(unit) + r"(?![A-Za-z0-9_])", lambda _: place, form, flags=re.I)
        form = form.replace(place, "{v%d}" % i)
        words[f"v{i}"] = size(item, language) if falls(item, re.escape(place)) else number(item, language)
    text = fill(form, language, **words)
    text = text[:1].upper() + text[1:] if language == "en" and not form.startswith("{") else text
    errors = direction_errors(text, fact, language) + _title_faults(text, language)
    facts = [known[fid] for fid in stated]
    errors += rank_errors(raw, [fact, *(item for item in facts if item is not fact)], language)
    errors += dict.fromkeys(error for item in facts for error in _naming_errors(text, item, language))
    if title_errors(text, language)[-1:] == [NOT_A_CLAIM]:
        if not errors:
            raise NotAClaim((text, facts))
        errors.append(NOT_A_CLAIM)
    if errors:
        raise ValueError(", ".join(errors))
    return text, facts


def _validate(raw, fact, language):
    return _compose(raw, fact, language)[0]


@dataclass(frozen=True)
class Bound:
    """A sentence about several facts: which number states which one, and the same claim about its first fact alone."""

    spans: list
    plain: str


def comparison_facts(fact, ledger):
    """The facts a comparison is read with: the values of its two groups, the two shares behind a net share, or
    the range most pairs lie in."""
    if ledger is None or fact.type != "F02" or fact.subspace:
        return []
    kind = claim_kind(fact)
    if kind == "typical_gap":                       # the limits of agreement computed with it (analysis/methods/describe.py)
        stem = fact.id.rpartition(".")[0]
        limits = [next((f for f in ledger.facts if f.id == f"{stem}.{key}"), None) for key in ("lower_loa", "upper_loa")]
        return limits if all(limits) else []
    if kind in ("state_balance_up", "state_balance_down"):
        order = ("state_up", "state_down") if kind == "state_balance_up" else ("state_down", "state_up")
        found = [next((f for f in ledger.facts if claim_kind(f) == side and (f.measure, f.method_id, f.breakdown)
                       == (fact.measure, fact.method_id, fact.breakdown)), None) for side in order]
        return found if all(found) else []
    base = fact.params.get("baseline")
    if not fact.focus or not isinstance(base, str) or not fact.breakdown:
        return []

    def group(value):
        """The one value of this category that the same analysis computed for the same measure."""
        same = [f for f in ledger.facts if f.type == "F01" and not f.subspace and [part.value for part in f.focus] == [value]
                and (f.measure, f.breakdown, f.method_id, f.aggregation)
                == (fact.measure, fact.breakdown, fact.method_id, fact.aggregation)]
        return same[0] if len(same) == 1 else None

    pair = [group(fact.focus[0].value), group(base)]
    return pair if all(pair) else []


def _names_in_order(text, facts, language):
    """Does the text name the two categories in this order, so that two numbers behind it cannot be read the wrong way?"""
    places = [text.casefold().find(local_label(f.focus[0].value.replace("_", " "), language).casefold()) if f.focus else -1
              for f in facts]
    return -1 not in places and places[0] < places[1]


def group_extremes(fact, ledger):
    """[this fact, the lowest of the same statistic over the other groups] where this group has the highest median, or []."""
    if ledger is None or fact.type != "F01" or fact.aggregation != "median" or not fact.focus or fact.subspace:
        return []
    groups = [f for f in ledger.facts if f.type == "F01" and f.focus and not f.subspace and (f.measure, f.breakdown, f.method_id, f.aggregation)
              == (fact.measure, fact.breakdown, fact.method_id, fact.aggregation)]
    low = min(groups, key=lambda f: f.value.number, default=fact)
    highest = all(f.value.number < fact.value.number for f in groups if f.id != fact.id)
    return [fact, low] if highest and low.id != fact.id else []


def _estimator(fact, language):
    return next((rule["words"] for rule in pack(language)["estimators"] if re.search(rule["match"], fact.definition)), None)


def _names_ends(printed, *spans):
    """Does the picture name these periods? It can break them over two lines or join them by another sign than the title."""
    return bool(printed) and all(re.search(r"(?<![\d-])" + re.escape(end) + r"(?![\d-])", printed) for span in spans for end in span)


def _scope(text, fact, ledger, language, question, printed=""):
    """What the number of a title is about, in brackets and the longest form first: the period of a total, the measure and
    the two periods of a change in share, or how a trend was estimated where a second estimate of it is in the report.
    Periods that the picture names (`printed`) are left to it."""
    words, args = pack(language), _claim_words(fact, language, question, wording_kind(fact))
    if "first_window" in args and "last_window" in args:
        named = _names_metric(fact, args, language)
        ends = [re.split(r"\s*\n\s*to\s+", str(fact.params[key])) for key in ("first_window", "last_window")]
        if _names_ends(printed, *ends):
            keys = ["basis_measure"] * (named and args["label"].casefold() not in f"{text}\n{printed}".casefold())
        else:
            keys = ["basis_windows"] * named + ["basis_windows_brief"]
    elif "span" in args and fact.type in ("F01", "F06", "F12"):
        # A question about some of the periods only has a total of those, and the span is the one of the whole table.
        if any(part.field == fact.params["span_field"] for part in getattr(question, "filters", None) or ()):
            return []
        total = words["statistics"]["sum"].format(label="").strip()
        keys = ["basis_period" if total.casefold() in text.casefold() else "basis_total"]
        if keys == ["basis_period"] and _names_ends(printed, (fact.params["span_from"], fact.params["span_to"])):
            return []                           # that the number is a total is still said where only the title can say it
    elif fact.type == "F08" and (own := _estimator(fact, language)):
        def trend(f):
            return f.measure, f.focus, f.subspace, f.value.unit, slope_period(f), claim_kind(f)

        same = [f for f in (ledger.facts if ledger else ()) if f.type == "F08" and f.id != fact.id and trend(f) == trend(fact)]
        keys = ["basis_estimator"] if any(_estimator(f, language) not in (None, own) for f in same) else []
        args["estimator"] = own
    else:
        keys = []
    return [phrase(language, key, **args) for key in keys]


def _with_basis(text, facts, fact, related, language, ordered, ledger=None, question=None, printed=""):
    """(text, facts) with what the number is read against in brackets, where the title has room and does not say it yet:
    the rows behind a share, the amounts behind a share of a sum, the two values behind a difference, the largest part of
    a total gap, or the scope of the number (see _scope). `printed` is the text of the picture below the title: counts,
    amounts and periods that stand there are not said again."""
    if len(facts) > 1 or "(" in _without_names(text, _names(fact)):
        return text, facts
    extra, added = "", []
    if amounts := share_amounts(fact, ledger):
        if not states_amounts(text, amounts, language) and not states_amounts(printed, amounts, language):
            extra, added = basis_amounts(amounts, language, "basis_amounts")
    elif counts := share_counts(fact):
        seen = [bool(re.search(_printed(format_number(n, 0)), printed)) for n in counts]
        # The source line gives the n of the picture, so a whole that is this n needs no place in the picture itself.
        drawn = seen[0] and (seen[1] or counts[1] in (fact.value.n, fact.params.get("n_total")))
        if not drawn and not re.search(_printed(format_number(counts[1], 0)), text):
            part, whole, unit = *(format_number(n, 0) for n in counts), (fact.params.get("row_unit") or {}).get("many")
            extra = phrase(language, "basis_counts", part=part, whole=whole)
            if unit and not foreign(unit, language) and not title_errors(
                    f"{text} {(named := phrase(language, 'basis_units', part=part, whole=whole, units=unit))}", language):
                extra = named
    elif len(related) == 1 and claim_kind(fact) == "gap":
        name = local_label(related[0].focus[0].value.replace("_", " "), language)
        extra, added = phrase(language, "basis_lead", name=name, value=number(related[0], language)), list(related)
    elif len(related) == 2 and ((ordered and not fact.focus) or claim_kind(fact) == "typical_gap" or _names_in_order(text, related, language)):
        low, key = number(related[0], language), "basis_values"
        if claim_kind(fact) == "typical_gap":       # the two ends of one range share its unit
            low, key = format_number(related[0].value.number, display(related[0], language)[0]), "basis_range"
        extra = phrase(language, key, first=ascii_minus(low), second=number(related[1], language))
        added = list(related)
    else:
        extra = next((form for form in _scope(text, fact, ledger, language, question, printed)
                      if not title_errors(f"{text} {form}", language)), "")
    longer = f"{text} {extra}"
    return (longer, [*facts, *added]) if extra and not title_errors(longer, language) else (text, facts)


def _spans(text, facts, language):
    """Which number of the text states which fact, or None when they cannot be told apart."""
    from ..verify.numbers import bind_numbers       # it reads the names of a fact from this module

    try:
        return bind_numbers(text, [(fact, "number") for fact in facts], language)
    except ValueError:
        return None


def _out_of(fact, language):
    """What a count of units is a count out of, as the title may write it behind the number."""
    return {"of": fact_context(fact, language)["whole"]} if fact.params.get("of_units") and fact.aggregation == "count" else {}


def write_claims(requests, language, question, llm, paths, issues, *, ledger=None, bound=None, leads=None, printed=None):
    """Batch titles and notes, retry rejected entries once, keep valid entries.

    With a ledger, a title may also state the facts its own fact is compared with. Such titles are listed in `bound`,
    a dictionary {key: Bound} the caller passes in. `leads` adds facts of the caller's choice: {key: [fact]}.
    `printed` gives the text the picture under a title shows, {key: text}: such a title does not repeat its counts and periods.
    """
    pending = dict(requests)
    several = ledger is not None and bound is not None
    related = {key: comparison_facts(fact, ledger) if several and not key.startswith("note/") else []
               for key, fact in requests.items()}
    if several:
        related.update({key: facts for key, facts in (leads or {}).items() if facts and not related.get(key)})
    result, facts_of = {}, {}
    errors, labels = {}, {}
    for path in ("model", "retry"):
        if llm is None or not pending:
            break
        payload = {"question": question.raw, "sentences": {
            key: dict(placeholder="{fact:" + f.id + "}", definition=f.definition, direction=f.direction,
                      causal_language_allowed=f.causal_language_allowed,
                      **({"counts": f.params["row_unit"]["many"]} if "row_unit" in f.params and is_share(f) else {}),
                      **_out_of(f, language),
                      **({"also": [dict(placeholder="{fact:" + o.id + "}", definition=o.definition, **_out_of(o, language))
                                   for o in related[key]]}
                         if related[key] else {})) for key, f in pending.items()}}
        prompt = Template(rules()["prompt"]).substitute(
            language=language, limits=json.dumps(config.load_limits()["title"]),
            payload=json.dumps(payload, ensure_ascii=False, sort_keys=True))
        if errors:
            prompt += Template(rules()["retry"]).substitute(errors=json.dumps(errors, ensure_ascii=False))
        try:
            reply = llm.complete_json("story", prompt)
            if not isinstance(reply, dict) or reply.keys() - pending.keys():
                raise ValueError("expected a JSON object with only requested keys")
        except (LlmError, ValueError) as exc:
            errors = {key: str(exc) for key in pending}
            paths.append(f"{path} rejected: {exc}")
            continue
        errors = {}
        for key, fact in list(pending.items()):
            try:
                result[key], facts_of[key] = _compose(reply.get(key), fact, language, related[key], question)
            except ValueError as exc:
                errors[key] = str(exc)
                if isinstance(exc, NotAClaim):
                    labels[key] = exc.sentence
                paths.append(f"{key} rejected ({path}): {exc} — {reply.get(key)!r}")
            else:
                paths.append(f"{key} ({fact.id}): {path}")
                del pending[key]
    for key, fact in pending.items():
        result[key], facts_of[key] = template(fact, language, question), [fact]
        if key in labels and is_generic(result[key], fact, language):
            # Every number and name of the model's label is right, and the engine has no sentence that says more.
            result[key], facts_of[key] = labels[key]
            paths.append(f"{key} ({fact.id}): model label, no wording of its own")
            continue
        paths.append(f"{key} ({fact.id}): template")
        if key in errors:
            issues.append(f"{key}: used template after retry ({errors[key]})")
    # A fluent model sentence can omit the comparison or confuse two kinds of count.
    # Use the same bound templates for these claims in both model and offline decks.
    for key, fact in requests.items():
        ordered = key in pending and key not in labels
        # The same holds for what a share is a share of, and for a gap that is told as the measure itself.
        gap = "_gross_" in wording_kind(fact) or wording_kind(fact) in ("F04_within", "F05_one", "F08_gap", "F08_uncertain")
        # And for a concentration that does not say which categories hold it.
        gap = gap or any(name.casefold() not in result[key].casefold() for name in leading_categories(fact, language)[:1])
        # And for a number that has to say which statistic it is, or that a total adds up both directions.
        gap = gap or bool(fact.params.get("statistic") or fact.params.get("both_ways"))
        # And for a name that stands in two columns ("Seoul" as origin and as destination) without the one that is meant.
        gap = gap or fact.params.get("role_label", "").casefold() not in result[key].casefold()
        # And for the trend of all categories together, which a report by category would else read as that of one of them.
        gap = gap or bool(_whole_trend(fact, "", language, question)) and _claim_words(
            fact, language, question, wording_kind(fact))["subject"].casefold() not in result[key].casefold()
        if gap or claim_kind(fact) in rules()["contextual_claims"]:
            result[key], facts_of[key], ordered = template(fact, language, question), [fact], True
            paths.append(f"{key} ({fact.id}): ledger context")
        if _unspecified_currency(fact):
            suffix = " " + phrase(language, "currency_unknown")
            if len(facts_of[key]) > 1 or title_errors(result[key] + suffix, language):
                result[key], facts_of[key] = template(fact, language, question, suffix=suffix), [fact]
            result[key] += suffix
        elif not key.startswith("note/") and several:
            plain = result[key] if len(facts_of[key]) == 1 else template(fact, language, question)
            text, facts = _with_basis(result[key], facts_of[key], fact, related[key], language, ordered, ledger, question,
                                      (printed or {}).get(key, ""))
            if ends := group_extremes(fact, ledger):        # how the groups differ, and not only the value of one of them
                high, low = ends
                args = _claim_words(fact, language, question, wording_kind(fact))
                whole = _sentence(pack(language)["templates"]["F01_statistic_range"], language, dict(
                    args, low=_claim_words(low, language, question, wording_kind(low))["subject"], low_value=number(low, language)))
                if not title_errors(whole, language):
                    text, facts = whole, ends
            if len(facts) > 1:
                spans = _spans(text, facts, language)
                if spans is None:
                    text = plain
                else:
                    bound[key] = Bound(spans, plain)
            result[key] = text
    return result
