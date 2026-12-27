"""Has the pages written, made anew with only what their reader needs on them, and sent back until every number is a fact, every table
exists and everything fits its page."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from .analysis import Findings
from .ask import Doubtful, GaveUp, Model, Unusable, need, prompt, settings
from .brief import Brief, describe
from .evidence import Evidence, Known, describe_facts, describe_tables, fill, known_numbers
from .forms import charts
from .pages import build_deck
from .story import COVER, Kept, Page, Story, alike, as_said, bare, kept_on, lost_words, read_story, says, seen_texts, story_problems, told_on

TITLE_LENGTH = {"ko": 70}          # characters that fit two title lines; letters of other scripts are narrower
TITLE_LENGTH_DEFAULT = 130
WISHED = 2                         # corrections of what a wish for the layout has spoiled, before the pages go on without it


def write_story(model: Model, brief: Brief, findings: Findings) -> Story:
    task = story_task(brief, findings)
    story = model.ask("story", task, _first_draft)
    try:
        story = shortened(model, story, brief, findings.evidence)
    except GaveUp:                                          # right as it is, only longer than it need be
        model.told.append("The pages are as they were first written and may say more than they need: no usable answer came when they were to be shortened")
    return settle(model, story, brief, findings, task, wishes=alike(story))


def _first_draft(answer: dict[str, Any]) -> Story:
    """The pages as they are written first. The engine makes the cover of `title` and `answer`; who lists it among the pages as well has
    written it twice, and the reader would find the first page again on the second."""
    if isinstance(pages := answer.get("pages"), list):
        answer = {**answer, "pages": [page for page in pages if not (isinstance(page, dict) and page.get("id") == "cover")]}
    return read_story(answer)


def shortened(model: Model, story: Story, brief: Brief, evidence: Evidence) -> Story:
    """The story with every page made anew from its title and its picture: of the rest only that comes back without which a reader would
    not understand them. Who writes the pages knows the subject too well to see what that is. Whether anything is missing then shows
    when a newcomer reads the finished pages."""
    still_right = _no_worse_than(story, brief, evidence)
    return model.ask("shorten", _shorten_words(story, brief, evidence, ""), lambda answer: still_right(_shorter(story, answer, ["cover", *(page.id for page in story.pages)], evidence)[0]))


def faults_in(story: Story, brief: Brief, evidence: Evidence, known: Known) -> list[str]:
    """What stops the engine in these pages: a wrong name or number, and what does not fit. Only pages without a wrong name can be laid out."""
    return story_problems(story, evidence, known) or [f"page {page}: {line}" for page, lines in build_deck(story, evidence, brief.language)[2].items() for line in lines]


def _no_worse_than(story: Story, brief: Brief, evidence: Evidence) -> Callable[[Story], Story]:
    """Lets pages through that are made of these, unless these were right and they are not. Such a version went on to the repairs, and when they failed the
    report was over or the edit lost, with a good version in hand."""
    known = known_numbers(brief.question, brief.context, brief.sources, evidence)
    right = not faults_in(story, brief, evidence, known)

    def passed(after: Story) -> Story:
        if right and (wrong := faults_in(after, brief, evidence, known)):
            raise Unusable("The pages were right before you made them shorter, and now they cannot be used:\n" + "\n".join(f"- {line}" for line in wrong))
        return after
    return passed


def shortened_again(model: Model, before: Story, story: Story, brief: Brief, evidence: Evidence, reasons: Sequence[str], *, whole: bool = False) -> tuple[Story, list[str]]:
    """The same for what an editor changed: who answers objections adds, and does not see either what a reader can do without.
    Everything else stays, only the cover may always be said shorter. `whole`: all pages are made anew, for what every edit leaves on a page adds up, and who sees
    only what has just changed does not see that; `reasons` are then only what was false on them or stopped their reader. Also says what was taken out, so that it does not come back with
    the next edit."""
    changed, cover = [page.id for page in story.pages if page not in before.pages], story.cover() != before.cover()
    if not changed and not cover and not whole:
        return story, []
    earlier = ([before.cover()] if cover else []) + [page.model_dump(exclude_none=True) for page in before.pages if page.id in changed]
    new = [name for name in changed if name not in {page.id for page in before.pages}]
    told_new, why = ", ".join(new) or "none", "\n".join(f"- {line}" for line in reasons) or "(nothing)"
    edited = prompt("shorten_whole", new=told_new, false=why) if whole else prompt(
        "shorten_edited", ids=", ".join(changed) or "none", new=told_new, reasons=why, earlier=json.dumps(earlier, ensure_ascii=False) if earlier else "(they are new)")

    ours, still_right = [*(["cover"] if cover else []), *([page.id for page in story.pages] if whole else changed)], _no_worse_than(story, brief, evidence)

    def taken(after: Story, judged: list[dict[str, Any]], as_edited: Sequence[str] = ()) -> tuple[Story, list[str]]:
        now = _with_pages_of(story, after, as_edited)
        told = {*ours, *(["cover"] if now.cover() != story.cover() else [])} - {*as_edited}
        return read_story(now.model_dump(exclude_none=True)), [f"{item['page']}: {item['goes']}" for item in judged if item["page"] in told and item.get("goes")]

    def read(answer: dict[str, Any]) -> tuple[Story, list[str]]:
        after, loose = _shorter(story, answer, ours, evidence)
        if not cover:
            after = _with_less_on_the_cover(story, after, brief, evidence, answer["judged"])
        if back := _turned_back(before, story, after):
            raise Unusable(f"{', '.join(back)}: this is again what stood there before the edit, and with it what was objected to. Say in fewer words what the "
                           "edit says, or leave it as the edit has it")
        still_right(after)
        lost, problems = _unaccounted(story, after, answer["judged"], evidence), []
        if lost:
            listed = "\n".join(f"- {name}: {line}" for name, lines in lost.items() for line in lines)
            problems = [f"These words answered an objection, and their page does not say them any more:\n{listed}\nWhere the statement they belong to still stands, in whatever words, "
                        "it is false without them: put them back, as short as you can, in a text or as a label in quotes. Where other words say the same, give these in `keeps`, "
                        "with the old ones under 'instead_of'. Where the statement has gone too, name them under 'went' of their page, with 'still' empty"]
        if loose:
            problems.append("New in `keeps`, and nothing says for which words on the list they stand:\n" + "\n".join(f"- {name}: {words!r}" for name, words in loose)
                            + "\nGive the old ones under 'instead_of', or leave the new ones out of `keeps`")
        if problems:
            back = [*lost]                                  # a page that goes back can take the words of another one with it, that had left them there and gone
            while more := [name for name in (*_unaccounted(story, _with_pages_of(story, after, back), answer["judged"], evidence), *_moved_with(story, after, back))
                           if name not in back]:
                back += dict.fromkeys(more)
            raise Doubtful("\n".join(problems), taken(after, answer["judged"], back))
        return taken(after, answer["judged"])
    try:
        return model.ask("shorten", _shorten_words(story, brief, evidence, edited), read)
    except GaveUp:                                          # the edit is good as it is
        return story, []


def _with_pages_of(edited: Story, after: Story, names: Sequence[str]) -> Story:
    """`after` with these pages as the edit has them. Who shortened them was asked and still does not say what became of words without which a statement is
    false: a page that says more than it need be is the smaller harm."""
    now = {page.id: page for page in after.pages}
    pages = [page if page.id in names else now[page.id] for page in edited.pages if page.id in names or page.id in now]
    return after.model_copy(update={"pages": pages, **({**edited.cover(), "keeps": edited.keeps} if "cover" in names else {})})


def _moved_with(edited: Story, after: Story, back: Sequence[str]) -> list[str]:
    """The pages that cannot stay as `after` has them, or gone, once these go back: one with a picture that a page which goes back shows again, one whose picture
    went to such a page, and every page that is gone, for what it said may have been left to one of them."""
    now = _with_pages_of(edited, after, back)
    shown, drawn = {picture.name for page in edited.pages if page.id in back for picture in page.pictures()}, {picture.name for _, picture in now.pictures()}
    twice = [page.id for page in now.pages if page.id not in back and not shown.isdisjoint(picture.name for picture in page.pictures())]
    lost = {picture.name for _, picture in after.pictures()} - drawn
    gone = [page.id for page in edited.pages if page.id not in {left.id for left in now.pages}] if any(name != "cover" for name in back) else []
    return [*twice, *(page.id for page in edited.pages if page.id not in back and any(picture.name in lost for picture in page.pictures())), *gone]


def _turned_back(before: Story, edited: Story, after: Story) -> list[str]:
    """What an edit changed and shortening made again what it was, whatever the notes say now."""
    def seen(page: Page) -> str:
        return page.model_dump_json(exclude={"notes", "keeps"})
    old, new = ({page.id: seen(page) for page in story.pages} for story in (before, edited))
    cover = any(getattr(after, key) == getattr(before, key) != getattr(edited, key) for key in COVER)
    return ["cover"] * cover + [page.id for page in after.pages if seen(page) == old.get(page.id) != new[page.id]]


def _shorter(story: Story, answer: dict[str, Any], ours: list[str], evidence: Evidence) -> tuple[Story, list[tuple[str, str]]]:
    """The story after shortening: every page of `ours` was looked at, nothing else changed but a cover that says less, nothing new came in, the
    argument keeps its order, and of what went is told why. Also the new words to keep of which nobody knows for which old ones they stand."""
    names, judged = [page.id for page in story.pages], need(answer, "judged", list)
    if not all(isinstance(item, dict) and isinstance(item.get("page"), str) for item in judged):
        raise Unusable("every entry of 'judged' needs its 'page'")
    if missing := [name for name in ours if name not in [item["page"] for item in judged]]:
        raise Unusable(f"'judged' needs an entry for {', '.join(missing)} too")
    if unknown := [str(page.get("id")) for page in answer.get("pages") or [] if isinstance(page, dict) and page.get("id") not in names]:
        raise Unusable(f"there is no page {', '.join(unknown)}; the pages are: {', '.join(names)}")
    after, loose = _with_words_to_keep(story, merged(story, {key: answer.get(key) for key in ("pages", "order", "keeps", *COVER)}), judged, evidence)
    kept = {page.id: page for page in after.pages}
    if list(kept) != [name for name in names if name in kept]:
        raise Unusable("'order' must keep the pages in their order; it only leaves out one that says the same as another")
    carried = [one for page in story.pages if page.id not in kept for one in page.keeps]

    def as_it_was(page: Page) -> bool:                      # that its list now also names what it says in the place of a page that is gone changes nothing on it
        now = kept.get(page.id)
        return now is not None and now.model_copy(update={"keeps": [one for one in now.keeps if one in page.keeps or one not in carried]}) == page
    if others := [page.id for page in story.pages if page.id not in ours and not as_it_was(page)]:     # what was to move there would be lost
        raise Unusable(f"Only {', '.join(ours)} may change{'' if 'cover' in ours else ', and the cover where it says less'}. You changed or left out {', '.join(others)} "
                       "too: nothing can move there, and a page of yours goes only if what it says stands on another one already")
    reasons, drawn = {item["page"]: str(item.get("goes") or "").strip() for item in judged}, {picture.name for _, picture in after.pictures()}
    if silent := [page.id for page in story.pages if not reasons.get(page.id) and (page.id not in kept or any(picture.name not in drawn for picture in page.pictures()))]:
        raise Unusable(f"{', '.join(silent)}: the page or a picture of it is gone, and its 'goes' is empty. Say there what goes and which page says or shows it "
                       "already; what stands nowhere else stays")
    was, now = ({"cover": [told.title, told.answer], **{page.id: seen_texts(page) for page in told.pages}} for told in (story, after))
    if silent := [name for name in now if name in ours and not reasons.get(name) and _sentences(now[name]) < _sentences(was[name])]:
        raise Unusable(f"{', '.join(silent)}: a sentence left the page, and its 'goes' is empty. Say there what went, and why its reader does not need it")
    if silent := [page.id for page in story.pages if page.id in ours and not reasons.get(page.id) and _sentences([kept[page.id].notes]) < _sentences([page.notes])
                  and (not kept[page.id].notes.strip() or _sentences([*now[page.id], kept[page.id].notes]) < _sentences([*was[page.id], page.notes]))]:
        raise Unusable(f"{', '.join(silent)}: a sentence left the notes, and 'goes' is empty. Give it back, or say there what went and why no speaker needs it")
    return after, [(name, words) for name, words in loose if name in ours]


def _with_words_to_keep(story: Story, after: Story, judged: Sequence[dict[str, Any]], evidence: Evidence) -> tuple[Story, list[tuple[str, str]]]:
    """`after` with the words on its lists that answered an objection: those from before, and in the place of some the words that stand for them now. Who takes
    words off a page easily takes them off the list as well, and then nobody would miss them. So a word leaves the list only where others are named for it
    (`instead_of`), however many: "in light wind on equal masts" can become two labels, and both have to stay. Or where it is said to have gone with its
    statement (`went`). The words of a page that is gone stay on the list of every page that says them now, whether somebody lists them there or not. New words that name none answer nothing: whoever makes a page shorter answers no objection, and what they put there could not be
    shortened again. Only where old ones are missing they may stand for these: they are kept, and also given alone, to be asked about."""
    places, went, loose = told_on(after, evidence), _went(judged), []
    moved = [kept for page in story.pages if page.id not in places for kept in page.keeps]          # a page that goes can leave its words to another one

    def both(name: str, old: Sequence[Kept], new: Sequence[Kept]) -> list[Kept]:
        def missing(kept: Kept) -> bool:
            return not as_said(kept.words, places[name], evidence)
        came = [kept for kept in {kept.words: kept for kept in moved}.values() if name != "cover" and bare(kept.words) not in {bare(one.words) for one in old} and not missing(kept)]
        old = [*old, *came]
        named, had = {kept.words for kept in [*new, *came]}, {kept.words for kept in old}
        unlisted = [kept for kept in old if kept.words not in named]
        added = [(kept, _meant(kept.instead_of, [*unlisted, *moved])) for kept in {(kept.words, kept.instead_of): kept for kept in new}.values() if kept.words not in had]
        linked = [kept.model_copy(update={"because": one.because, "instead_of": one.words}) for kept, one in added if one]
        replaced, left = {kept.instead_of for kept in linked}, {one.words for words, _still in went.get(name, []) if (one := _meant(words, unlisted)) and missing(one)}
        others = [kept for kept, one in added if not one] if any(missing(kept) for kept in unlisted if kept.words not in left) else []
        loose.extend((name, kept.words) for kept in others)
        return [*(kept for kept in old if kept.words in named or kept.words not in replaced | left), *linked, *others]
    before = kept_on(story)
    pages = [page.model_copy(update={"keeps": both(page.id, before[page.id], page.keeps)}) if page.id in before else page for page in after.pages]
    return after.model_copy(update={"keeps": both("cover", story.keeps, after.keeps), "pages": pages}), loose


def _went(judged: Sequence[dict[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    """The words that are said to have gone with their statement, by the page, each with what the pages still say of it. Where nothing is said of that, it is not
    said that the statement went."""
    found: dict[str, list[tuple[str, str]]] = {}
    for item in judged:
        found.setdefault(item["page"], []).extend((str(each.get("words") or ""), str(each.get("still") or "").strip()) for each in item.get("went") or []
                                                 if isinstance(each, dict) and "still" in each)
    return found


def _meant(words: str, kepts: Sequence[Kept]) -> Kept | None:
    """The entry that is named with these words: letter by letter, or with other signs or capitals where only one can be meant ("mw" is no "MW" beside a "mW")."""
    alike_ = [kept for kept in kepts if kept.words == words.strip()] or [kept for kept in kepts if bare(words).strip() and bare(kept.words) == bare(words)]
    return alike_[0] if len({kept.words for kept in alike_}) == 1 else None


def _unaccounted(story: Story, after: Story, judged: Sequence[dict[str, Any]], evidence: Evidence) -> dict[str, list[str]]:
    """The words that answered an objection and of which nobody knows what became, by the page they stood on: it says them no more, no others stand for them, and
    they did not go with their statement, because nobody says so, or because it still stands there. For a page that is gone all others are looked at."""
    was, now, went, kept_now = told_on(story, evidence), told_on(after, evidence), _went(judged), kept_on(after)
    found = {name: [f"{kept.words!r}, which are to stand for {kept.instead_of!r}. The objection: {kept.because}" for kept in kepts if kept.instead_of] for name, kepts in lost_words(after, evidence).items()}
    for name, kepts in kept_on(story).items():
        place, kept_there = (now[name], kept_now[name]) if name in now else (sum(now.values(), []), sum(kept_now.values(), []))
        for kept in kepts:
            words = as_said(kept.words, was[name], evidence) or fill(kept.words, evidence).text
            if as_said(kept.words, place, evidence) or kept.words in [other.instead_of for other in kept_there]:
                continue
            still = next((still for said, still in went.get(name, []) if _meant(said, kepts) is kept), None)
            stands = still or _stands_without(words, was[name], place)
            if still is None or stands:
                found.setdefault(name, []).append(f"{kept.words!r}. The objection: {kept.because}" + f" Without them there stands: {stands!r}" * bool(stands))
    return {name: lines for name, lines in found.items() if lines}


def _stands_without(words: str, was: Sequence[str], now: Sequence[str]) -> str:
    """A sentence or label that had these words and is said now, letter by letter, without them."""
    before, after = ([part for text in texts for part in re.split(r"(?<=[.!?;:])\s+|\n", text)] for texts in (was, now))
    rests = [bare(part).replace(bare(words), " ") for part in before if says([part], words)]
    return next((part for part in after if not says([part], words) and any(says([part], rest) for rest in rests)), "")


def _with_less_on_the_cover(story: Story, after: Story, brief: Brief, evidence: Evidence, judged: list[dict[str, Any]]) -> Story:
    """The story with the cover it goes on with, where no editor had touched that. It was not to change then, and in five of seventeen reports a shorter
    one was refused: the first page stayed heavier than it need be (D024, D025). It takes no more words than it has, and nothing up: the last expert
    chooses between two versions page by page, and with the cover from before that would be gone from the report. A plainer cover is a gain and no
    need. One that came without a reason, with a wrong number or without words that answered an objection is left out and the old one stays, so that
    it never costs the edit. Words count and not letters: "confirm" was sent back for being longer than "commit", and the last reader thought of paying
    (hotels, I012)."""
    if after.cover() == story.cover():
        return after.model_copy(update={"keeps": story.keeps})
    known = known_numbers(brief.question, brief.context, brief.sources, evidence)
    before, new = ([fill(text, evidence, known) for text in (told.title, told.answer)] for told in (story, after))
    was, now, there = [text.text for text in before], [text.text for text in new], told_on(after, evidence)
    moved = [said for page in story.pages for kept in page.keeps
             if (said := as_said(kept.words, now, evidence)) and not as_said(kept.words, [*was, *there.get(page.id, [])], evidence)]
    if moved or len(" ".join(now).split()) > len(" ".join(was).split()) or len(now[1].split()) > len(was[1].split()):
        raise Unusable("The cover may only say less than it does, and so may its answer alone. Nothing can move there: what a page says stays on that page"
                       f"{': ' + ', '.join(map(repr, moved)) if moved else ''}")
    reason = len(" ".join(now).split()) == len(" ".join(was).split()) or any(item["page"] == "cover" and isinstance(item.get("goes"), str) and item["goes"].strip() for item in judged)
    good = reason and not any(text.wrong for text in new) and all(as_said(kept.words, now, evidence) for kept in story.keeps if as_said(kept.words, was, evidence))
    return after.model_copy(update={"keeps": story.keeps, **({} if good else story.cover())})


def _sentences(texts: Sequence[str]) -> int:
    return sum(len(re.findall(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)", text.strip())) for text in texts if text.strip())


def _shorten_words(story: Story, brief: Brief, evidence: Evidence, edited: str) -> str:
    words = as_json(story)
    named = [name for name in evidence.facts if re.search(rf"\{{{name}[:}}]", words)]
    tables = "\n".join(f'"{table.name}": {table.means}' for table in evidence.tables.values()) or "(none)"
    return prompt("shorten", facts=describe_facts(evidence, named), tables=tables, story=words, edited=edited, **brief.words())


def story_task(brief: Brief, findings: Findings) -> str:
    """Everything the writer of the pages has to know. The editor of the finished pages gets the same."""
    limits, evidence = settings()["pages"], findings.evidence
    return prompt("story", sources=describe(brief.sources), findings=findings.in_words(), facts=describe_facts(evidence),
                  tables=describe_tables(evidence), charts=charts(fields=True), least=limits["least"], most=limits["most"],
                  title_length=TITLE_LENGTH.get(brief.language, TITLE_LENGTH_DEFAULT), **brief.words())


def settle(model: Model, story: Story, brief: Brief, findings: Findings, task: str, wishes: Sequence[str] = ()) -> Story:
    """The story once nothing in it stops the engine. Only pages with a fault are written again. `wishes` are told once and stop nothing."""
    with model.step():
        return _settled(model, story, brief, findings, task, wishes)


def _settled(model: Model, story: Story, brief: Brief, findings: Findings, task: str, wishes: Sequence[str]) -> Story:
    known, right, spoiled = known_numbers(brief.question, brief.context, brief.sources, findings.evidence), None, 0         # the last version without a fault, and rounds since
    for left in range(settings()["rounds"]["story"], -1, -1):
        problems = faults_in(story, brief, findings.evidence, known)
        right = right if problems else story
        if not problems and not (wishes and left):
            return story
        spoiled += bool(problems and right)
        if not left or spoiled > WISHED:                    # there is a version without a fault: what a wish has spoiled need not take all rounds
            break
        told = [*problems, *wishes]
        model.say(f"  {len(told)} faults in the pages go back to the writer")
        try:
            story, wishes = model.ask("story", prompt("story_fix", before=task, story=as_json(story), problems="\n".join(f"- {line}" for line in told)),
                                      lambda answer: explained(story, merged(story, answer), answer)), ()
        except GaveUp:
            if right is None:
                raise
            break
    if right is not None:                                   # it was only to follow a wish, and that did not come out well
        return right
    raise GaveUp("the pages still cannot be used:\n" + "\n".join(problems))


def as_json(story: Story) -> str:
    whole = story.model_dump(exclude_none=True)
    for part in (whole, *whole["pages"]):
        if not part["keeps"]:
            del part["keeps"]
    return json.dumps(whole, ensure_ascii=False)


def unexplained(before: Story, after: Story, answer: dict[str, Any]) -> list[str]:
    """The pages and pictures that are no longer there, and of which the answer does not say why they go. A page takes its pictures with it: asked about each of them again, ten
    editors gave none of eighteen back (I012)."""
    there, drawn = {page.seen() for page in after.pages}, {picture.name for _, picture in after.pictures()}
    gone = {page.id: page for page in before.pages if page.id not in [other.id for other in after.pages] and page.seen() not in there}
    told = " ".join(str(item.get("what")) for item in answer.get("goes") or [] if isinstance(item, dict) and str(item.get("why") or "").strip())
    lost = [*gone, *(picture.name for page, picture in before.pictures() if picture.name not in drawn and page.id not in gone)]
    return [name for name in lost if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", told)]


def explained(before: Story, after: Story, answer: dict[str, Any], *, value: Any = None, also: str = "") -> Story:
    """`after`, when the answer says of every page and picture that is no longer there why it goes. Who writes a page anew easily leaves out what
    nobody spoke of, and with it goes what made the answer true. A page that only has another name is still there. `value` is taken when no better
    answer comes and only a picture is gone: whoever checks the pages after the edit sees what was on them before. `also` is what else is wrong with the
    answer: named alone, the one thing hides the other until the answer is taken."""
    if silent := unexplained(before, after, answer):
        raise Unusable(f"{', '.join(silent)}: no longer there, and nothing says why. Give it back, or name it under 'goes' with the reason why the answer does not need it or the "
                       "page that says or shows it now" + f"\n{also}" * bool(also), value if {page.id for page in before.pages}.isdisjoint(silent) else None)
    return after


def merged(story: Story, answer: dict[str, Any]) -> Story:
    """The story with the parts of an answer put in. A page replaces the page with its id; a new id goes after the page before it
    in the answer; `order` puts the pages in a new order and leaves out the ones it does not name. Of a picture that the story
    holds, only the name and what changes has to be given. What a page `keeps` and its notes hold until the answer gives them anew, and so do a
    cover and the words above a title for which it gives nothing but blanks."""
    whole = story.model_dump(exclude_none=True)
    answer = _with_pictures(answer, {picture.name: picture.model_dump(exclude_none=True) for _, picture in story.pictures()})
    whole.update({key: answer[key] for key in ("look", "terms", "keeps") if answer.get(key) is not None})             # [] clears it
    whole.update({key: answer[key] for key in COVER if answer.get(key) is not None and str(answer[key]).strip()})
    pages, place = {page["id"]: page for page in whole["pages"]}, [page["id"] for page in whole["pages"]]
    given = answer.get("pages") or []
    if not isinstance(given, list) or not all(isinstance(page, dict) and isinstance(page.get("id"), str) for page in given):
        raise Unusable("'pages' must be a list of complete pages, each with its id")
    if any(page["id"] == "cover" for page in given):
        raise Unusable("the cover is none of 'pages': what changes on it stands beside them, as 'title' and 'answer'")
    if len({page["id"] for page in given}) != len(given):
        raise Unusable("'pages' holds a page twice; every page is given once, complete")
    before = None
    for page in given:
        if page["id"] not in pages:
            place.insert(place.index(before) + 1 if before in place else len(place), page["id"])
        old = pages.get(page["id"], {})
        same = [key for key in ("keeps", "notes") if page.get(key) is None] + ["kicker"] * (not str(page.get("kicker") or "").strip())      # [] and "" clear the first two
        pages[page["id"]] = {**page, **{key: old[key] for key in same if key in old}}
        before = page["id"]
    if order := answer.get("order"):
        if not isinstance(order, list) or not all(isinstance(name, str) for name in order) or not set(order) <= set(pages) or len(set(order)) != len(order):
            raise Unusable(f"'order' must name every page to keep once, out of: {', '.join(pages)}")
        place = order
    return read_story({**whole, "pages": [pages[name] for name in place]})


def _with_pictures(part: Any, known: dict[str, dict[str, Any]]) -> Any:
    if isinstance(part, list):
        return [_with_pictures(item, known) for item in part]
    if not isinstance(part, dict):
        return part
    if part.get("kind") == "picture":
        old = known.get(str(part.get("name")), {})
        # The reason for the old form is none for another one: of 54 pictures 20 did not show, or not whole, what their reason named, mostly because they had become other ones (D035).
        reason = {"because": ""} if old and part.get("form", old["form"]) != old["form"] else {}
        return {**old, **reason, **part}
    return {key: _with_pictures(value, known) for key, value in part.items()}
