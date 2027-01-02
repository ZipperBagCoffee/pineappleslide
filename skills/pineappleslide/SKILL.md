---
name: pineappleslide
description: >-
  Turn a question and data files into an expert report: slides (matching HTML,
  PDF and PPTX) that answer the question, explain why with drawings and charts
  made for the content, and say how far the answer can be trusted, plus the
  data behind every picture (XLSX) and Python scripts that calculate and draw
  everything again. For technical explanations and business questions in any
  field. `run` makes such a report from one or several tables; `change` changes
  chosen pages of a finished one; `inspect` shows what the files hold; `quick`
  and `compose` answer by fixed rules in minutes.
  Use when the user asks to turn data and a question into slides, a report or
  a presentation with PineappleSlide.
---

# PineappleSlide

A question and data files go in. A report comes out that a colleague who is
new to the subject can follow alone: what the answer is, why it is so, how we
know it, and when it would be different. Nobody writes slides or code by hand:
the engine works out the answer, has it counted a second time in the raw data, writes
the pages, draws the pictures, has what the finished pages say counted again in
the raw data, has them read by somebody who knows nothing else and says each one again
in easy words, and corrects what is wrong. The cover holds the title and the date,
and the page after it the answer with up to three points of one line each, such as why
it comes out so, how sure it is and when it would be another. The next one shows the
whole sample in up to three numbers with pictograms. Every other page
is a title that says what was found, one line that says what one has to know to read
it, a picture on the left, and on its right the legend and what a reader would otherwise
get wrong. At its bottom left stands with a pictogram what its numbers are out of the whole
sample. A share stands with its two counts, as in `90/200 patients (45%)`. Details are in
the speaker notes, the workbook and the record.

| It writes | What it is for |
| --- | --- |
| `deck.html`, `deck.pdf`, `deck.pptx` | The same pages in three formats. In PowerPoint titles, texts and tables can be edited; in the html the speaker notes open below each slide |
| `deck_data.xlsx` | The table behind every picture, and the sheet `Facts` with every number, what it means, which slides use it by name, which show the same number from a table, and whether it was read from the data, worked out from it, told by the person who asked, assumed, or recalled by the model from elsewhere |
| `make_charts.py` | Draws every picture again from `deck_data.xlsx` |
| `record/summary.md` | What the report rests on: the answer, what the engine's own expert still objects to, what the answer hangs on, assumptions, doubts, checks, time and cost. Read this first |
| `record/author/tests.py`, `tests.txt` | How the numbers of the answer were counted a second time in the raw data, by somebody who did not work them out, and what came out |
| `record/analysis/analysis.py` | Works out every number again from the data kept beside it |

## Must Do

These steps are skipped most easily. Each leaves something to look at. One that does not
apply is left out with its reason.

- M1: Before the first `run`, also one with `--plan`, tell the user how long the whole report takes and
  how much of their usage ([Run it](#2-run-it)), and say both again in the reply that tells them it is
  running: what stands before a command is easily missed. Leaves: both numbers in that reply
- M2: Where the user can be asked and does not want the report at once, stop at `--plan` and show them
  the answer, what it assumes and the titles ([Look at the plan first](#look-at-the-plan-first)). Leaves: `record/plan.md`, and their answer
- M3: When the report is done, read `record/summary.md` and look at every page of `deck.pdf`: what the
  picture shows, and whether the words on the page say the same
  ([Look at it before you hand it over](#3-look-at-it-before-you-hand-it-over)). Leaves: `page_check.md`
  beside `deck.pdf` with one line for each page, and every open point in your answer to the user

## Start it

No setup by the user. Call the launcher with Python 3.11 or newer; on first use
it makes its own environment (`uv` if present, else `venv` and `pip`; the folder
can be set with `PINEAPPLESLIDE_VENV`):

```bash
python <skill_dir>/scripts/run_pineappleslide.py --help
```

or, where `uvx` is installed:

```bash
uvx --from git+https://github.com/ZipperBagCoffee/pineappleslide pineappleslide --help
```

Below, `pineappleslide` stands for either form. The engine asks a
language model to think, write, draw and read. It calls the model through a
command line tool, `claude`, `codex` or `agy`, whichever agent you are. One of
them must be installed, signed in and on `PATH`.

## Make a report

### 1. Know the question and the data

Look at the files first:

```bash
pineappleslide inspect --data turbines.csv --data sites.xlsx
```

Then settle with the user what the report is for. Ask only what neither the
files nor the conversation answers:

- What does the reader want to understand or decide? That is the question. It
  may have several parts; put the one that settles the matter first.
- Who reads it, and what do they know already?
- What do the data not say: what one row is, how it was measured, units, which
  direction is good, what was changed and when, whether groups were assigned at
  random, what has been tried or decided already?

Hand over the records themselves, as they were recorded: one row for each case
(a request, a patient, an order), with all its columns. The engine does the
analysis. What you have averaged, counted by group or reduced to percentiles
before cannot be taken apart again: it cannot show how cases are spread, test
another explanation, or find a mistake in the records.

- They are in a database, a log or a format that is not listed below: write
  the rows to a `.csv` file, not a query that groups them.
- They are many: 9 million rows with 7 columns (390 MB) were read in little
  more than 2 minutes, and calculated with. Where there are far more, draw whole machines, patients or days at
  random and take every row of those that were drawn: rows picked one by one lose
  what came before and after. Say in `--context` how they were drawn and how many
  of how many, and give the counts of all by kind and day as a second file.
- Only a summary exists: hand it over and say so in `--context`. Ask the user
  first whether the records behind it can be had.
- Numbers that you have worked out yourself do not belong in `--question` or
  `--context`: the engine works them out again. What the user states stays in
  their words, as a claim that the records can bear out or not.

### 2. Run it

```bash
pineappleslide run \
  --question "Two turbines stand in the same wind. Why does the one with the smaller generator run at a higher capacity factor?" \
  --data turbine_a.csv --data turbine_b.csv \
  --context "Power curves from the maker's design files. No site has been chosen." \
  --out reports/turbines
```

| Option | Use |
| --- | --- |
| `--question` | What the report has to answer, in the user's own words |
| `--data` | `.csv`, `.tsv`, `.txt`, `.dat`, `.xlsx` or `.json`; repeat it for every file |
| `--context` | What the data do not say. A long one can be a text file: `--context notes.md` |
| `--audience` | Who reads it and what they know. The pages are written and drawn for them. Default: colleagues who work with data and technology and are new to this analysis |
| `--lang` | `en` (default) or `ko` |
| `--llm` | `claude`, `codex` or `agy`: the tool that calls the model. Default: the first of them that is installed. Take the one the user works with |
| `--model`, `--effort` | Another model of that tool, and how hard it thinks, both in the words of the tool |
| `--plan` | Stop before anything is drawn and show the answer, what it assumes and the titles of the pages |
| `--change` | What is to be otherwise in that plan, in words or as a text file |
| `--strict` | Exit code 1 when a check of the finished files fails, or when the engine's own expert still calls something on a slide wrong or not shown |

Reports on four questions, with data files of 6 to 58 MB, took Claude 40 to 95 minutes and 32 to 55 calls to the
model each, about $10 to $25 at list prices; two reports on a table of 2 MB took 21 and 35 minutes, 42 and 53 calls, about $7 and
$11. Several in a row can use up the weekly limit of an account; other questions, larger data and other models take more
or less, and Codex and agy do not tell a cost. Say so before the first `run`, also one with `--plan`, and again in the reply that tells the user it is running. Start it in the background, and pass on its progress: it prints one
line per step. In the first minutes it may name `records that are not in the data and would
settle or show more`. If you can get them, or the user has them, stop and start
again with them in a new folder; else let it go on. If it stops (a usage limit, the network, sleep), start the
same command again: it goes on where it stopped.

#### Look at the plan first

Where the user can be asked, stop before the pictures. They are the longest part, and a wrong
assumption found now costs little:

```bash
pineappleslide run --question "..." --data turbine_a.csv --data turbine_b.csv --out reports/turbines --plan
```

It prints the answer, what it hangs on, what it assumes, and the titles of the pages, and
keeps them in `record/plan.md`. Show the user the answer, the assumptions and the titles.

- All is well: the same command without `--plan` goes on from there. Nothing is asked twice.
- Something is not: add `--change "Our wind class is III, not II"` to the command with `--plan`.
  What the change does not touch is kept, and the new plan is shown. It holds from then on
  and need not be said again.
- Another question, context or data file begins anew.

The plan is not a promise: the finished pages are still checked and corrected, so a title may
change or a page may go. Leave `--plan` out when nobody can be asked or the user
wants the report at once.

Do not write slides, numbers or pictures yourself, and do not repair the files
by hand: let the engine change them (step 4), and the numbers can still be traced.

### 3. Look at it before you hand it over

1. Read `record/summary.md`. If it begins with `This is a draft`, the answer hangs on
   something that the engine could not settle, every page says `Draft` in its corner, and
   the command said so first. Tell the user before anything else, in their words: what the
   answer hangs on, and what would settle it. Do not hand a draft over as a finished report.
   `Still open` stands right after the answer where there is something: a line such as "slide 4, wrong: ..." is what the engine's own expert still
   objects to on that slide, with the editor's answer where there is one. Then what the
   answer hangs on, what was assumed or recalled from elsewhere without being looked up,
   what could be wrong, and which records would settle or show more. `To look at` holds what
   else the engine could not settle; "nobody ..." names a check that did not take place.
   Look at all of these yourself.
2. Look at every page of `deck.pdf` as someone who does not know the subject, and write one line
   for each into `page_check.md` beside it: first what the picture shows, read from the picture
   alone, then whether the title, the legend and the words beside it say the same. Do the titles
   alone lead from the question to the answer? Have what does not agree put right (step 4), or
   tell the user.
3. Compare the assumptions with what the user knows. A wrong one is the most
   common reason for a wrong answer.

Then tell the user in a few sentences: the answer, the assumptions that carry
it, what stays open, which records would settle more, and where the files are.
Name every point under `Still open` and `To look at`.

### 4. Change it

The user likes the report and wants something else on some pages:

```bash
pineappleslide change --report reports/turbines --out reports/turbines_2 \
  --page 4 "Show the losses in euros too" --page 6 "Say in the title what to do"
```

Write the wish in the user's words. Only these pages are changed; another one changes only
where it would be false beside them. The output says which pages changed, which had to change
too and why, and which are the same as before to the pixel and in the PowerPoint file. Where the
data speak against a wish, it says that. The first folder stays as it is. What somebody edited
by hand in the old PowerPoint file is not taken over; the output names these slides.

The whole report starts from something wrong or missing: put that into `--question` or
`--context` ("one row is a visit, not a patient"; "the board has to choose between A and B")
and run again into a new folder. The first folder stays as it is. In the same folder the new
report takes the place of the old one as soon as it is finished; the record of
the old one is kept as `record_before_1`.

To write the files again from the record, without the model:

```bash
pineappleslide export --bundle reports/turbines/record/bundle --out reports/turbines_again
```

It works the numbers out once more from the data in the record. If they come out
otherwise, or a data file is missing there, it writes nothing, says what differs
and ends with an error. `--no-verify` writes the files without that check. `--strict` ends
with exit code 1 as it does for `run`.

Small corrections of a title, a text or a table the user makes in PowerPoint: titles are real
titles and tables are real tables there.

## What the engine makes sure of

- Every number on a page is kept with its origin: worked out from the data, told
  with the question, assumed, or general knowledge. A typed number is sent back.
- A share is kept with what it is a share of: the count, the total and what they count.
  The engine works the percentage out of them and writes all three.
- The code the model writes for calculations and pictures runs in a separate
  process without files, network or other programs, with a limit on time and,
  except on macOS, on memory.
- Words are measured so that they do not overlap or run out of their place, and the
  three formats are compared page by page.
- The scripts are run again in an empty folder and must give the same numbers
  and the same pictures.

## Two older commands

`quick` answers one question on one table in about two minutes, and `compose`
builds a report from sections that you describe in a YAML file. Both pick
statistics and one of 425 chart kinds by fixed rules. They work out
no explanation of their own and follow one order of slides. Use them
for a fast look at a table, for a recurring report that must look the same
every time, or offline with a ready question spec. When the data cannot answer
what was asked, their first line says so and the exit code is 3; the files hold
what the data do say. How:
[references/quick-and-compose.md](references/quick-and-compose.md).
