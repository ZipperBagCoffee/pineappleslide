# PineappleSlide

Give PineappleSlide a question and data files. It writes a report that a colleague who is new to the subject can follow alone: what the answer is, why it is so, how we know it, and when it would be different. Everything lands in one folder:

| File | What it is |
| --- | --- |
| `deck.html`, `deck.pdf`, `deck.pptx` | The same pages in three formats. In PowerPoint titles, texts and tables can be edited |
| `deck_data.xlsx` | The table behind every picture, and the sheet `Facts` with every number: what it means, which slides use it by name, which show the same number from a table, and whether it was read from the data, worked out from it, assumed, or recalled by the model from elsewhere |
| `make_charts.py` | Draws every picture again from `deck_data.xlsx` |
| `record/summary.md` | What the report rests on: the answer, what the engine's own readers still object to, what the answer hangs on, assumptions, doubts, checks, time and cost |
| `record/author/tests.py`, `tests.txt` | How an expert tested the answer on the raw data, and what came out |
| `record/author/pages_0/bases.txt` | What the numbers that carry the answer are made of, and what comes out where two pages counted differently |
| `record/analysis/analysis.py` | Works out every number again from the data kept beside it |

## How a report is made

1. **The answer.** A language model reads the question and the data, decides what has to be explained, and writes the calculation. The engine runs it in a closed process and keeps every number with its meaning and origin.
2. **The test.** An expert who did not do the calculation tests the answer with calculations of their own on the raw data: exactly the cases it speaks of, without doubtful records, with another cut, by another way. The model calculates again what does not hold, or takes it back, and the expert looks once more.
3. **The pages.** The question decides their order and number. A page is a title and a picture, with only the words beside them that a reader could not do without; the rest goes into the speaker notes. The title says what its own picture shows. Where the question describes a method in steps, the pages take these steps in order and begin with the first one, on real cases out of the data. What the question does not ask for, and a reader does not need to see why the answer is so, stays in the notes; where the answer turns with another rule or another model, a few words beside it say so. A number can only be named, never typed: the engine puts in the value. Before anything is drawn, somebody who does not know the calculation takes the pages at their word and counts in the raw data what they say, also in ways that are as good and that no page shows. Somebody who does know it lays the pages side by side: whether they all count the same cases, over the same time and by the same rule, what the numbers that carry the answer are made of (values filled in, measured in another way, from earlier years), and which assumption a reader would not find. Where something does not hold, the page is corrected, and a number that the right sentence needs is worked out first. A newcomer names the pages they could do without, so that these are not drawn at all.
4. **The pictures.** Charts and drawings of the thing itself, made for each page. The form follows from what the eye has to compare and from what one row of the data is. The catalog of charts, with how much data each is for, lies before whoever chooses, who may also compose a picture of their own. Forms that show the comparison in different ways are weighed, and the reason for the one that is taken is kept beside it in the workbook. The engine measures words that touch or run out. Somebody who sees nothing but the finished picture says what they compared and what it tells them. Where that is not the comparison it was chosen for, or where they first had to find out how the picture is read, it is drawn anew, in another form if the form is the reason, and of two sound versions that show the same the one that was understood at once stays. A picture that still takes an effort in the end is named to whoever gets the report.
5. **The reading.** The finished pages are read by a newcomer, who gets nothing else, and by an expert of the field, who also gets the calculation. Up to three times they read and an editor changes what did not work, but only where somebody who trusts the pages would answer wrongly, could not say why, or would do the wrong thing: after the first reading everything, then what is false, missing or cannot be followed, what is too much at once on a page, and what the newcomer did not need or could not answer. What one newcomer after the other stumbles over at the same place is answered too. Where the report advises something, the newcomer also goes through it with nothing but the pages and one made-up case, and says where they would have to guess. A separate question asks whether the speaker notes hold anything by which a reader of the pages would do something else, or without which nobody can do what the pages advise, such as when to stop. Before the third reading the pages are counted in the raw data once more, so that a picture can still be drawn anew. After the second round all pages are made anew once, so that what each correction left on them does not add up, and the third reading still sees them. After the last change somebody new reads all pages again, and the expert decides page by page whether it goes out as it is now, corrected once more, or as it was before. A picture that still shows something false is drawn once more, and the better one of the two goes out. What stays open stands in `record/summary.md`; its lines on what the answer hangs on and what could be wrong are compared with the finished pages.
6. **The files.** Three formats that are compared page by page, and scripts that are run again in an empty folder and must give the same numbers and pictures.

A report took 137 to 176 minutes and 109 to 142 calls to the model, as measured with drafts of 0.2.8 on four questions, two or three at a time. With Codex a question on two small tables took 53 minutes and 124 calls with a draft of 0.2.10. With Claude that was $46 to $71 at list prices; Codex and agy do not tell a cost. The same question took Claude 122 minutes, 133 calls and $37 with a draft of 0.2.12: 43 minutes to the plan, 20 to put one of its assumptions right, 59 for the rest. Two pages of that report were changed in 8 minutes for $2.73. A run that meets the usage limit of your account stops and goes on with the same command.

## Plugin & Skill Installation (Zero Manual `pip install`)

PineappleSlide ships with cross-host plugin and skill manifests (`plugin.json`, `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `.agents/plugins/marketplace.json`, `skills/pineappleslide/SKILL.md`) plus an automatic bootstrap launcher (`skills/pineappleslide/scripts/run_pineappleslide.py`) that sets up an isolated Python environment on first run automatically:

- **Claude Code:**
  ```bash
  /plugin install pineappleslide --marketplace ZipperBagCoffee/pineappleslide
  ```
  Or via CLI:
  ```bash
  claude plugin marketplace add ZipperBagCoffee/pineappleslide
  claude plugin install pineappleslide
  ```
- **Antigravity (`agy`):**
  ```bash
  agy plugin install /path/to/pineappleslide
  ```
- **Codex / generic Agent Skills:** Copy or symlink `skills/pineappleslide/` into your skills directory (e.g. `~/.agents/skills/pineappleslide`), or register the repository via `.agents/plugins/marketplace.json`.

## Usage

| Command | Use it to |
| --- | --- |
| `inspect` | See the sheets, columns, missing values and possible keys of one or several files, and which columns could join them. Start here |
| `run` | Make a report that answers a question from one or several data files. `--plan` stops before the pictures and shows the answer, its assumptions and the titles; `--change "..."` puts something right there |
| `change` | Change chosen pages of a finished report, and nothing else |
| `export` | Write the files of a report again from its record, without the model |
| `quick`, `compose` | Answer by fixed rules in a few minutes: one question on one table, or several questions and tables described in a YAML file |

Run directly without manual setup using `uvx`:

```bash
uvx --from git+https://github.com/ZipperBagCoffee/pineappleslide pineappleslide inspect --data orders.csv

uvx --from git+https://github.com/ZipperBagCoffee/pineappleslide pineappleslide run \
  --question "Why do so many orders arrive late, and what should we change first?" \
  --data orders.csv --data carriers.xlsx \
  --context "One row of orders.csv is one parcel. The promise to customers is two working days." \
  --out report
```

Or with the bundled launcher, which sets itself up with nothing but Python 3.11+:

```bash
python skills/pineappleslide/scripts/run_pineappleslide.py run \
  --question "Why do so many orders arrive late, and what should we change first?" \
  --data orders.csv \
  --out report
```

Look at the plan before the longest part begins, and change single pages of the finished report:

```bash
# Stop before the pictures: the answer, what it assumes and the titles of the pages
pineappleslide run --question "..." --data orders.csv --out report --plan
# Something is not as it should be: say it, and see the plan again
pineappleslide run --question "..." --data orders.csv --out report --plan --change "The promise is three working days"
# All is well: the same command without --plan makes the report, and nothing is asked twice
pineappleslide run --question "..." --data orders.csv --out report
# Change page 4 of the finished report, into another folder. It says which other pages are the same as before
pineappleslide change --report report --page 4 "Show the losses in euros too" --out report_2
# Write the files of a report again from its record, without the model
pineappleslide export --bundle report/record/bundle --out again
```

- Give the same question, data, `--context`, `--audience` and `--lang` every time. With another one a new report begins, so put an assumption right with `--change` and not in `--context`. The plan lies in `record/plan.md`.
- Repeat `--page` for several pages. Where the data speak against a wish it is not carried out, and the output says why.
- `change` starts from the record of the report, so what somebody edited by hand in PowerPoint is not in the new one. The output names these slides. Edit in PowerPoint last.
- `--strict` ends `run`, `change` and `export` with exit code 1 when a check fails or the engine's own expert still calls something on a slide wrong or not shown.

The engine calls the model through a command line tool, whichever agent or shell starts it: `claude`, `codex` or `agy`. One of them has to be on `PATH`, signed in. `--llm` chooses one; without it the engine takes the first it finds, in this order. `--model` and `--effort` choose the model and how hard it thinks, in the words of that tool. Hand over the records as they were recorded, one row for each case, and not averages, percentiles or counts by group: the engine cannot take those apart again. What is missing in the data for a better answer or a better picture it says in the first minutes, and again in `record/summary.md`. `--lang ko` writes in Korean, `--audience` says who reads, `--context` tells what the data do not say. What you have set up for the tool, such as rules and plugins, stays out of the report; only `agy` may take it along, and the run says so then. If a run stops, start it again with the same question, data and folder: it goes on where it stopped. One command at a time works in a folder. A finished report in that folder stays as it is until the new one is finished. [SKILL.md](skills/pineappleslide/SKILL.md) holds the whole way from the question to the handover.

### By fixed rules: `quick` and `compose`

Both choose the statistics and one of 425 chart kinds from a catalog, in minutes, and can work without a model. What the data cannot answer they say in the first line they print, and end with exit code 3. `quick` takes one table and one question (`pineappleslide quick --help`). `compose` takes a report file with one section per question:

```yaml
title: Operating review
tables:
  costs: {path: costs.csv}
  grades: {path: customers.xlsx, sheet: Grades}
sections:
  - {id: s1, title: Cost variance, table: costs, question: "Where did actual costs exceed budget?"}
  - id: s2
    title: Customer grades
    kind: transition
    table: grades
    question: How did customer grades move between quarters?
    column_roles: {grade_q1: state_from, grade_q2: state_to}
```

```bash
pineappleslide inspect --data costs.csv --data customers.xlsx           # columns, and keys that join two tables
pineappleslide compose report.yaml --plan --out plan                    # results and the facts you can cite, no slides
pineappleslide compose report.yaml --from-plan plan --out report        # the deck, from exactly these results
```

`--from-plan` does not ask the model again. It checks that every input is still the same file, calculates the results again and stops when one is not the planned one. Your own text, the section titles and their order may change. `record/provenance.json` holds the SHA-256 of every input and the versions of the engine and its packages.

Between the plan and the deck, add a `summary` that says what the sections mean together, and set `max_slides` when the report has a length to keep. Without one, the first section's headline opens the whole report. [quick-and-compose.md](skills/pineappleslide/references/quick-and-compose.md) explains when to join tables, how to order the sections and how to write the synthesis.

## What it needs

- Python 3.11 or newer.
- One of the command line tools `claude`, `codex` or `agy`, signed in, for `run` and `change`.
- Chrome, Edge or Chromium, which prints the PDF.
- The font Arial, regular and bold: the pages are measured and drawn with it. For Korean also Malgun Gothic.

| System | Browser | Fonts |
| --- | --- | --- |
| Windows | Edge is there already | Both are there already |
| macOS | Install Chrome or Edge into Applications | Arial is there already |
| Linux | Install Chrome, Edge or Chromium, so that `google-chrome`, `microsoft-edge` or `chromium` is on `PATH` | Arial is in the package `ttf-mscorefonts-installer` of Debian and Ubuntu |

Malgun Gothic comes with Windows only. Elsewhere a report in Korean needs its files `malgun.ttf` and `malgunbd.ttf`, where its licence lets you use them; reports in English are made without it. What is missing is said within seconds, before anything is asked of the model. So far it has been run on Windows only.

## Local Development Setup

```bash
python -m venv .venv
# Windows
.venv/Scripts/python -m pip install -e .
# macOS / Linux
.venv/bin/python -m pip install -e .

pineappleslide run --help
pineappleslide reachability
```

## License

MIT — see [LICENSE](LICENSE).
