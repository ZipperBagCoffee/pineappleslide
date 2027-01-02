# PineappleSlide

Give PineappleSlide a question and data files. It writes a report that a colleague who is new to the subject can follow alone: what the answer is, why it is so, how we know it, and when it would be different. Everything lands in one folder:

| File | What it is |
| --- | --- |
| `deck.html`, `deck.pdf`, `deck.pptx` | The same pages in three formats. In PowerPoint titles, texts and tables can be edited |
| `deck_data.xlsx` | The table behind every picture, and the sheet `Facts` with every number: what it means, which slides use it by name, which show the same number from a table, and whether it was read from the data, worked out from it, told by the person who asked, assumed, or recalled by the model from elsewhere |
| `make_charts.py` | Draws every picture again from `deck_data.xlsx` |
| `record/summary.md` | What the report rests on: the answer, what the engine's own expert still objects to, what the answer hangs on, assumptions, doubts, checks, time and cost |
| `record/author/tests.py`, `tests.txt` | How the numbers of the answer were counted a second time in the raw data, by somebody who did not work them out, and what came out |
| `record/analysis/analysis.py` | Works out every number again from the data kept beside it |

## How a report is made

1. **The answer.** A language model reads the question and the data and writes the calculation. The engine runs it in a closed process and keeps every number with its meaning and origin. Where another sound way to work it out would give another answer, both are worked out, and the page that answers the question shows them side by side. Where the answer leans on a record that may be off, such as a gauge that drifted, it is also worked out what the answer would be then.
2. **The second count.** Somebody who did not do the calculation gets the numbers from the raw data in a way of their own: first by the same definitions, then with the choice on which the answer hangs most made in another sound way. Where the two do not agree, the cause is looked for in the data. A calculation that was changed is counted again.
3. **The pages.** The pages are the talk with which a senior data scientist would present the answer to colleagues. The cover holds the title and the date. The page after it is the summary: the answer as its title and under it up to three points of one line each, such as why it comes out so, how sure it is and when it would be another. The next one shows the whole sample in up to three numbers with pictograms, such as patients, tests and readings. Every other page makes one point: its title says it, one line under the title says what one has to know to read the page, a chart or drawing of the kind the field uses shows it on the left, and on the right stand the legend and what a reader would otherwise get wrong, in a few words. At the bottom left stands, with a pictogram, what the numbers on the page are out of the whole sample. The title says what was found, in words that somebody new to the subject understands. The title and the line under it take one line each, two at the most. A picture that needs the width has the whole page. Where the question describes steps, the page after these shows the first one on real cases. What the speaker adds, and the checks that changed nothing, go into the speaker notes. A number can only be named, never typed: the engine puts in the value, and a share always with its two counts, as in `90/200 patients (45%)`.
4. **The pictures.** Charts and drawings made for each page, in the form that shows the point best. The engine measures words that touch, run out or have a line or a dot through them, and charts that lie on each other, and whoever drew the picture reads the page with it twice, the way its readers will, and draws it again where that makes it clearer.
5. **The check.** Somebody who does not know the calculation takes the finished pages at their word and counts in the raw data. Somebody who has nothing but the pages reads each one and says in easy words what it found and how many of how many that are; a page where that does not work is wrong. An expert names what is wrong on them. Where it lies in the numbers, or something more has to be worked out, the calculation is done anew; the pages are corrected, or what is wrong is taken off. What is still called wrong after that is tested in the raw data and corrected once more where they bear it out. What is open then is told in `record/summary.md`. If the answer itself hangs on it, the report is a draft and says so: in the first line the command prints, at the top of the summary and in the corner of every page.
6. **The files.** Three formats that are compared page by page, and scripts that are run again in an empty folder and must give the same numbers and pictures.

Reports on four questions, with data files of 6 to 58 MB, took Claude 40 to 95 minutes and 32 to 55 calls to the model each, about $10 to $25 at list prices. Two on a table of 2 MB took 21 and 35 minutes, 42 and 53 calls, about $7 and $11. Several reports in a row can use up the weekly limit of an account. Two pages of a finished report were changed in 5 minutes for $0.74. Other questions, larger data and other models take more or less; Codex and agy do not tell a cost. A run that meets the usage limit of your account stops and goes on with the same command.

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
