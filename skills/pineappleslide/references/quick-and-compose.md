# Answer by fixed rules: `quick` and `compose`

These commands choose the statistics and the charts from a fixed catalog. They
suit a fast look at a table, a recurring report that must look the same every
time, and work without a model. A report that explains is made with `run`; see
[SKILL.md](../SKILL.md).

## Which command

| The user has | Use |
| --- | --- |
| One question on one table | `quick` (see [Fast path](#fast-path-one-table-one-question)) |
| Several questions, several tables, or their own conclusions to add | `compose` (the steps below) |

Look at the data first in both cases (`inspect`, step 1).

Both commands have a language model read the question. They call it through a
command line tool, `claude`, `codex` or `agy`; one of them must be installed and
on `PATH`. No tool is needed with a ready question spec (`--question-spec`, or
`question_spec_path` in a section) or with recorded answers (`--llm replay
--replay-dir DIR`, or `llm: replay` and `replay_dir` in a section).
In a question spec, `breakdowns` begins with the column whose values are compared
(the old and the new page), before the columns to repeat that comparison in (each
device).

### Did it answer the question?

Read the first line that the command prints and its exit code:

| Exit code | First line | It means |
| --- | --- | --- |
| 0 | `Report ready: ...` | The slides answer what was asked |
| 3 | `Not answered by this data:`, then what is open | The files are written and say what the data do show, but not that. The first slide or the limits name it too |
| 2 | An error | Nothing was made: an input is wrong |

Tell the user what is open before anything else. Often the data cannot say it:
a table of times shows how much faster the teams became, and not why. Then ask
for the data that would, or ask the question they can answer. Only what the
person asked counts, in `question`, `--ask` or `agenda`; the further questions
the engine adds itself do not change the exit code.

## Workflow: compose a report

### 1. Inspect the data

```bash
pineappleslide inspect --data path/to/data.xlsx
pineappleslide inspect --data costs.csv --data headcount.csv     # several files together
```

Lists sheets, columns, types, missing values and possible keys. `--sheet NAME`
limits it to one sheet of one file and `--json` prints JSON. Do this before you
write any YAML: column names must match exactly, and a column with many missing
values changes which questions the data can answer.

`quick` and `compose` read every file that `inspect` shows: `.csv`, `.tsv`, `.txt`,
`.dat`, `.xlsx` and `.json`. Where the file itself does not tell how to read it (no header
row, a note above the table, an encoding that had to be guessed), the output says how it
was read, under `Needs your attention`. Check that with the user. In `compose`,
`encoding: cp949` and `sheet: NAME` beside `path` settle it.

With several files or sheets it also lists the columns that could join two of
them. Read each line before you plan a join:

| It says | It means |
| --- | --- |
| `1:1`, `1:N`, `N:1` | The key is unique on at least one side |
| `N:M` | The key repeats on both sides. Joined as they are, the rows multiply |
| `no match for 25 values ... in 40 rows` | These rows would be lost or left empty |
| `(site, month)` | Only the columns together are a key |
| `plain running numbers` | Both columns only count rows. Equal numbers need not be the same thing: ask what they identify |

### 2. Agree on the questions and draft `report.yaml`

Start from the decision: what must the reader be able to say or do after the
last slide? Put the question that settles it first, and keep only the questions
that the answer needs. Agree with the user on these questions, how long the
report may be, what one row means, whether groups were assigned at random, and
which direction is good.

One section carries one message, not one number:

- A single number is a point in a related section, not a section of its own.
- A count and its share are one result. So are the two sides of one comparison.
- The same people, products or tests measured twice are `paired`. Do not stack
  them as two groups: the engine would compare them as independent samples. If
  a table cannot be paired, set `units_repeat_across_groups: true` in the section.
- Do not compare groups on the measure that defined them. That "rising" cases
  have a higher trend than "falling" ones is no finding.
- When two methods or readings should agree, ask how far apart they typically
  are in one case (`purpose: agreement`). An average difference near zero can
  hide large differences in both directions.

Then write the sections:

```yaml
title: Operating review
language: en            # en or ko
audience: executive     # executive, practitioner or expert
tables:
  costs: {path: costs.csv, row_meaning: "one department, cost category and month"}
  scores: {path: training.xlsx, sheet: Scores, made_by: prepare_scores.py}
  grades: {path: grades.csv}
sections:
  - id: s1
    title: Cost variance
    table: costs
    question: Where did actual costs exceed budget?
    column_roles: {actual_usd: outcome, budget_usd: reference}
    lower_is_better: [actual_usd]
  - id: s2
    title: Training results
    kind: paired
    table: scores
    question: Did scores improve after training?
    column_roles: {employee_id: unit_id}
    pairs:
      - {id: score_3m, before: score_baseline, after: score_m3, label: Month 3}
      - {id: score_6m, before: score_baseline, after: score_m6, label: Month 6}
  - id: s3
    title: Grade moves
    kind: transition
    table: grades
    question: How did customer grades move between quarters?
    column_roles: {grade_q1: state_from, grade_q2: state_to}
    state_order: [D, C, B, A]
```

| Section kind | Needs |
| --- | --- |
| `question` (default) | `table` and `question` |
| `paired` | `pairs`, or a column with the role `paired_measurement` |
| `transition` | `state_from` and `state_to` in `column_roles`; `state_order` from lowest to highest |
| `given` | `headline` and `points`, written by you from results of the other sections; no analysis |

- `state_order` also sets the order in which a reader expects grades. Give it
  whenever the states have one.
- Section ids are at most 11 lowercase letters, digits, `-` or `_`, and start
  with a letter.
- Paths are relative to `report.yaml`.
- The engine does not join or reshape tables. Do that in a script of your own
  and name it in `made_by`; its SHA-256 goes into the record.
  [Step 3.5](#step-35-build-one-story-join-vs-section--synthesis-guide) says
  when a join is right and how to check it.
- A section takes the same optional inputs as `quick` (`targets`, `randomized`,
  `agenda`, `causal_design`, `domain_design`, ...).

Fields that are easy to miss:

| Field | Where | What it does |
| --- | --- | --- |
| `subtitle` | report | Second line of the cover, e.g. the period and the scope |
| `purpose` | report | `present` (default) or `read`, for a deck read without a speaker |
| `max_slides` | report | The longest the report may be, cover included. Related pictures then share a slide, and the least important ones are left out. What alone answers a question stays, and the report says how many slides that needs |
| `dividers` | report | `true` puts a slide in front of every section. Default `false` |
| `checks` | report | `combined` (default) has one slide of data checks before the results, `per_section` one in every section |
| `labels` | report | Column name to reader's name with its unit, e.g. `{actual_usd: Actual cost (USD)}` |
| `names` | report | Names that hold a digit, e.g. `[Tier 2]`, so that your text may say them. Never list a result here |
| `agenda`, `agenda_mode` | analysed section | Your own sub-questions, `- {ask: "..."}`; `replace` (default) or `extend` the standard ones |
| `kicker` | `given` section | Small heading above the title |
| `source` | `given` section | Footer text, instead of the tables it cites |
| `chart_path` | `given` section | A chart of your own next to the points: a YAML file with `chart`, `data` (a CSV), `fields` and `options` |

### 3. Run the analysis first

```bash
pineappleslide compose report.yaml --plan --out path/to/plan_dir
```

This writes `plan.json` and `facts.json` and draws no slides. Read:

- each section's `answer` and `findings`: do they answer the question asked?
- `unanswered`: rephrase the question, add the missing column role, or tell
  the user that the data cannot answer it. `--plan` ends with exit code 3 too
  when something the person asked is among them.
- `checks` with status `attention`: duplicates, missing values, uneven groups.
- `facts` in each section: the ids you may cite in your own text, each with the
  value as a slide shows it.

Show the user the answers and agree on them before you go on. Step 5 makes the
report from exactly this plan.

### Step 3.5: Build One Story (Join vs Section & Synthesis Guide)

Several good sections are not yet a report. Before you write conclusions, decide
what belongs in one table, in which order the sections are told, and what they
say together.

#### When to join and when to keep separate sections

| Situation | Do |
| --- | --- |
| One question needs columns of both tables, at the same grain, and the key is unique on at least one side | Join in a Python script of your own, and name the script in `made_by` |
| Each question is answered by one table | One section per table; link the findings in `summary` and in a `given` section |
| The key repeats on both sides, or the grains differ | Aggregate to one common grain first, then join. If that loses what the question needs, keep separate sections |
| The tables describe different people, products or periods | Separate sections, and say so in the synthesis |

`inspect` lists the columns that could join two tables (step 1). That a join is
possible is not a reason to make it.

Check the join before `compose`, every time:

1. Grain: say what one row is in each table and in the result.
2. Cardinality: 1:1 or 1:N. If the key repeats on both sides, rows multiply and
   every total grows with them (fan-out).
3. Row count: the same before and after, and the number of keys without a match.
4. Totals: the sum of each key metric is the same before and after.

```python
# join_headcount.py: adds the headcount of each department to the cost rows
import pandas as pd

costs = pd.read_csv("costs.csv")          # one row per department, cost category and month
heads = pd.read_csv("headcount.csv")      # one row per department

joined = costs.merge(heads, on="department", how="left", indicator=True,
                     validate="many_to_one")        # stops when headcount.csv repeats a department
unmatched = int((joined["_merge"] == "left_only").sum())
print(f"rows {len(costs)} -> {len(joined)}, without a match {unmatched}")
assert len(joined) == len(costs)
for metric in ("actual_usd", "budget_usd"):
    assert abs(joined[metric].sum() - costs[metric].sum()) < 0.01, metric
joined.drop(columns="_merge").to_csv("costs_joined.csv", index=False)
```

A column from the "one" side now repeats on many rows. Never add it up in the
joined table: here the headcount of a department would count once per cost row.

```yaml
tables:
  costs: {path: costs_joined.csv, made_by: join_headcount.py}
```

#### Order the sections as one argument

Write one sentence first: the answer to the business question and the decision
it supports. It becomes `summary.headline`. Then order the sections so that each
one is needed for the next:

| Step | The section answers |
| --- | --- |
| 1. Context / Baseline | Where do we stand against plan, target or the last period? |
| 2. Diagnosis / Root Cause | What makes up the gap? Say "cause" ONLY if the design supports causality (random assignment, or a declared `causal_design`). Otherwise it is where the gap sits, not why |
| 3. Impact / Mobility | Who or what moved, and by how much? |
| 4. Decision | What do the results mean together, and what is done next (`given`, `next_steps`)? |

**Without a `summary` block, the headline of section 1 becomes the headline of
the entire report.** With two or more sections, write `summary`.

#### Synthesis worksheet: read `plan.json` before you write

Read `plan.json`, not the raw `facts.json`, first. `facts.json` lists every
number without saying which ones matter. Fill in one row per section:

| Write down | Where it is |
| --- | --- |
| The answer, as a slide will say it | `sections[].answer.text` |
| The one or two facts you will cite | `sections[].facts[]`: `ref` and `shown_as` |
| What the number is measured against (denominator) | `definition` of that fact, e.g. "in percent of budget_usd" |
| Population: how many, and one row of what | `rows` of the section, `n` of the fact, `row_meaning` in `report.yaml` |
| Period | The `Period covered` line in `checks`. A table without a date column has none: ask the user |
| Open questions | `unanswered`, and methods that could not run in `not_run` |
| Warnings about the data | `checks` with status `attention` |

Then read down the columns. Same population and same period: the sections may
support each other. Different ones: the synthesis says that they do not explain
each other. An open question or an `attention` that touches a fact you cite goes
on a slide as a caveat, not only in your reply to the user.

`summary` and `given` have different jobs:

- `summary` answers and decides: the headline is the decision, and each point is
  the evidence of one section.
- `given` connects: what follows from two or more sections together, or the
  tension or caveat between them.

#### Cross-section pitfalls checklist

- [ ] **Period mismatch.** The cover says "Q2" while one table covers the full
  year. Filter the table, change the cover, or state the exact window of each
  section.
- [ ] **Mixed denominators.** A share of the gross overruns is not a share of
  the net variance, and a rate per visitor is not a rate per buyer. Compare two
  percentages only when both have the same base, and name the base.
- [ ] **Implied causality.** Two tables about different populations, or groups
  that were not assigned at random, do not explain each other. Do not write
  "because", "drove" or "thanks to" between them.
- [ ] **Repetition.** The same headline or number appears in `summary`, in a
  section and in `given`, or once as a count and once as a share. Say it once,
  and give each slide something of its own to say.
- [ ] **Undefined terms.** A name of a method, group or grade that the reader
  has not met needs one plain sentence the first time it appears.
- [ ] **Plan drift.** A plain `compose` asks the model again and may read the
  question differently than `--plan` did, so a fact you cite can disappear.
  Use `--from-plan` (step 5) instead. To keep only some sections, set
  `llm: replay` and `replay_dir: <plan_dir>/record/sections/<id>/record/llm` in
  those sections. A section with its own `question_spec_path` asks no model and
  needs no lock.

In CI, or when an agent runs the command, add `--strict` to `compose` (and
`quick`): the exit code is then 1 when a check fails.

### 4. Refine the sections and write the conclusions

Fix weak sections, then add what only you and the user can say. The `summary`
below decides, and the `given` section says what the three tables cannot show
together:

```yaml
  - id: s4
    title: What it adds up to
    kind: given
    kicker: ACROSS THE THREE TABLES
    headline: "No table shows that training changed costs or customer grades"
    points:
      - "Training scores differ by {fact:s2/MTH-008.score_6m.difference} points, while {fact:s3/MTH-270.grade_q2.stay} of customers kept their grade"
      - "Two cost categories hold {fact:s1/MTH-051-of_gap@variance_by_segment.actual_usd.top.cost_category.2} of the gross overruns, and no table ties them to training"
      - "Employees, customers and cost lines are different populations with no common key"
summary:
  headline: "Explain the {fact:s1/MTH-043.actual_usd.gap_pct} cost overrun before extending the training"
  points:
    - "Actual costs ended {fact:s1/MTH-043.actual_usd.gap} above budget"
    - "Scores rose in both follow-ups, with no untrained group to compare against"
    - "{fact:s3/MTH-270.grade_q2.upgrade} of customers moved up a grade and {fact:s3/MTH-270.grade_q2.downgrade} moved down"
next_steps:
  - {action: Reconcile the two largest cost categories with their owners, because: they hold most of the gross overruns, owner: Finance}
  - {action: Keep an untrained comparison group in the next course, because: without one the score change can have other causes, owner: People team}
```

- Never type a computed number. Write `{fact:<section id>/<fact id>}`, the `ref`
  of a fact in `plan.json`; the engine fills in the value and checks it.
- Check your text against the same results, without asking the model again:
  `pineappleslide compose report.yaml --from-plan path/to/plan_dir --plan --out
  path/to/checked_dir`. `problems_in_author_text` in its `plan.json` must be
  empty.
- Say what the data cannot show, and which measurement would settle it. A
  simulation or a reuse of old records is no test of the real effect: name it.
- Say "caused" or "led to" only when the groups were assigned at random.
- Do not invent a threshold. If the user has a minimum worthwhile difference, give
  it as a target of kind `minimum_effect`, in the unit the difference is shown in
  (percentage points for a rate). Without one, the automatic next
  step says at which values the decision changes.

### 5. Generate the report

```bash
pineappleslide compose report.yaml --from-plan path/to/plan_dir --out path/to/output_dir
```

Writes the HTML, PDF and PPTX deck, `deck_data.xlsx` and `make_charts.py`.
With `--from-plan` the model is not asked again. The numbers are calculated
again from the data and must be the planned ones.

| After the plan you may change | A new `--plan` is needed for |
| --- | --- |
| Title, subtitle, section titles and their order | A question, a role or another analysis option |
| `summary`, `given` sections, `next_steps`, `names` | The content of a data file, its sheet or its encoding |
| `max_slides`, `dividers`, `checks` | `labels` of an analysed column, `language`, `audience`, `purpose` |
| Leaving a section out | A new analysed section |

When something of the second kind changed, or the results are no longer the
planned ones, `compose` stops and names every difference. Write the report to
another folder than the plan. Without `--from-plan`, `compose` makes a new
analysis.

`--no-compare` skips the format comparison and the redraw check. Use it for
drafts only.

### 6. Look at the slides and read the checks

Open the rendered slides and look at every one as someone who does not know the
analysis:

- Do the titles alone, read in order, lead from the question to the decision?
- Does each title name what was measured, in whom, and against what?
- Does each chart show the number of its title, with the unit and the total it
  is a share of?
- Is any slide nearly empty, cut off, or a repeat of another one?
- Are the limits and the next step on a slide, not only in your reply?

Checks that pass do not answer these questions. Then read `<out>/record/`:

| File | What to confirm |
| --- | --- |
| `compare.json` | HTML, PDF and PPTX match |
| `semantic.json` | The slides do not contradict each other: `passed` is true, and each warning is fixed or explained |
| `rerun.json` | `make_charts.py` redraws every figure identically from `deck_data.xlsx` |
| `needs_attention.json` | Everything the engine could not settle itself |
| `verification.md` | Every number is traced to a fact, and every text fits its place |
| `decisions.md` | Why each chart was chosen, and what was left out |
| `provenance.json` | SHA-256 of every input file, the options of each analysis, and the engine and package versions. For a report made with `--from-plan` also the plan |

`quick` and `compose` both write all of these files, `verification.md` and
`decisions.md` included. `compose --no-compare` leaves out `compare.json` and
`rerun.json`.

`semantic.json` checks the final deck as the reader gets it. For `compose` that
includes the `summary`, the `given` slides and statements of different sections
that contradict each other. It checks these rules:

1. Nothing is called unanswered that another slide answers.
2. A breakdown names a missing or excluded part, and its parts add up.
3. A mean over mostly zeros says which rows it covers.
4. "All subgroups agree" names the subgroups whose interval includes no
   difference.
5. A headline names the largest contributor, not a smaller one.
6. A lasting shift on one slide and "nothing unusual" on another are explained.
7. A period named on the cover or in the summary is the period of the data.
8. The sample size in a source line counts all rows behind the chart, not one
   part of them.

Tell the user about every finding that remains. Do not hand over a deck you
have not looked at.

## Fast path: one table, one question

```bash
pineappleslide quick \
  --question "Did the new checkout flow raise conversion?" \
  --data path/to/data.csv \
  --ask "Is the lift the same on every device?" \
  --ask "Did order value change?" \
  --agenda-mode extend \
  --out path/to/output_dir
```

`--ask` adds a sub-question in the user's own words (repeatable, order kept).
With `--agenda-mode replace` (default) these replace the standard
sub-questions; with `extend` they follow them.

Common options (`pineappleslide quick --help` for the full list):

- `--lang en|ko`: Report language (defaults to `en`).
- `--audience executive|practitioner|expert`: Controls whether diagnostic
  specialist charts appear in the main body (`expert` or when directly asked)
  or in the appendix.
- `--purpose present|read`: Presentation vs standalone reading density.
- `--randomized yes|no`: Causal wording needs `yes`.
- `--role COLUMN=ROLE`: Declare column semantics (repeatable), e.g.
  `--role arm=group --role revenue=outcome`.
- `--target MEASURE:KIND=VALUE`: Give a target, limit or minimum worthwhile
  difference, e.g. `--target converted:minimum_effect=1.5`.
- `--inputs inputs.yaml`: Supply structured study inputs (`column_roles`,
  `table_roles`, `targets`, `pairs`, `agenda`, `domain_design`,
  `causal_design`, `model_design`, `boundary_path`, etc.).
- `--llm auto|claude|codex|agy|replay|none`: `auto` (default) calls the model
  through the first of the tools `claude`, `codex` and `agy` that is on `PATH`;
  a name takes that one. Use `--llm none --question-spec spec.yaml` for fully
  offline, deterministic runs without calling an external LLM, or
  `--llm replay --replay-dir <earlier out>/record/llm` to repeat an earlier
  run.
- `--strict`: Exit code 1 when a check fails (for CI and agents).

### Several before-after pairs

One row for each team, shop or person with one column before and one after
needs no file: a question such as "How many teams got faster from October to
November?" names the two columns. The answer says how many of them went which
way, and names those that went against the others when they are three or fewer.

To set the pairs yourself, or for several of them, write `inputs.yaml` for
`--inputs`:

```yaml
column_roles: {employee_id: unit_id}
pairs:
  - {id: score_3m, before: score_baseline, after: score_m3, label: Month 3}
  - {id: score_6m, before: score_baseline, after: score_m6, label: Month 6}
pair_correction: holm       # holm, fdr_bh or none
```

The difference is always `after - before`. Add `purpose: agreement` to a pair
when two methods measured the same thing.

### Moves between states

```yaml
column_roles: {grade_before: state_from, grade_after: state_to}
state_order: [Grade 1, Grade 2, Grade 3]    # lowest to highest
```

Works for any states (grades, stages, segments). Without `state_order` the
engine reports who moved, but not up or down.

## Re-export or inspect catalog reachability

- Re-export an edited bundle. `run`, `quick` and `compose` write it to
  `<out>/record/bundle`:
  ```bash
  python <skill_dir>/scripts/run_pineappleslide.py export \
    --bundle <out>/record/bundle \
    --out path/to/new_out
  ```
- Count which catalog charts the engine can choose, and which ones the example
  cases show:
  ```bash
  python <skill_dir>/scripts/run_pineappleslide.py reachability
  ```
