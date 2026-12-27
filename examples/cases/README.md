# Example cases

Six made-up data sets with a known answer planted in each. The engine's tests use them to check that an analysis finds the planted value, that the deck states the planted conclusion, and that each field gets its standard chart. No real company, person or public data set is used.

## Run from the project root

Each PowerShell line makes a separate report. Run one line at a time so the comparisons can use PowerPoint in sequence. Read `record/verification.md` for checks and omitted pictures, `record/decisions.md` for chart choices and the Facts sheet of `deck_data.xlsx` for number sources.

### Offline with the supplied question specs

These commands use template wording. The operations case reports that the reference text needs a model. Use its replay command below to include the process diagram.

```powershell
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/product_experiment/question.txt -Raw).Trim() --data examples/cases/product_experiment/data.csv --inputs examples/cases/product_experiment/inputs.yaml --out examples/out/none/product_experiment --llm none --question-spec examples/cases/product_experiment/question_spec.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/finance_variance/question.txt -Raw).Trim() --data examples/cases/finance_variance/data.csv --inputs examples/cases/finance_variance/inputs.yaml --out examples/out/none/finance_variance --llm none --question-spec examples/cases/finance_variance/question_spec.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/manufacturing_quality/question.txt -Raw).Trim() --data examples/cases/manufacturing_quality/data.csv --inputs examples/cases/manufacturing_quality/inputs.yaml --out examples/out/none/manufacturing_quality --llm none --question-spec examples/cases/manufacturing_quality/question_spec.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/clinical_survival/question.txt -Raw).Trim() --data examples/cases/clinical_survival/data.csv --inputs examples/cases/clinical_survival/inputs.yaml --out examples/out/none/clinical_survival --llm none --question-spec examples/cases/clinical_survival/question_spec.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/operations_forecast/question.txt -Raw).Trim() --data examples/cases/operations_forecast/data.csv --inputs examples/cases/operations_forecast/inputs.yaml --out examples/out/none/operations_forecast --llm none --question-spec examples/cases/operations_forecast/question_spec.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_1.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/none/question_variants_1 --llm none --question-spec examples/cases/question_variants/question_spec_1.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_2.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/none/question_variants_2 --llm none --question-spec examples/cases/question_variants/question_spec_2.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_3.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/none/question_variants_3 --llm none --question-spec examples/cases/question_variants/question_spec_3.yaml
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/finance_variance/question_ko.txt -Raw).Trim() --data examples/cases/finance_variance/data.csv --inputs examples/cases/finance_variance/inputs.yaml --out examples/out/none/finance_variance_ko --lang ko --llm none --question-spec examples/cases/finance_variance/question_spec.yaml
```

### Replay without a live model

The example `replay/` folders hold answers for the synthetic data of these examples: how the question is read and the process of the diagram were written by hand; which facts answer it, and the sentences, were recorded from a live model; `origin` in each file says which. Replay matches the question, data profile and prompt exactly. The engine saves its calls in the output's `record/llm/` folder. To repeat a live run, use that folder as the replay directory with the same inputs.

```powershell
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/product_experiment/question.txt -Raw).Trim() --data examples/cases/product_experiment/data.csv --inputs examples/cases/product_experiment/inputs.yaml --out examples/out/replay/product_experiment --llm replay --replay-dir examples/cases/product_experiment/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/finance_variance/question.txt -Raw).Trim() --data examples/cases/finance_variance/data.csv --inputs examples/cases/finance_variance/inputs.yaml --out examples/out/replay/finance_variance --llm replay --replay-dir examples/cases/finance_variance/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/manufacturing_quality/question.txt -Raw).Trim() --data examples/cases/manufacturing_quality/data.csv --inputs examples/cases/manufacturing_quality/inputs.yaml --out examples/out/replay/manufacturing_quality --llm replay --replay-dir examples/cases/manufacturing_quality/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/clinical_survival/question.txt -Raw).Trim() --data examples/cases/clinical_survival/data.csv --inputs examples/cases/clinical_survival/inputs.yaml --out examples/out/replay/clinical_survival --llm replay --replay-dir examples/cases/clinical_survival/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/operations_forecast/question.txt -Raw).Trim() --data examples/cases/operations_forecast/data.csv --inputs examples/cases/operations_forecast/inputs.yaml --out examples/out/replay/operations_forecast --llm replay --replay-dir examples/cases/operations_forecast/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_1.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/replay/question_variants_1 --llm replay --replay-dir examples/cases/question_variants/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_2.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/replay/question_variants_2 --llm replay --replay-dir examples/cases/question_variants/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/question_variants/question_3.txt -Raw).Trim() --data examples/cases/question_variants/data.csv --inputs examples/cases/question_variants/inputs.yaml --out examples/out/replay/question_variants_3 --llm replay --replay-dir examples/cases/question_variants/replay
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/finance_variance/question_ko.txt -Raw).Trim() --data examples/cases/finance_variance/data.csv --inputs examples/cases/finance_variance/inputs.yaml --out examples/out/replay/finance_variance_ko --lang ko --llm replay --replay-dir examples/cases/finance_variance/replay
```

### With a live model

This command has the model interpret the question and write the claims. It calls the model through a command line tool, `claude`, `codex` or `agy`; one of them must be installed and signed in. `--llm` chooses one; without it the engine takes the first that is installed.

```powershell
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/cases/product_experiment/question.txt -Raw).Trim() --data examples/cases/product_experiment/data.csv --inputs examples/cases/product_experiment/inputs.yaml --out examples/out/live/product_experiment
```

## Cases

| Case | What it is | Rows in data.csv |
|---|---|---|
| `product_experiment` | Checkout A/B test: users randomly assigned to control or treatment; outcome is whether they bought, plus order value, date and device | 40,015 |
| `finance_variance` | Monthly operating cost against budget for 2025: 7 cost categories x 4 departments x 12 months | 339 |
| `manufacturing_quality` | Shaft diameter: 30 subgroups of 5 consecutive parts, with a specification | 152 |
| `clinical_survival` | Two-arm randomized trial: time to progression or death with censoring, 600 patients | 603 |
| `operations_forecast` | Weekly demand for three years, to forecast the next 12 weeks; comes with a text describing the ordering process | 157 |
| `question_variants` | Monthly revenue for 5 regions x 4 product lines x 24 months, asked three different questions | 484 |

## Planted answers

These are the values the data was generated from (`truth` in `expected.yaml`). What a data set actually holds after random noise is in `realized` in the same file.

| Case | Planted answer | Standard charts expected in the deck |
|---|---|---|
| `product_experiment` | Conversion 10.0 % in control, 11.5 % in treatment (+1.5 points); the difference is positive on desktop (+1.5), mobile (+1.4) and tablet (+2.0); order value per buyer is the same in both groups; assignment is 50/50 | Difference with confidence interval; effect by device |
| `finance_variance` | Budget USD 27.0 million; actual about 4.2 % over; cloud infrastructure (+22 %, growing from +5 % in January to +39 % in December) and contractors (+18 %, on budget until June, +36 % from July) carry nearly all of the overrun; travel and events is 15 % under | Variance waterfall from budget to actual; variance by category |
| `manufacturing_quality` | Target 10.000 mm, spec 9.950 to 10.050 mm, spread 0.010 mm; the mean moves up by 0.020 mm from subgroup 21; Cpk falls from 1.67 to 1.00, overall Ppk about 1.05 | Xbar-R control chart; capability histogram |
| `clinical_survival` | Hazard ratio 0.70 for treatment against control, the same in every subgroup (age group, sex, ECOG status); older patients and ECOG 1 do worse in both arms | Kaplan-Meier curves with number-at-risk table; subgroup forest plot |
| `operations_forecast` | Trend +2.5 units a week; yearly season of 180 units above and below the trend, peaking around 6 December; five promotion weeks 30 % to 45 % above normal; planted mean for the next 12 weeks totals 20,917.8 units | Forecast with prediction interval; accuracy against naive forecasts |
| `question_variants` | Total revenue grows about 19 % from the first to the last month; regions rank West, North, East, South, Central; Hardware has the largest share (about 38 %); Software grows fastest (2 % a month) | Question 1: line over time. Question 2: sorted bars. Question 3: part-to-whole chart |

## Files in each case

| File | What it is |
|---|---|
| `make_data.py` | Writes `data.csv` and `expected.yaml` from a fixed random seed. Uses numpy and pandas only |
| `data.csv` | The data the engine is given |
| `question.txt` | The question, one line. `finance_variance` also has `question_ko.txt` for a Korean deck; `question_variants` has `question_1.txt` to `question_3.txt`, each with two same-meaning rewordings in `question_N_paraphrases.txt` |
| `inputs.yaml` | Optional inputs under the field names of `RunInputs`: only what the data cannot tell (random assignment, what a row is, column roles, spec limits) |
| `expected.yaml` | The planted answer: `truth`, `realized`, `conclusion` (or `questions`), `standard_charts`, `planted_facts`, `tolerance`, `quality` |
| `reference.txt` | `operations_forecast` only: the replenishment ordering process in six named steps, the source for a process diagram |

## Flaws on purpose

Every data set has a few exact duplicate rows and a few empty cells, as a real export would. `quality` in `expected.yaml` gives the counts a quality check should report, counted on the file as it is (duplicate rows included). Each data set has a natural key (user, patient, month + department + category, and so on), so a duplicate row is always a true repeat. All `realized` values are calculated after the duplicate rows are removed.

## Regenerate

```
.venv/Scripts/python examples/cases/product_experiment/make_data.py
```

With no argument the script rewrites `data.csv` and `expected.yaml` in its own folder; with a folder as argument it writes there. The output is the same byte for byte on every run. `tests/engine/test_examples_data.py` checks that, and recalculates every `realized` value from `data.csv` with separate code.

`expected.yaml` is written by the script, so change the script, not the file. The numbers under `tolerance` are proposals by the example author, marked `proposed: true`.
