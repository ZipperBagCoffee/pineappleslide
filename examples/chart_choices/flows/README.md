# Moves between depots and the loads to bring back

**Look for loads that leave Gwangju first.** Of the 785 pallets still missing for the way back, 550 (70.1%) start in Gwangju, and 315 of these go from Gwangju to Seoul. Seoul and Busan, the lane with the most pallets, has nearly as many one way as the other, 620 and 585, so only 35 more are needed there.

All data are made up. They are not the records of a real company or depot. The question and the names in the data are in Korean, and so is the report that comes out.

## Run

Run this in PowerShell from the project folder. It does not call a model.

```powershell
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/chart_choices/flows/question.txt -Raw).Trim() --data examples/chart_choices/flows/data.csv --inputs examples/chart_choices/flows/inputs.yaml --out examples/out/chart_choices/flows --lang ko --llm none --question-spec examples/chart_choices/flows/question_spec.yaml
```

The chart was not chosen by hand. Why it was chosen stands in `record/decisions.md` of the output folder.

## Data

A row holds the pallets moved one way in one month. There are five depots, 10 lanes and 20 directions.

| Column | Meaning |
|---|---|
| `lane` | The lane, and the depot from which fewer pallets leave |
| `origin`, `destination` | Where the pallets leave and where they arrive |
| `pallets` | Pallets moved in this direction |
| `loads_to_find` | Pallets of the other direction less those of this one; 0 where that is below 0 |

## Limits

- The data are totals of one month, so differences between days and trends cannot be seen.
- It is assumed that the same kind of truck goes both ways and comes back on the same lane. Freight rates, distances and the number of trucks are not in the data.
