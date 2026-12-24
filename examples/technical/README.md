# Questions to try

Each folder holds the raw files of one question, as they were downloaded. Nothing is prepared: `run` reads them, works out the answer, and writes and checks the report. Every file name of a question goes into the command:

```bash
pineappleslide run \
  --question "Two turbines stand in the same wind. Why does the one with the smaller generator run at a higher capacity factor?" \
  --data examples/technical/wind/2023NREL_Bespoke_3.3MW_148.csv \
  --data examples/technical/wind/2023NREL_Bespoke_6MW_170.csv \
  --out wind-report
```

| Folder | Question | Files |
| --- | --- | --- |
| `wind` | Two turbines stand in the same wind. Why does the one with the smaller generator run at a higher capacity factor? | the two power curves |
| `wind` | The wind stays the same. Why does the cheaper turbine change when only the assumed cost changes? | all four files |
| `pulse` | Can a single signal that measures the pulse also tell how often a person breathes? | the three files of record 01 |
| `raft` | An entry stands on a majority of the servers. Why is it still not committed? | `source_logs.csv` |
| `wave` | Two distant observatories recorded waves that look alike. Is that enough to say a gravitational wave was detected? | the five text files |

## Where the files come from

| Files | Source | Licence |
| --- | --- | --- |
| `wind/2023NREL_Bespoke_*.csv` | NREL turbine-models, [commit e9e4ccc](https://github.com/NatLabRockies/turbine-models/tree/e9e4ccc6a87f50c0c65d236154a2897e752c47c9/turbine_models/data/Onshore) | BSD 3-Clause, see `wind/LICENSE-turbine-models.txt` |
| `wind/source_atb_2030.csv` | Rows for land-based wind in 2030 of the [2024 Annual Technology Baseline](https://oedi-data-lake.s3.amazonaws.com/ATB/electricity/csv/2024/v4.0.0/ATBe.csv) | see the source |
| `wind/source_wind_classes.csv` | Table of wind speed classes, copied from the [ATB page on land-based wind](https://atb.nlr.gov/electricity/2024/land-based_wind) | see the source |
| `pulse/bidmc_01_*.csv` | [BIDMC PPG and Respiration Dataset 1.0.0](https://physionet.org/content/bidmc/1.0.0/), record 01. Cite: Pimentel et al., IEEE Transactions on Biomedical Engineering 64(8), 2016, [doi:10.1109/TBME.2016.2613124](https://doi.org/10.1109/TBME.2016.2613124) | ODC Attribution 1.0 |
| `raft/source_logs.csv` | Terms and positions of the log entries, copied from pages 18 to 20 of the [Raft lecture](https://raft.github.io/slides/raftuserstudy2013.pdf#page=18) | see the source |
| `wave/*.txt` | [GW150914 data of GWOSC](https://gwosc.org/events/GW150914/), doi:10.7935/K5MW2F23 | CC BY 4.0 |
