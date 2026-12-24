# Changelog

## 0.2.1 (2026-12-24)

### Changed

- The guides and messages no longer read as if the plugin were for Claude only. Any agent or shell can start it. `run` calls the model through the `claude` command line tool, and the guides say so.
- The research notes are no longer part of the repository. The plugin never read them.

### Fixed

- The example commands in `examples/cases` and `examples/chart_choices/flows` still used the old name `run` and stopped with an error. They now use `quick`.

## 0.2.0 (2026-12-23)

`run` is a new engine. It takes a question and one or several data files and writes a report that explains the answer to a colleague who is new to the subject.

### New

- A language model works out the answer. An expert who did not do the work then tests it on the raw data with calculations of their own, and what does not hold is calculated again.
- What the pages say is counted again in the raw data before anything is drawn. The finished pages are read by a newcomer and by an expert, corrected, and the last change is read too.
- A page is a title and a picture with few words. Pictures are charts and drawings made for the content, with pictograms where they help. Details are in the speaker notes.
- `deck_data.xlsx` has a sheet `Facts` with every number: what it means, which slides use it by name, and whether it was measured, calculated or assumed. `record/analysis/analysis.py` works all of them out again, `make_charts.py` draws every picture again, and `record/summary.md` says what the answer hangs on and what is still open.
- Reads `.csv`, `.tsv`, `.txt`, `.dat`, `.xlsx` and `.json`, several files at once. Where it is not clear which line of a file holds the titles, it says how it read them.
- A run that stopped goes on where it stopped. A finished report in the same folder stays as it is until the new one is finished, and its record is kept.

### Changed

- The former `run`, one question on one table answered by fixed rules in a few minutes, is now `quick`. `compose` works as before.
- `export` also writes a report made with `run` again from its record, and calculates its numbers once more.
- `run` needs the `claude` command, signed in. A report takes far longer than with `quick`: see the README.

### Removed

- `seminar` and its examples. `run` explains a technical question from the question and the data alone.

## 0.1.0

First version: `run`, `compose`, `seminar`, `export` and `inspect`, with 425 chart kinds chosen by fixed rules.
