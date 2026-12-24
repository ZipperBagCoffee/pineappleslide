# Changelog

## 0.2.4 (2026-12-24)

### Changed

- Where the pages count one thing in two ways, a page that goes by one of them only is counted by the other as well, before anything is drawn, and the expert rules on what comes out. Before, such a page passed when it named its own way, also where the other way turned its picture round.
- Where the expert counts by another rule and a title or sentence of a page would not be true by it, the editor gets this as a remark that has to be answered. Before, it could stand among the things that were checked, and the page went out as it was.
- What the answer hangs on and what could be wrong, in `record/summary.md`, is compared with the finished pages at the end of a run, and the words that a page contradicts are replaced. Both were written before the pages, and a line could still give a limit that the pages had corrected since. This takes one more call to the model. A line that could not be put right is named in the same file.

### Fixed

- Words without which a statement would be false no longer leave a page in silence when it is made shorter. The model names the words that stand for them, however many, or says that they went with their statement. If it does neither when asked again, this page stays as it was before. One case is left: where pages are merged and a condition is split between two others, half of it can still be lost.
- An answer with two faults is sent back with both. Before, a picture that was gone without a reason hid that the words answering the expert stood nowhere.
- A run no longer ends with an error when the model writes the number of a remark as `²`, or gives another value that cannot be read: the model is asked again.

## 0.2.3 (2026-12-24)

### Added

- The engine calls the model through `claude`, `codex` or `agy`. `run --llm` chooses one; without it the engine takes the first that is installed, in this order. `--model` and `--effort` choose the model and how hard it thinks. The tools are started without the hooks, plugins and rules of the person, so that a report rests on the question and the data alone. Where `agy` finds its sign-in only in the home folder of the person, what is set up there for it goes along; the run and its record say so.
- Before anything is drawn, the pages are laid side by side. Two pages that count the same thing over other cases, another time or by another rule, a number that carries the answer and holds values that were filled in, measured in another way or come from other years, and an assumption that stood only in the notes are counted again on the other basis, and the page is corrected where the reading changes. Not every such place is found. `record/author/pages_0/bases.txt` shows the counts.

### Changed

- When a call to the model takes too long or is interrupted, the tool and everything it started are ended. Ctrl+C ends a run at once, also while it waits for several answers; the same command goes on from there.
- An error of the tool is told with its beginning and its end.
- While a command makes or writes a report in a folder, another one that names the same folder ends with an error that says so. Before, both wrote into one record.
- Pages grow less while they are corrected. How a number was worked out is no longer asked for on the page, a remark is answered in the place of what was not understood and not beside it, and words inside a picture count as much as those beside it.
- `export` no longer stops when only the punctuation of a description or the first letter of a word (`Flights`, `flights`) has changed. It still stops when a unit (`MW`, `mW`), a sign or a calculation has.

### Fixed

- A file of the person in a folder `unfinished_files` is no longer taken for the notes of the engine because of its name alone.
- An empty folder `figures` that stood there before a run is there again when the run is stopped.
- A unit at the end of a heading without brackets ("Power MW") is noticed where the values are in another power of ten, and month numbers over small counts are asked about.
- The sheet `Facts` no longer names a slide for a share when a table there shows only a count with the same digits, or holds the share in a column that is not shown.
- What 0.2.2 had moved aside when it was killed is put back too.
- Two records that do not say for whom they were made are taken for one report only when their pages are the same.
- The corrections of a whole round are no longer lost when the only thing missing is the reason why one picture was taken off.
- A doubt about the last of three answers is asked about too. A wish for the layout no longer takes the rounds that corrections need. Words that answered an objection are asked for when they went into the notes and the heading changed.

## 0.2.2 (2026-12-24)

### Changed

- `export` writes nothing when the numbers of a report made with `run` cannot be confirmed from the data in its record. It says what differs and ends with an error. `--no-verify` writes the files without that check. Before, such a report took the place of a good one.
- `export` writes `record/summary.md` anew, so its answer is the one on the slides, and keeps for whom the report was made.
- The sheet `Facts` has a new column: slides whose picture or table shows the same number from a table.

### Fixed in `run` and `export`

- The files of a report change places all together. When one of them is open elsewhere or the program is ended, the report that stood there is put back, at the latest by the next run. A copy that lacks the data of its report no longer takes the data of the one in the folder away.
- A folder named `unfinished_files` that the engine did not make is left alone.
- A false statement that was put right and comes back on another page, in the notes or under a new page name is asked about again, and told in the summary when nobody ruled on it.
- When the cover would go out in one version and a page in another, the reviewer sees both together and is asked once more. What stays mixed is told in the summary.
- A table or a big number whose heading names another unit than its values, a rate per another time, a unit in brackets, before the number or on the next line, and knots beside another speed are noticed.
- Data files with a short line, a remark or a line of units around the titles, or with month numbers as titles, are no longer read wrongly without a word.
- Pages that were right are no longer lost when shortening them fails, and a wish for the layout no longer ends a run.
- Words that answered an objection and are gone after shortening are asked for. A page number or a number of rows given as `true` and a cover of blanks are sent back.

### Fixed in `quick`

- The sum of several overruns has the unit of the amounts. It was shown in percent when the title was a percentage.
- A part of the analysis that was left out is told in words. Its internal key stood on the slide and was reported as a number without a source.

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
