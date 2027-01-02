# Changelog

## 0.2.24 (2027-01-01)

### Changed

- A share stands with what it is a share of: the calculation hands over the count, the total and what they count, whether patients, hours or money, the engine works out the percentage and writes all three, as in `90/200 patients (45%)`. The workbook holds the two counts beside it. A percentage worked out from the data without them, of which nobody says what it is a percentage of, goes back to the calculation.
- Every page that shows numbers of the data says at its bottom left, with a pictogram, what these numbers are out of the whole sample, such as the patients on the chart out of all patients. The source stands at the right.
- The title of a page says what was found, in words that somebody new to the subject understands.
- Somebody who has nothing but the finished pages reads each one and says it again in easy words: what it found, and how many of how many that are. A page where that does not work, or with a percentage of which they cannot tell what it is of, is wrong and is corrected. One more call to the model for it, and another one each time pages were corrected.

### Fixed

- Two charts of one picture that lie on each other, so that one hides the other, go back to whoever drew them. Until now charts were not measured against each other.

## 0.2.23 (2027-01-01)

### Fixed

- `--llm agy` uses the account you are signed in to. The engine starts `agy` with an empty home folder, so that your rules and plugins stay out of the report; on a computer that still keeps an earlier sign-in, `agy` went on with that other account there, and with its usage limit. Where the two are not the same, the engine now takes your own home folder and says that your setup goes along.

## 0.2.22 (2027-01-01)

### Changed

- The skill begins with the three steps that are skipped most easily: say how long a report takes and how much usage, before it starts and again when it runs; show the plan where the user can be asked; look at every page when it is done and write one line for each into `page_check.md`, what the picture shows and whether the words on the page say the same.
- The skill and the README also say what reports on a small table took: 21 and 35 minutes, about $7 and $11.

## 0.2.21 (2026-12-31)

### Changed

- The calculation doubts the records as well as its own choices: where the answer leans on one that may be off, such as a gauge that drifted, it works out what the answer would be then and whether the data speak for or against it, and the page that settles the question says so.
- The page after the cover is a summary: its title is the answer, and under it stand up to three points of one line each, such as why it comes out so, how sure it is and when it would be another. The answer first showed up on the page that settles it, near the end.
- The page after the summary shows what the answer rests on: the whole sample in up to three numbers with pictograms, such as patients, tests and readings, and how much of it was used. The pictograms have one height, stand on one line and have their words centered under them, all of it in the middle of the page.
- The picture of a page stands on the left. On its right stand the legend, with the colors that the report uses for these things on every page, and what a reader would otherwise get wrong, in a few words. A picture that needs the width, such as a long time series, has the whole page.
- One line under the title says what one has to know to read the page, such as what was measured, where and over which years. The title and this line take one line each and two at the most; what takes more goes back to whoever writes the pages. How something was worked out goes into the speaker notes.

## 0.2.20 (2026-12-30)

`run` settles what the answer hangs on before the report goes out, and its pages are made to be read once, from the top left to the bottom right.

### Changed

- Where another sound way to work out the answer would give another one, both are worked out. The page that settles the question shows both, each named by the assumption that sets it apart, and claims no more than holds for both.
- The answer is counted a second time by the same definitions, and then with the choice on which it hangs most made in another sound way. A calculation that was changed is counted again.
- What the check finds wrong in the numbers goes back to the calculation, and the pictures that stand on it are drawn again. What is still called wrong after the correction is tested in the raw data and corrected once more where they bear it out.
- A report whose answer stays unsettled is a draft. It says so in the first line that the command prints, at the top of the summary and in the corner of every page.
- The page that settles the question shows the answer first and says what would change it.
- The pages say why the answer comes out as it does, as far as that is known, and not only how it was got and how sure it is. A page rests only on those before it.
- What one has to know to read a picture stands over it, and what one would ask after it stands under it, in one short line. A picture answers one question; a further question gets its own page. One quantity is counted in one direction on all pages.
- Whoever draws a picture knows what stands around it, and looks at the whole page with the picture in it instead of at the picture alone.
- What stands out in a chart is the part of the data that the title is about, seen against the rest, and the phrase that says what it means. A number stands inside that phrase and not by itself in large type. A chart that would need an explanation is drawn in a simpler form.
- Measures, groups and methods are named with the standard terms of the field from the calculation on.
- A report takes longer: 40 to 95 minutes and 32 to 55 calls to the model on four questions with data files of 6 to 58 MB, where the version before took 30 to 58 minutes and 33 to 45 calls.
- A plan made with an earlier version is worked out anew when the report is finished with this one, because the instructions have changed.

### Fixed

- Tables of results with up to 40 rows are shown whole to those who write and check the pages. They saw only the first rows, and a group in which the answer was another one could be missed.
- A plan of pages in which the name of a number stands in braces where the bare name is wanted is taken as it is meant. The whole plan was sent back.
- A line that begins with a letter such as j, which reaches a little to the left, no longer counts as standing outside its box.

## 0.2.19 (2026-12-29)

`run` now knows who speaks to whom: a senior data scientist presents the answer to a technical question to colleagues who are new to the analysis. It was tried on eight questions from eight fields.

### Changed

- The analysis is worked out the way an expert of the field would. It also computes what colleagues need to accept the answer: whether a first look at the data misleads, what else could explain the result, how sure the answer is, whether it holds in every part of the data and in the latest, and what would change it.
- The cover holds the title and the date, nothing else. The answer is the title of the page that settles the question, and says what to do where that was asked. In one or two sentences it is also in the speaker notes of the cover.
- A page makes one point, with one chart or drawing over the whole page, and with two only where one has to see them beside each other. Under it stands at most a short line, where a reader would have to ask. Lists that one looks up are in the workbook and not on a page.
- Whoever writes the pages picks the kind of chart that the field uses, and no longer from a short list of general charts.
- Whoever draws a picture looks at it twice and first says what can go. What was asked for by the check of the finished pages is not taken out again.
- A report takes somewhat longer: 30 to 58 minutes on four questions with data files of 6 to 58 MB, where the version before took 24 to 51.
- A plan made with an earlier version is worked out anew when the report is finished with this one, because the instructions have changed. Finished reports of earlier versions can still be changed and exported; they then have the new cover, without a date.

### Fixed

- Words in a picture with a line, a dot or an edge running through them are found, and the picture is drawn again. It was only a remark that nobody had to follow. Tilted words and the numbers of the axes are not measured for this.
- Words cut off at the left or right edge of a picture are found.
- Words in a picture are as wide in the finished file as they were measured. They could come out 3% wider and touch what stood beside them.
- A number that came with the question is marked as told by the person who asked. It was marked as recalled from elsewhere.
- Numbers that were given or assumed as whole numbers are written without decimals.
- A number from general knowledge no longer names a source that nobody looked up.

## 0.2.18 (2026-12-28)

### Fixed

- A finished report that holds a typed number opens again and can be changed and exported. The summary names each such number, since nobody has checked where it comes from. When a page is changed, a fault that was on another page before does not go back to the writer.
- When a plan cannot be changed as `--change` says, the plan stays as it was, and the next run goes on from it. The change stayed on record, and every later run failed at it again.
- When the second count of the answer fails, the count of an earlier answer no longer lies beside it.
- Tables and columns whose names hold two underscores in a row, such as "temp__c", can be used in the calculation and in the pictures.
- `quick` and `compose`: when the question asks for a part of the data, the first page and the cover give the number and the dates of the rows that were used. They gave those of the whole file.
- `quick` and `compose`: a next step about the difference inside one group names the group. When one group is unclear by itself but the groups do not clearly differ from each other, the step says to take one decision for all of them.
- `quick` and `compose`: the source line of a picture of several groups counts the rows of all of them, also when the title is about one.
- `quick` and `compose`: where a difference could still be zero, the next step says to hold and no longer asks for more data. Often there was enough data, and the difference was small. When the interval lies within the margin given with the question, the step says to treat the groups as equal.
- `quick` and `compose`: the title of a mean over all rows no longer speaks of a part of them, such as buyers, when the zeros of the others are in the mean.
- Descriptions, comments and help texts that said something the engine does not do are corrected.

### Changed

- A text beside a picture has no heading of its own any more. In a trial with two questions the headings mostly said once more what the text or the title said.

### Removed

- Options and option values of charts that no picture ever showed: each was either refused or read by nothing. The pictures stay as they were.
- The settings and packages for tests in `pyproject.toml`. The tests are not part of what is published.

## 0.2.17 (2026-12-28)

Every check of `run` had left a rule behind, and every reading of the pages added words to them: in a trial the words in one picture grew from 24 to 61 between its first drawing and the finished report. This version takes the rules and the rounds away. The pictures explain, and words are only for what matters. The question of that trial took 96 minutes and 106 calls to the model before, and 16 minutes and 18 calls now.

### Changed

- The instructions to the model are a tenth as long. They say what is wanted and how the engine is used. How to explain, draw and count is left to the model.
- The finished pages are checked once: what they say is counted again in the raw data, an expert names only what is wrong, and it is corrected or taken off. What changed is counted and looked at once more, and what is wrong still stands in `record/summary.md`.
- The numbers of the answer are counted once more in the raw data by somebody who did not work them out, and whoever did sees both before the pages are written.
- Whoever draws a picture looks at it once and may take another form. What the picture shows decides, not how plain it is.
- `--audience` reaches whoever draws the pictures and the expert who checks the pages.
- A table for a picture holds up to 20,000 rows, so that some thousand cases can be drawn one by one. The limit was 6,000.
- A plan made with an earlier version is worked out anew when the report is finished with this one, because the instructions have changed. Finish it with the version that made it, or read the new plan. Finished reports of earlier versions can still be changed and exported, unless a slide holds a typed number with a sign, such as "+5 days": that is refused now.

### Fixed

- With Python 3.11 every `run`, `change` and `export` of such a report ended with an error when the files were written. It needed 3.12.
- A number typed with a sign, such as "+5 days", passed for a part of a formula and stood on a page unchecked.
- What was said to a plan with `--change` was calculated, but the second count of the answer before stayed beside it.

### Removed

- The expert who was asked what is wrong with an answer. There was always something, and a plain answer came back with conditions, a yardstick of its own and pages about them.
- The three rounds in which a newcomer and an expert read the pages and an editor answered them, the shortening after each round, and the lists of words that had to stay.
- The reader who saw only the picture, and the vote between two versions of a picture or a page.
- The comparison of how every page counts, the search of the speaker notes for what the pages leave out, and the last alignment of the summary.
- The repeat of the analysis with minutely shifted numbers, which showed a count that hangs on rounding, and the search for other rules by which the same thing could be counted.
- Limits on the number of pages, facts and columns, on the length of a title and on how pages are arranged, the labels a page had to carry, and the line above each title.
- In the workbook: the forms that were weighed for a picture and the reason for the one that was taken.

## 0.2.16 (2026-12-27)

### Fixed

- Where a question describes a method in steps, the report of `run` shows these steps in their order and begins with the first one, on real cases out of the data. A question that asked to put readings in order of time and to draw a line through them got a chart of slopes against errors, and nobody saw what one of its dots was made of: how something is worked out counted as a detail for the speaker notes, also where the question had asked for it.
- The title of a page says what its own picture shows. It could give the result of another count, laid over a picture with other axes. The expert who reads the pages now hears what somebody took from each picture without its title.
- A page that the question does not ask for, and without which a reader can still say why the answer is so, is no page any more. What a stricter rule, another model, another setting or a part of the records would give had a page each; now a few words beside the answer say it where the answer turns with it, and the rest goes into the notes. At most one check has a page of its own. A limit that a picture draws says where it comes from.
- A picture that somebody could only read with an effort is drawn again. That had been noted, and had no consequence when whoever drew the picture found nothing to change. Of two sound versions that show the same the one that was understood at once stays, and `record/summary.md` names every picture that still takes an effort.
- The answer on the cover stays one sentence to the end. The last correction before a report goes out could turn it into four or five, with the assumptions and checks behind the number; these stand on the page whose picture shows the answer.

### Changed

- The instructions no longer recommend a curve through all percentiles for showing how cases are spread; every case, or how many fall into each step, needs no explanation. The chart is still there for whoever wants it.
- `change` drops the remark that a picture was hard to read once the picture has been drawn and read anew.

## 0.2.15 (2026-12-27)

### Fixed

- `quick` and `compose` compare what a question compares. "Did the new page help mobile visitors as much as desktop visitors?" was at times read as mobile against desktop instead of the new page against the old one, and the report said that the data could not answer it. The engine compares the values of the column that is named first, and the model that reads the question had not been told so.
- The first page of such a report says the answer: whether the difference clearly varies by device, the difference in each group, and a next step that follows from it. It gave a count of statistical tests ("0 tests showed subgroup differences") and advised to check whether the measure stays near 0.
- Where a difference is clear in some groups only, or in none, the title names the groups instead of counting "subgroups that matched". Two groups with the same difference are both shown, and a value that two columns share ("Yes") is told with its column.

### Changed

- The instructions for reading a question are longer by one rule, so answers recorded with an earlier version (`--llm replay`) no longer fit and have to be recorded again. The stored answers of the examples are renewed.

## 0.2.14 (2026-12-27)

### Changed

- Five comments that did not fit the engine as it is are corrected or gone. Three said that seven charts cannot be drawn, which all can be; one named an example that is not explained anywhere; one said that contrast is checked after drawing, while it is taken care of when a picture is drawn. Reports come out as with 0.2.13.

## 0.2.13 (2026-12-27)

### Fixed

- Where a report advises a trial, the page tells both results: the one that says the answer was right and the one that says it was wrong, and what one does after each. The page could name only the first.
- When `change` takes a page out or moves it, whoever reads the pages last hears the slide numbers of now. They heard the old ones, and an objection that was already open could be listed twice, once under its old number. A line about how the pages were checked that names a slide by its old number says so.

### Changed

- Comments, docstrings and descriptions in the registry say why something is so and which public source it rests on. They named internal notes that are not part of this repository.
- Fields of the registry that held such notes, and the prose of the method catalog that no code reads, are gone. So are files that only the tests of the engine read: the expected answers of 66 example cases, a list of chart names, a checklist for diagrams, and the sample data and the tool (`slideengine.charts.gallery`) that drew one example of every chart.

## 0.2.12 (2026-12-27)

A report came out after two hours, and whoever got it could take it or leave it: the assumptions were seen at the end, a wish about one page meant a new report, and a table in PowerPoint was a picture or a heap of loose texts. This version lets the reader step in: before the pictures, page by page afterwards, and in PowerPoint itself.

### Added

- `run --plan` stops before anything is drawn. It shows the answer, what it hangs on, what it assumes and the titles of the pages, and keeps them in `record/plan.md`. The same command without `--plan` goes on from there. Without the option nothing stops.
- `run --change "..."` says what is to be otherwise in that plan. Only what it touches is worked out again. What was said stands in `record/summary.md`. Where it could not be worked in, the command ends with an error and shows no plan with the old numbers.
- `change --report FOLDER --page 4 "..." --out FOLDER` changes chosen pages of a finished report. Where the data speak against a wish it is not carried out, and whoever reads the pages last says whether that is right. Another page changes only where it would be false beside them, and the output says why. The pages that nobody touched are compared with the old ones, pixel by pixel and shape by shape in the PowerPoint file, and the output says which are the same.
- What would turn the decision stands on the page that advises, with the number at which it turns. Whoever reads the finished pages last looks for it. The engine could find it before and still leave it off that page.
- `record/summary.md` names what the engine's own readers still object to right after the answer, the gravest first, with the slide numbers of the finished report. It stood near the end, and some lines named the number that a page had had before.
- `export --strict`: exit code 1 when a check fails, as for `run`.

### Changed

- Every slide of the PowerPoint file has a real title, and a table is a real table: cells can be corrected, rows added, and a longer text makes its row grow. The slides look the same.
- What is only words and numbers in rows and columns is written as a table and no longer drawn as a picture. Such a table could be drawn over and over.
- `run --strict` also ends with exit code 1 when the engine's own expert still calls something on a slide wrong or not shown. Scripts that use it will see that code more often.
- Every page that the engine's expert corrects at the end is looked at once more, beside what it was, also where only its words changed. It was so for pictures only.
- `quick` and `compose` read the same files as `run`: `.tsv`, `.txt`, `.dat` and `.json` too, a csv with semicolons or in another encoding, a table below a title row. Where the file does not tell how to read it, the report says how it was read. Repeated and unnamed columns get a number instead of stopping the command.
- The speaker notes stand in `deck.html`, closed, below each slide. Whoever passes on only the html passes them on too. They are not printed.
- The browser is found on macOS and Linux as well. A browser or a font that is missing is named within seconds, before anything is asked of the model, and no longer after half an hour. English reports need no Korean font.
- The `claude` tool no longer writes each prompt into a cache that nobody reads. The same prompt cost $0.30 with it and $0.15 without.

### Fixed

- A number for which the analysis did not say where it comes from was shown as worked out from the data. It goes back now.
- The title of a page stood on the line below it. It has as much room below as above now.
- On macOS the limit on memory is left out: the system refuses it, as others report, and every calculation would have stopped there. The limit on time stays.

### Known

- macOS and Linux were not tried. What the engine asks of the system there was simulated on Windows.
- A report that is made again with `export` gets the new place of the title on its pages. In a report of `quick` or `compose` made with an earlier version tables stay loose texts.
- The check of the formats can report a title line that begins with "j", whose hook reaches a pixel out of its box. With `--strict` that ends with exit code 1.
- Where a report advises a trial, the page can name the result that would confirm the answer and leave out the one that would speak against it.
- When `change` takes a page out or moves it, an objection that was already open can be listed twice, once under the old slide number.
- Recorded answers and plans of earlier versions have to be made again.
- What is listed as known under 0.2.11 still holds.

## 0.2.11 (2026-12-27)

`quick` and `compose` gave numbers that were right and did not answer the question, and called the report ready. Eight teams were timed in October and in November. Asked how many had become faster, and whether any had not, 0.2.10 gave the mean of October as the answer. That team D had become slower stood nowhere. Six questions of this kind were put to 0.2.10, and none of the six was answered. `run` is not changed by this version.

### Changed

- The model that reads the question now reads the list of calculated facts too. It names those that answer the question, and says what none of them answers. It chooses facts and writes no numbers. The title of the first slide, its cards and the first chart follow from that choice; `record/answer.json` keeps it (`compose`: `record/sections/<id>/answer.json`). Without a model the main result of the analysis is the title, and no longer a number that was needed on the way to it.
- What the data cannot answer is said before anything else. "Why did the teams get faster?" cannot be told from two columns of times. The first line of the output says so, and so does the first slide, or the slide of limits where only a part stays open. The files are still written, with what the data do show, and the command ends with exit code 3. An automatic run that takes every code but 0 for a failure stops there, which is what the code is for. Only what a person asked counts, and not the further questions of the engine itself.
- A question about the same teams, shops or people before and after names the two columns, and no file with pairs is needed. The answer says how many went which way ("6 of 8 teams got faster"), and names those that went against the others when they are three or fewer, in the text and in the chart.
- "Why did the share of jobs done on time fall?" is answered as far as the table can: how much of the change comes from a different mix of jobs, and how much from changes within each kind of job. For a total, the change is split into what each category adds. A waterfall chart shows the parts, and they add up to the whole change.
- With a model, a single number that is no part of the answer gets no slide of its own.

### Fixed

- A question about a median, a minimum or a maximum is answered with that value for every period or group. It was answered with means, which can say the opposite: in one table the median rose from 11 to 21 while the report said that it had fallen.
- "Which machine has more defects per part?" is answered with the two means. A column of a few whole numbers, such as counts from 0 to 7 or a score from 1 to 5, was taken for names, and nothing could be measured in it.
- Rows that are equal are counted when no column tells the rows apart. Of 200 measurements in a table of two columns most were taken for copies and removed. In a table with an identifier copies are still removed, also where a file holds all of its rows several times over, and the data page says which of the two was done.
- A column of yes and no could stop the command with an error. It gives the same results as one of 1 and 0 now, and the report says which word counts as 1.
- A chart is no longer left out of the report because it rests on few rows, where it is the one that holds the answer. The main chart that holds the answer has it as its title, and an interval of a difference is no longer titled with the mean of one group.
- How much something changed from one period to another is drawn between the periods. It was one large number that repeated the title, with an unfilled label ("Difference in {name}") where the column was called `minutes`.
- The card of the mean or the median of one group counts the rows of that group. It gave the number of all rows.
- A comparison of survival says so when the new group fares worse ("was shorter with ..."). That sentence was refused, and a bare hazard ratio stood in its place. A lower hazard is no longer written as a lower survival.

### Known

- The questions to the model have changed. Answers recorded with an earlier version (`--llm replay`) and plans made with one (`--from-plan`) have to be made again.
- The model can choose a fact that is not the best answer. The numbers are checked as before; whether a fact answers the question is not.
- A failed check of the numbers still ends with exit code 0 unless `--strict` is given.
- What is listed as known under 0.2.10 still holds.

## 0.2.10 (2026-12-26)

A report made with 0.2.9 drew a distribution as two dots, although the data held many percentiles. The forms that had been weighed were alike, the comparison for which one was chosen was not in the finished picture, and a picture that was hard to read passed. An investigation of 54 finished pictures of six reports found the same: the reason for the form was not, or not whole, true of 20, a spread that the data held was lost in 13, 14 had been weighed against a form that stood there only to be turned down, and 18 gave their point only after some effort to somebody who saw nothing else.

The case that was reported, a question on two tables of percentiles, was made again from the beginning. All eight percentiles stand in the finished chart. A reader outside the engine, who saw only the six pictures, took the right point from each of them, from four at once and from two tables about the uncertainty of the numbers with some effort.

### Changed

- The form of a picture is chosen by what the eye has to compare and by what one row of the data is. The forms that are weighed show this comparison in different ways, and each is one an expert would draw. A spread is drawn whole: every case, how many fall into each step, or a curve through all percentiles.
- Whoever chooses sees the charts of the catalog, by what one compares in them and with how much data each is for: a beeswarm for 20 to 300 cases in each group, for example. Until now only `quick` and `compose` read them. None of 265 pictures in 31 reports made with `run` was a box plot or a beeswarm, and nobody had weighed one. The list reminds and does not bind: a picture may still be composed freely, and a chart that mostly one field uses can stand in a report of any other.
- The analysis keeps for the pictures what they need: not the mean of a group alone, but its cases, narrow steps or all percentiles.
- Making a page shorter takes off words, and not the data in which one sees the point. The same holds for corrections: in a trial a chart of eight percentiles went down to five, three and two in three rounds, because a reader could have done without some rows, though everybody who saw the chart alone had understood it at once.
- A chart says how much of the whole it shows: "95 of 339 failures", "71% of 4,120 bookings, one in nine of all". It stands once, beside the name of what the chart singles out. Of 22 charts of data in four recent reports 12 did not say it. The numbers had been worked out, and shortening had moved them to the notes.
- Every picture has a reason: what one compares in it. Whoever draws it knows the reason and the other forms. A picture that becomes another one gets another reason. The sheet `Index` of the workbook holds what was drawn in the end, and why.
- Somebody who sees nothing but the finished picture, neither its title nor its plan, says what they compared and what it tells them. Where they missed the point, it has to be drawn anew, in another form if the form is the reason. A picture that is still not understood in the end is named in `record/summary.md`.
- In the first minutes the engine names the records that are not in the data and would settle or show more, such as single requests where it was given percentiles. They stand in `record/summary.md` too.
- The guidance for whoever calls the engine says which data to hand over: the records as they were recorded, one row for each case, and not averages, percentiles or counts by group; what to do where they are in a database or are very many; and that numbers one has worked out oneself do not go into the question or the context. Three agents were given a database of 9 million requests. With the old guidance two handed over nothing but counts by group; with the new one all three handed over single requests.

### Fixed

- `run` no longer loads the statistics library of the older commands, which it does not use. Where Windows blocked a file of that library, no report could start.
- `run` starts on Python 3.11 again. Since 0.2.1 a line of the engine could only be read by Python 3.12 and later. It was found by reading; there was no Python 3.11 at hand to try it.
- A picture that should become another one, and could not be drawn as such, keeps the description and the reason it had. An empty picture no longer takes the place of a drawn one.
- The cover says first what the data show and then what they leave open. Round by round of careful corrections had turned a right answer into "We can't tell".
- An analysis with a few numbers too many is no longer lost. Its own code used to stop over the limit and left nothing of its results, three times in one trial.

### Known

- The last changes, how much of the whole a chart shows and the last words on keeping its data and on the cover, came after that report. They were tried on single steps of three reports and on four charts drawn anew, and not yet on a whole report.
- A drawing that explains how something works, and shows no data, can leave somebody who sees nothing else unsure which question it answers.
- When a report made with an older version is exported again, the sheet `Index` calls the form that was planned the one that was drawn.
- Of what is listed as known under 0.2.8 and 0.2.9 the rest still holds.

## 0.2.9 (2026-12-26)

### Fixed

- Making a page shorter no longer takes off words that its reader needs. Whoever shortens it asked only of the old page what a newcomer would miss, and then left out of the new picture what they did not miss themselves. Now the page is read once more as it is left, by the eyes of somebody who never saw the old one: do its words tell what each part of the picture means for the question, of how many a number is, and on which assumption it hangs, where another one would change it much?
- An assumption that would change a result stands at the number or in the title, and no longer in the source line alone, where hardly anybody reads it.

The step was asked again with recorded pages of three reports. An assumption that had stood in the source line alone came to its number in four answers of four, and what two scenes mean for the question was written on the page in three of four. The pages of two reports became no longer (600 words for 620, and 756 for 766), those of the third by up to 24 words on 426.

### Known

- This was tried on the step that shortens the pages, and not yet on a whole report with its pictures.
- One answer in thirteen named another page by its internal name in the description of a picture, where it could be drawn as a label.
- What is listed as known under 0.2.8 still holds, apart from the words that shortening took off.

## 0.2.8 (2026-12-26)

An investigation looked for what in the engine is more than it needs to be: small matters taken for big ones, rules made for one case, work done twice, and instructions that hold the model back. This is what came of it.

### Changed

- One question decides about every remark of a reader or an expert: would somebody who trusts the pages answer wrongly, be unable to say why, or do the wrong thing? What is false always goes or becomes right. Everything else stays as it is. The instructions for the editor, who used to be told how to meet each kind of remark, are a quarter shorter. In six earlier reports most of the words that they brought onto a page were taken off again later.
- Before anything is drawn, a newcomer reads the pages in words and names those they could do without. Before, such pages were drawn, read and counted, and left the report only then.
- All pages are made shorter once, after the second reading, and no longer a second time after the third, when nobody was left to read them all.
- A report ends when its question is answered. A last page on the method is no longer required, and an assumption that would change the answer stands where the result stands that rests on it. A report on what happened gives its reader no tasks. Two pages can be a report.
- A report that advises a trial advises one, the simplest that settles what matters most: one change against what is done today, one thing that is counted, one point at which it is decided, one sign to stop before that. More only where the question asks for it or harm would go unseen. Where records that the person has can show it, no trial is needed. For something that happens or not, it is decided after so many cases on both sides together and not after so many days or tries, so that the trial also works where it is rarer than in the data. With 0.2.7 a trial was worked out for each part that is decided separately, and two reports grew to 12 and 15 pages. What could come after it stands in the notes.
- The expert who looks last adds words only where something is false without them, and names the rest as open. A sign to stop by or a way to measure a saving that nobody worked out is no longer made up at this point: a word on the page says that it is open.
- The advice stays the one whose gain was counted. Where a word makes it take in others, or more or fewer, than were counted, the gain is worked out anew, or the word is another one.
- A group that was set aside in the calculation, and that a reader would count in, is named in the answer on the cover.
- The expert who reads the pages also looks for a picture that draws all of one kind and only some of another, such as every failure and a seventh of the sound runs, and does not say so.
- Answers are no longer sent back for their form: a year in the name of a source, a number with a word behind it ("4 of 20"), a cover that is no longer than before, a page that goes together with its pictures, words quoted a little otherwise.
- A picture stays when only the description of it changed and it already shows that.

### Fixed

- A report with more pages than allowed could not lose one: whoever was to correct it was not asked for what takes a page out.

### Removed

- The checks for a wrong unit beside a number and for numbers typed into the code of a picture. In more than 6,000 recorded calls to the model they had found nothing that was wrong, and all 25 numbers that one of them named were right. A number in a picture that belongs to no fact and no table is still named to the model.
- The repair of report folders that a stopped run of 0.2.2 had left half moved. Those of 0.2.3 and later are still put right.

### Known

- The page that tells how a trial goes still holds much at once: when to begin, when to stop and when to decide.
- A trial that shows no effect leads back to today's way, although it says little where the change helps less than was worked out.
- An editor may still make a rule a little wider than the one whose gain was counted.
- A wrong unit beside a right number, such as MW for kW, is no longer noticed by the program. The readers and the expert may still see it.
- That a trial is decided after so many cases was tried on the analysis of three questions, and not yet on a whole report.
- Making a page shorter can take off the words that say what its drawing means for the question, or that a number rests on an assumption. It happened on three pages of one report in four, and nobody who read them later put the words back. They still stand in the speaker notes and in `record/summary.md`.
- A report can still hold a page on a question nobody asked. One of four did, and had nine pages where 0.2.7 had made six, each with a little less on it.
- A year in a source line that is followed by the name of something counted ("1854; houses") is still taken for a count and sent back once. That costs a call to the model and changes nothing in the report.

## 0.2.7 (2026-12-25)

### Changed

- A page wants one thing of its reader. Why something is right and what to do are different pages, and the picture of a page that advises something is the doing itself, step by step, instead of a chart with a list beside it. Where the question only asks what happened, no page is to give instructions. An editor may split a page that wants two things, and it is not merged again when the pages are made shorter.
- That a page is too much at once is a remark of its own, which the editor has to answer in every reading by taking something away. Before, it stood among what only slows a reader: later readings did not pass it on, and three readers in turn said it of a page that then went out so.
- The first reader goes through what the report advises with nothing but the pages. Where a wrong guess would do harm or spoil the result, such as whether a trial is split by tool or by run, the page says it, or says that it is open. No limit is made up for it.
- What the first reader could not answer, and what they say of the report as a whole, goes to the editor along with every later edit.
- Whoever puts words onto a page says what goes for them. Whoever looks for what only the speaker notes say knows what was taken off the pages and why, so that it does not come back without a reason.
- Somebody new reads all pages after the last edit, and what changed is always counted again in the raw data. A picture that still shows something false is drawn once more and set beside the old one, and the better one goes out. Before, no picture could be changed at this point, and the report went out with a note on it that the readers of the slides do not see.
- Whoever sets two pictures side by side also rules on what was objected to there, and what was objected to before the last edit is ruled on even where nobody names it again. Where a picture cannot be drawn at this point, the pages whose picture was to be another one go out without their last correction, and the others with it.
- The one number that carries the answer says how much it is of the whole, or how wide its range is, where a reader would otherwise expect far more of it.
- A trial is worked out for each part that is decided separately, and by what can be given the one or the other as a whole.
- A number that the model knows from elsewhere and nobody looked up is marked as such in the sheet `Facts`, in `record/summary.md` and on its page. It takes the place of nothing the data can show.
- What one reader after the other stumbles over at the same place gets an answer, also when it only slowed them, and that answer is not taken off again when the pages are made shorter. Whoever corrects the pages, and the expert who looks last, also set what the last reader takes for the answer beside the facts, part by part of the question. Before, such remarks went to nobody after the first reading, and a report could go out whose readers all gave the same wrong answer to a part of the question.
- The expert who looks last sees and can correct every page, not only those that the last edit changed, and puts what a reader needs onto the page, in the place of something else, and not into the source line or a note to the person who asked. What only a correction had settled is open again where that correction cannot go out.
- Making a page shorter no longer makes it vaguer: "after 20 evenings" does not become "after some evenings", and what was put there because a reader had stopped goes only together with what had stopped them.
- Whoever tries what the report advises does it with one made-up case close to a limit and its numbers. So a missing step from what one reads off to the limit on the page, or two pages that say different things for the same case, come out.
- What a change brings is tested as hard as the finding: it could also have come out as nothing, its own price stands beside that of the other choices, a wait that only one choice needs is laid on that one alone, and where the data cannot tell why it should work, the page says what the field knows and calls it that.
- The sheet `Index` of the workbook names all forms that were weighed for a picture, each with its reason. Before, it gave one reason, which could belong to a form that was not drawn.

### Known

- A report that advises a trial has become longer and takes more time and calls than with 0.2.6: 12 and 15 pages in two of the three measured runs. Its pages on how the trial goes hold when to start, when to stop and when to decide in one picture, which is a lot to take in at once.
- Whoever looks last may still add something to do to a report that was only asked what happened.

## 0.2.6 (2026-12-25)

### Changed

- A report that advises something says on its pages what somebody needs who does it: what changes and what stays as it is, by what one sees that it does harm, when one can stop and when it is decided. Before, only what would turn a decision came from the speaker notes onto a page, so a page could say "try it" while only the notes said when to stop. It takes the place of something the reader can do without, and an editor no longer takes it off again because somebody who only wants the answer did not need it.
- Whoever counts again in the raw data what the pages say also tries the ways of counting that are as good and that no page shows, such as bookings in the place of nights, and gives the range of the one that comes closest to turning.
- All pages are counted again in the raw data before the third and last reading, and not only what changed after it. Before, that the first comes second by another count could come out after the last edit, when no picture is drawn anew.
- Where whoever looks last finds something that only another picture could show, the title claims no more than the picture and the count bear out.

## 0.2.5 (2026-12-25)

### Changed

- Pages carry fewer words. What holds for the whole report, such as which cases are in or how early "early" is, is said once under a short name, and no page explains it again. A picture has no heading of its own, since the title of the page says what it shows. After the last two rounds of corrections all pages are made anew, not only those that were just changed: every round left something on them, and nobody saw what had added up.
- What the speaker notes or the conditions of the answer hold is set beside the pages in every reading, in a question of its own: is there anything by which a reader would do something else, or tell the opposite? The editor has to answer it, and after the last change it is asked once more. Before, the expert was to look for this along with everything else, and the point at which a gain is gone, or results that came out the other way, could stay in the notes.
- Whatever the first reader of the finished pages did not need is answered, in every reading: it leaves the page, or the editor says what would be lost without it. Before, only the remarks of the expert had to be answered. So pages grew with each round of corrections, and a page that two readers in turn did not need could go out.
- The first reader also names the pages that only show a point again or work it out further. They leave the report, and what stays gets no heavier by it, unless a reader would believe something false about the answer without them. An edit that adds a page has to say what of the answer has no reason without it. Before, what found no room on a page got one of its own, and a report on hotel bookings grew from nine pages to thirteen while it was corrected.
- In every reading the editor is also asked to decide on every page that the first reader could not follow or took wrongly at first, or whose picture seems to say something else than its title. Before, such a remark could be dropped after the first reading: a report went out with a picture of the longer way that made it look like the shorter one, although all three readers had said so.
- To put words onto a page in answer to the expert, the editor has to say what of the answer would be missing if the statement went instead.
- What is to go from a page is also told to whoever draws its picture again, also when it is drawn only because it gets another size. A remark of a reader is answered by how a picture is drawn and no longer by a sentence in it. A picture whose axis leaves out cases that a number beside it counts says which part it shows.

### Fixed

- When pages are merged while they are made shorter and one of them goes back to what it was, half of a condition is no longer lost, and a picture that had moved neither stands on two pages nor disappears. Words that move to another page as they are stay protected there.
- A page can go when another one, which nobody changed, says its words already. Words that end with a number are found again where the text says the unit itself, and the same words with a capital are one entry.
- The summary follows the speaker notes as well: a number that was worked out again and stood only there kept its old value in `record/summary.md`.
- What the first reader said of the report as a whole is ruled on by whoever looks last. Before, `record/summary.md` named it as still open although the last edit had put it right, and could name a page number that was no more.
- Words that were put on a page in answer to the first reader no longer leave it in silence when the page is made shorter, as was so already for those that answer the expert.
- Where a page decides something at another time than the summary says, the summary gives the time of the page: 22 weeks for a trial, where the page decides after 85.
- When the last edit only takes pages out, the person is told that nobody read the report without them.
- A list in another form no longer costs everything else that was found when the pages were laid side by side. A line which says that something cannot be counted is no longer taken for a count, and what a later check has counted is no longer reported as uncounted.
- "The last 2 pages" is no longer read as page 2.
- An edit is no longer lost when a page goes for a stated reason and a picture on another one is gone without one. The summary no longer names a picture as taken off that is still there.
- A file of the person that has the name of a file of the engine (`unfinished_files/old`, a `.slideengine.lock` with something in it) and an empty folder of theirs are left alone. An empty `.slideengine.lock` that an older run left behind goes with the next run.
- `export` no longer stops when a word of a description has only changed its capitals, or when a hyphen between two words has become a blank.
- A unit is no longer written twice ("the 578 deaths undated mapped deaths").
- Whoever compares the pages sees the values of a table as the page writes them, and no longer with all their digits.
- The sheet `Facts` no longer names a slide for a number when the picture there shows another column with the same value.
- When the last edit changes nothing but a table, its new numbers are counted again in the raw data too.
- A column of years stands in a table as 2019 and no longer as 2,019.
- Two columns of words side by side that are centered beside a picture begin at one height.
- `--llm agy`: a long question is divided so that no part is over the limit, and an answer counts as read only when it gives the mark of its own part.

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
