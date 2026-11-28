# polloi reference

This is the full reference for `polloi`: every command, file format, and exit code. The [README](../README.md) covers installing it and a first run. [`GLOSSARY.md`](../GLOSSARY.md) defines the capitalised terms, and [`docs/adr/`](adr/) records the design decisions. The `examples/` paths below are relative to a clone of the repo.

This version has the engine layer and model checks (`polloi models check`), the run store (`polloi runs`, `polloi resume`, `polloi pause`), the budget gate, Panels (`polloi panel`, `polloi audience`), including general-population Panels sampled from public survey microdata (`polloi data`), Polls and Poll Reports (`polloi poll`, `polloi report`), an Experts Panel's Poll beside an Audience Panel's (`polloi compare`), Forecasts with recorded outcomes and a scorecard (`polloi resolve`, `polloi scorecard`), the Claude engine with Batches for Polls, Simulations with Replicates, Controls, Solos, the Diffusion readout, and Diffusion Reports (`polloi simulate`, `polloi readout`), Follow-ups that question one Persona of a finished run (`polloi followup`), and a local web UI that lists the runs, shows each run's Report with its charts, plans and starts Polls and Simulations from forms, draws and shows Panels, drafts Audiences, resolves Forecasts and shows the scorecard, and holds Follow-ups (`polloi ui`).

## Check the models

```sh
polloi models check
```

`polloi models check` sends one small JSON call to each default Persona model and prints its exact version, p50 latency, tokens, and cost:

```text
estimate  ollama-cloud   $0.0001  (spent $0.0000 this month)
model                              version                                           ok     p50      tokens      cost
ollama-cloud:gemma4                gemma4:31b@2026-04-02T09:00:00-08:00             1/1   1.79s       47/16 $0.00001298
ollama-cloud:gpt-oss:20b           gpt-oss:20b@2025-08-05T00:00:00Z                 1/1   2.16s      104/28 $0.00001568
ollama-cloud:deepseek-v4.1-flash   deepseek-v4.1-flash@2026-10-17T03:00:00-07:00     1/1   1.86s        35/7 $0.0000189
3 of 3 models ok · $0.00004756 · run 68304b6d
```

Options:

- `--models ENGINE:MODEL ...` checks the named models instead of the defaults, for example `--models ollama-cloud:gemma4 ollama-local:qwen3:8b`. A value without an engine, such as `gemma4`, is refused with the engines listed.
- `--repeat N` sends `N` calls per model.
- `--allow-over` runs even when the estimate would pass an allowance.

## Panels

A Panel is a named, saved set of Personas drawn from one source: an Audience file, Records, or Experts. A Panel never changes in place. To change one, draw a new Panel under a new name.

```sh
polloi panel draw commuters-1 --audience examples/audiences/cycling-commuters.md --size 200 --seed 7
```

```text
Saved Panel commuters-1 · 200 Personas · Audience cycling-commuters.md · seed 7

attribute        value                     count   share  listed
age              18-24                        24   12.0%   12.0%
                 25-34                        60   30.0%   30.0%
...
```

- `polloi panel draw <name> (--audience FILE | --records PATH | --experts DIR...) [--size N] [--seed S]` draws and saves a Panel. It refuses a name that exists and a second source. A new name is 1 to 64 lowercase letters, digits, and hyphens. Panels drawn before that rule keep their names. A Panel holds at most 2,000 Personas, so `--size` runs from 1 to 2,000. `--seed` is a whole number from -2^63 to 2^63 - 1, the integers SQLite stores. Without `--seed`, it picks a seed and prints it.
- `polloi panel list` lists the Panels, newest first.
- `polloi panel show <name> [--cards]` shows a Panel's spreads, and with `--cards` every Persona card. The spread table cuts an attribute name past 16 characters and a value past 24 with `…`, so a long CSV cell takes one line. `--cards` shows values whole. A `*` marks an imputed value and a `+` a derived one. A raw label that differs from the value follows it in brackets.

Drawing a Panel makes no model call. A Persona card holds attributes only. No LLM writes a bio for a Persona, invented or condensed from real records ([ADR 0004](adr/0004-persona-cards-hold-real-attributes-never-an-llm-bio.md)).

### Audience files

An Audience file is Markdown with YAML front matter. The front matter lists each attribute's spread as label and share, and optional rules. The text below the front matter describes the Audience. See [`examples/audiences/cycling-commuters.md`](../examples/audiences/cycling-commuters.md).

```yaml
---
name: cycling-commuters
top: region            # the attribute that matters most; defaults to the first one
attributes:
  region: {London: 34, Elsewhere: 66}
  occupation: {student: 10, office worker: 70, retired: 20}
  income: {low: 22, middle: 50, high: 28}
rules:
  - when: {occupation: student}
    then: {income: low}            # a list allows several labels: {age: [18-24, 25-34]}
---
```

`--size` is required with `--audience`. A share is a number above 0 and at most 1,000,000, and each attribute's shares are relative to each other. When an attribute's shares do not sum to 100, `polloi panel draw` names it with its sum on a line that starts `Shares rescaled to 100%`. The draw gives each label a count by largest remainder, so the counts sum to the size and each is within one Persona of its share, and a rare label can get none. Each attribute is dealt on its own and shuffled with the seed. For attributes that a rule ties together, Personas then trade labels until no rule is broken, so every count stays exact and the seed changes which label combinations appear. A rule links only the attributes it names. Two attributes it links only through a third, such as age and income through occupation, relate only as much as the rules force. When the trading gets stuck, the draw searches exactly and retries from fresh deals that the seed fixes, so the same seed still gives the same Panel.

When the rules cannot hold at that size, `polloi panel draw` saves nothing and exits 2. The draw promises this:

- A Panel it draws has every share exact and breaks no rule. The same Audience, size, and seed give byte-identical cards.
- A conflict that follows from what the rules imply for one Persona is refused before any search. That covers one label and a pair of labels. It also covers the Personas holding one label who outnumber the room left for them in two other attributes with at most 36 label pairs, as far as a tenth of the draw's work budget reaches. That check weighs first the pairs of attributes that each share a rule with the label's attribute, so attributes tied in only through others do not crowd it out. With many attributes sharing rules it can stop before it reaches the conflict, and the search then refuses it as below. The message names the rules involved and their attributes.
- Every refusal finishes within 5 seconds on an Apple M4 Mac at any size up to 2,000, for an Audience file within these limits: 64 KiB as stored on disk, so a CRLF line ending counts as 2 bytes, 24 attributes, 40 labels in one attribute, 100 rules, and 8 attributes named in one rule's when and then together. A file past any limit is refused as it is read, with exit 2 and a message naming the limit and the file's value. So is a file that uses YAML aliases, one that gives a key twice in one mapping, such as an attribute listed twice, and one whose front matter nests more than 100 mappings and lists deep, counting the top mapping as one. Settling the rules draws on one fixed budget of work, from grouping the attributes that rules tie together, through these checks and the search, to naming rules. Each step is charged for the attributes, labels, and rule conditions it walks. Reading the file, dealing each attribute's counts, mixing a Panel once it breaks no rule, and building the cards fall outside the budget, and the limits bound them. Mixing a Panel drawn only to show that a rule is needed is charged. The draw counts that work from the Audience, size, and seed alone, so the same draw always gives the same answer. The draw names a set of rules where each one is needed, and shows it by drawing the Audience without each one. When the rules hold more than one conflict, that set may not be the smallest. The draw without a rule may be of a smaller Panel which, repeated a whole number of times, has exactly the full counts. If the budget runs out before the draw shows each rule is needed, the message says so.
- An Audience that draws only by a narrow margin, such as a chain of 6 or more rules across distinct attributes, may be refused on some seeds, because the budget runs out before the search finds a Panel. When the search is hard enough, that can happen on every seed. So may a conflict that the search cannot prove before the budget runs out. The message then says the draw found no Panel before its work ran out and could not prove a conflict, and that another `--seed` may draw it, though a draw this hard can fail on every seed. It names the rules the Audience draws without, any one at a time, or else every rule involved. Once the search finds a Panel, the draw keeps it, however little work is left.

Core attributes use the names `age`, `gender`, `region`, `income`, `education`, `lean`, `openness`, and `temperament`, and every other name is an extra attribute. An attribute the file lists is marked `derived`. Every card holds every core attribute. A core attribute the file leaves out, and activity (lurker, occasional, or active at 50/30/20), are dealt from standard bands, marked `imputed`, and named after the draw. The standard bands are even shares of age 18-24 to 65+, woman and man, urban, suburban, and rural, ISCED 0-2 to 5+, the four leans, low, medium, and high openness, and the eight temperaments, with income low, middle, and high at 30/40/30.

`polloi audience draft "<sentence>" -o FILE` makes one Report-model call and writes an Audience file to edit before you draw. It refuses an existing file or a missing folder before any call. If the file appears while the draft runs, or while the draft is paused, `polloi` leaves it untouched, writes the draft to the first free sibling such as `draft-2.md`, prints that name, and exits 2. It is a run of kind `draft`, so it shows its cost estimate first, passes the budget gate, and appears in `polloi runs list`.

### General-population Audiences

A general-population Audience samples whole rows of public survey microdata instead of listing spreads. Its front matter names a `dataset`, a `country`, and optional `filters`:

```yaml
---
name: germany-adults
top: lean              # defaults to lean, or to income for a dataset with no lean
dataset: ess11
country: DE            # the dataset's own country code; ESS11 also takes a list
filters:
  age: {min: 18}       # min, max, or both
  region: [Bayern, Berlin]   # any core attribute except openness and temperament, by value
---
```

| Dataset | Covers | Weight | Get it |
|---|---|---|---|
| `ces2024` | US adults, 60,000 rows. Cooperative Election Study 2024, V9, doi:10.7910/DVN/X11EP6, CC0 | `commonweight` | `polloi data fetch ces2024` downloads it from Harvard Dataverse with no account |
| `ess11` | 30 European countries, ages 15 and up. ESS Round 11, edition 4.2, doi:10.21338/ess11e04_2, CC BY-NC-SA 4.0 | `pspwght` in one country, but `dweight` in Germany and Austria, and `anweight` across several | Download the CSV from https://doi.org/10.21338/ess11e04_2 with a free login, then `polloi data import ess11 <file>` |
| `wvs7` | 66 countries, ages 16 and up, coded `BRA`, `JPN`, and so on. WVS Wave 7 v6.0, doi:10.14281/18241.24, non-profit use | `W_WEIGHT`, one country at a time | Download the Stata file from https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp after its form, then `polloi data import wvs7 <file>` |
| `gss2024` | US adults, about 3,300 rows. GSS 2024 Release 3a, NORC GSS terms: cite, no redistribution | `wtssnrps` | Download NORC's 2024 Stata file, then `polloi data import gss2024 <file>` |
| `scf2025` | US families, 4,360 rows, one per family. Survey of Consumer Finances 2025, public data, doi:10.17016/8799.1, public domain | `WGT` | From https://www.federalreserve.gov/econres/scfindex.htm download the full public data set in Stata (`scf2025s.zip`) and the summary extract in CSV (`scfp2025excel.zip`), then `polloi data import scf2025 scf2025s.zip scfp2025excel.zip`. Each file may also be given unzipped |

ESS11 `pspwght` puts Germany's and Austria's regions in the wrong shares, for example Rheinland-Pfalz at 18.5% of Germans instead of about 5%. One-country draws there use the design weight `dweight`, which gets the regions right but corrects no nonresponse, and the draw prints a line saying so. A draw across several countries still uses `anweight`.

SCF ships each family five times, once per imputation. `polloi data import scf2025` keeps the first implicate (`Y1` = `YY1` × 10 + 1), joining the full file's risk and literacy items to the extract's demographics, income, and holdings on `Y1`. It refuses a pair of files whose families do not match. Age, gender, education, race, marital status, and employment are the reference person's; income, net worth, holdings, and the risk answer ("you (and your partner)") are the family's.

The WVS7 and GSS Stata files may be given zipped, with one `.dta` inside, or unzipped. `polloi data import` reads their value labels from the file itself into `$POLLOI_HOME/cache/`, so `polloi` ships no WVS7 or GSS labels.

Fetching or importing writes a trimmed CSV with only the columns `polloi` reads to `$POLLOI_HOME/cache/`, outside the repo, and records the source file's name. Never copy a survey file into the repo. The ESS, WVS, and GSS terms forbid passing the file on. A failed fetch or import leaves the earlier cache as it was. `polloi data fetch` refuses a download that is shorter than its `Content-Length` or does not hold the version's 60,000 rows. `polloi data import` warns when an ESS or WVS file does not hold its version's row count (50,116 for ESS11 edition 4.2, 97,220 for WVS7 v6.0), as a file cut short at a line end would. GSS has no known count. A cache written by an earlier `polloi` can lack columns this one reads, such as those of the observed attributes below. Drawing from it then fails with exit 2 and the command that rebuilds it, `polloi data fetch ces2024` or `polloi data import <dataset> <file>` with the survey file you downloaded. Panels drawn before keep their cards.

The draw keeps the rows of the country that pass the filters, then takes `--size` distinct rows by systematic PPS sampling with the Panel's seed, so each row's chance of entering is proportional to its survey weight. It warns when `--size` is above 25% of those rows. Each row becomes one Persona:

- Age, gender, region, income, education, and lean are `observed`, recoded to shared values with the survey's own label kept as the raw label. Income is low, middle, or high: ESS deciles 1-3, 4-7, and 8-10, WVS `Q288R`, and CES and GSS income bands cut at the weighted terciles of the country's rows. Education is `ISCED 0-2`, `ISCED 3-4`, or `ISCED 5+`. ESS education comes from `edulvlb`, because `eisced` 5 mixes ISCED 4 and short-cycle tertiary programmes. Lean is left, centre, or right (ESS 0-3, 4-6, 7-10; WVS 1-4, 5-6, 7-10; CES `ideo5`; GSS `polviews`). A "don't know" lean becomes `no stated lean`.
- ESS openness is `derived`: the mean of the four openness-to-change values items, reversed and centred on the respondent's mean over all 21 items, cut at the country's weighted terciles into low, medium, and high. CES, WVS, and GSS openness is `imputed` with a weak tilt away from the right (r = -0.145).
- A refusal, a missing answer, or a question the row was not asked leaves that attribute blank, and the row stays in. Cards show a blank attribute as `-` and spreads as `(blank)`, as for Records. Filters see only answers, so a row with no answer on a filtered attribute is left out.
- The row's other answers become `observed` extra attributes, where the dataset asks them, in this order: party, race/ethnicity, religion, attends services, marital status, employment, household size, and citizenship.
  - A value keeps the codebook's wording, so `Roman Catholic` (CES) and `Catholic` (GSS) stay apart. The one exception is a slur or dated name for a group, which reads as the group's current name, such as `Black` for "Negro".
  - Citizenship reads `citizen` or `not a citizen`. WVS7 can also read `applied, awaiting decision`, an extra answer its codebook marks as one country's own.
  - CES 2024 asks no household size.
  - WVS7 asks which party a respondent would vote for, not which one they identify with, so its cards have no party.
  - ESS party is the party a respondent feels closer to, from the country's own list. Someone who feels close to none reads `no party`, and so does Bulgaria's "I do not support anyone".
  - ESS race/ethnicity is the first ancestry the respondent names. WVS7 race/ethnicity comes from the country's own list of ethnic groups.
  - GSS asked household size and citizenship in two wordings, each to part of the sample, so each attribute comes from whichever one the respondent was asked.
  - A refusal, a "don't know", an ancestry the survey could not classify, or a question the row was not asked leaves the attribute blank. Nothing is filled in. CES party is the one exception: `Not sure` is one of the question's own answers, so a card keeps it.
- Temperament and activity are `imputed` as for a niche Audience. SCF cards are dealt activity only.

#### SCF 2025: circumstances and Traits

SCF cards carry no region and no lean, which SCF does not ask, and no openness or temperament: SCF has no values items to derive openness from, and a temperament dealt at random would sit beside a measured risk score and contradict it. Income and net worth are low, middle, or high, cut at the weighted terciles of the families; the raw label keeps the dollar amount. A dataset with no lean makes `top` default to `income`.

After the observed attributes, an SCF card carries the family's circumstances, then its Traits, all `observed`:

| On the card | In an Audience file | Reads | From |
|---|---|---|---|
| stocks | `stocks` | `yes` or `no` | holds stocks, or stock or mixed mutual funds, outside retirement accounts: a retail investor (`HSTOCKS`, `STMUTF`, `COMUTF`) |
| home | `home` | `owns` or `does not own` | `HOUSECL` |
| retirement account | `retirement_account` | `yes` or `no` | IRAs, thrift accounts, or pensions with a balance (`HRETQLIQ`) |
| net worth | `net_worth` | `low`, `middle`, or `high` | `NETWORTH` |
| risk tolerance | `risk_tolerance` | a score from 0 to 10 | willingness to take financial risks, `X7557` |
| financial literacy | `financial_literacy` | a score from 0 to 3 | the Big Three questions answered correctly, `X7558` to `X7560`; "don't know" counts as wrong |

A Trait is a number with its scale, never a band or an adjective. A Voice's card reads it that way, for example `risk tolerance: 7 on 0–10 willingness to take financial risks (0 = not at all, 10 = very)` and `financial literacy: 1 of 3 basic finance questions answered correctly`. A risk answer the row lacks leaves the Trait blank. Estimates see a general-population Panel only through its Audience file's text, so Traits never reach them as numbers: on 100 held-out SCF items, adding Trait spreads to that text made Estimates worse. On those items the Traits on Voice cards added about 0.7 points of accuracy, still below always giving the most common answer, so polloi makes no accuracy claim for them.

Filters take circumstances by value, and Traits by score as `{min: N, max: N}`, like `age`. `top` may name a Trait. YAML reads `yes` and `no` as true and false; a filter reads them back as `yes` and `no`.

```yaml
---
name: us-retail-investors
top: risk_tolerance
dataset: scf2025
country: US
filters:
  age: {min: 18}
  stocks: yes
  risk_tolerance: {min: 8}   # a band edge: 0-2, 3-5, 6-7, or 8-10
---
```

A Poll Report on a Panel whose Audience filters a Trait says, under its headline, that Estimates on such Audiences showed no measured gain on held-out SCF items, pushed risk tolerance gaps too far, and flattened financial literacy gaps. A yes/no Forecast's Estimates read no people, so its Report says nothing. `examples/audiences/us-households.md` and `us-retail-investors.md` draw from SCF 2025.

The Panel stores the dataset, its DOI and version, the weight, the countries, the filters, the Traits they bind, the source file name, the number of matching rows, and each Persona's source row id. `polloi panel draw` and `polloi panel show` print them, with how many Personas got each imputed attribute and how many have each core attribute the dataset carries blank.

### Records

`--records` takes a CSV file, a transcript file, or a folder of `.txt` and `.md` transcripts, and makes one Persona per row or transcript. In a folder, hidden files such as `.DS_Store` are skipped, and a transcript that is not UTF-8 is refused. CSV columns with core attribute names fill the core attributes, other columns become extra attributes, and all of them are marked `observed`. A CSV row whose cells are all blank, such as a line of commas, is skipped. A transcript, or a CSV cell, longer than 6,000 characters is cut at the last sentence end in the second half of that budget, else at the last word end there, else at exactly 6,000 characters, and a cell's raw label is cut the same way. With a `--size` below the record count, the Panel samples records with the seed. Above it, the Panel is smaller and no Personas are made up. Without `--size`, every record becomes a Persona, so a file of more than 2,000 records needs `--size`.

### Experts

`--experts` takes one or more folders, one per Expert, such as `path/to/expert/`. Each holds `OPINIONS.md`, the figure's positions from their public work, and `VOICE.md`, how they write. Both are required. Two files are optional: a `distill.json` whose `name` names the Expert, else the folder's name, and a `SKILL.md` whose front matter `version` is the Expert's version, else the folder's last git commit, else a hash of the two files. The Panel stores both files and the version. Experts are for public figures only, built from their public work, never from private people. Core attributes stay blank.

## Polls

A Poll puts one question to a Panel. Its numbers come only from Estimates. An Estimate is one direct call that asks a model how the Panel as a whole answers. Each model family in the run makes 3 Estimates, dealt round-robin across the models the run lists for that family, and code combines them. A model's family comes from the engine's model table in `src/polloi/engines.py`, and for a local model it is the name before the first colon, so `qwen3:8b` and `qwen3:14b` are one family. Personas also answer on their own as Voices. A Voice is stored for its reasons and words and is never counted ([ADR 0002](adr/0002-numbers-from-estimates-not-persona-tallies.md)).

```sh
polloi poll --panel commuters-1 --seed-file examples/seeds/main-street.md --options "Too fast|About right|Not fast enough"
```

```text
estimate  ollama-cloud   $0.0163  (spent $0.0000 this month)
About right 38% · Not fast enough 34% · Too fast 28%
(mean of 9 Estimates across 3 model families)

family     model                               valid
gemma4     ollama-cloud:gemma4                3 of 3
gpt-oss    ollama-cloud:gpt-oss:20b           3 of 3
deepseek   ollama-cloud:deepseek-v4.1-flash   3 of 3

option           gemma4  gpt-oss  deepseek
Too fast            17%      38%       28%
About right         28%      42%       43%
Not fast enough     54%      20%       29%
flag: families disagree · TVD 0.34 between gemma4 and gpt-oss (above 0.15)

Voices: 30 of 30 answered · stored to quote, never counted

41 calls · $0.0098 · run 9f132fb6
Report written to ~/.polloi/reports/9f132fb6.md
```

`polloi poll --panel NAME --seed-file FILE` takes one question kind:

- `--options "A|B|C"` asks a one-idea Reaction test. Each Estimate gives a percentage split over the options. The headline is the mean split, with the options ordered by share. `polloi` refuses options that differ only in case or surrounding spaces, such as `Yes|yes`. Without `--options`, `--ab`, or `--forecast`, the options are a 5-point favourability scale.
- `--ab A.md B.md` asks an A/B Reaction test. Each Estimate says which variant does better with real people in the field, and by roughly what relative lift, as a whole number of percent. The headline is the majority vote, the median lift of the Estimates that picked the winner, and how many Estimates picked it. `polloi` refuses two variants with the same text, such as one file given twice.
- `--forecast --resolves DATE` asks a yes/no Forecast. `DATE` is when the answer will be known, and `polloi` refuses a Forecast without one or with a date that is not after today.
  - Each Estimate first writes the strongest case for yes and the strongest case for no, then gives the chance of yes as a whole percent. A reply that is not a whole number, such as `0.7`, is invalid, never read as 0.7%.
  - The Panel's view is the average of the model families' median Estimates. Each family counts the same, however many of its Estimates are valid.
  - The headline is the Panel's view. When the Forecast has a Reference, the Reference comes first and the Panel's view sits beside it. The two are never averaged together.
  - `--reference P --reference-source "TEXT"` gives the Reference: an outside forecast, such as a prediction market's price, as a probability from 0 to 1, with where it came from. Give both or neither. The Reference goes to SQLite, the Report header, and the headline, and never into a prompt.
  - `--reask RUN` asks an earlier Forecast's question again, before it resolves. The Seed must ask the same question: `polloi` compares the two ignoring case and outer spaces, and refuses a different one with exit 2. A re-ask may change `--resolves`, and `polloi` prints both dates.
  - [Forecasts](#forecasts) covers recording the outcome and scoring.
- `--forecast --options "A|B|C" --resolves DATE` asks a multi-outcome Forecast, where exactly one option happens. The options must cover every case, as `polloi` adds no "Other". Adding `--ordered` asks a numeric Forecast, whose options are ranges listed lowest first, open-ended at both ends, such as `"Under 10|10 to 20|Over 20"`. Both take 2 to 12 options, and `polloi` refuses an option named `void`. Each Estimate gives the chance of each option as whole percents, which must add up to between 90 and 110, and `polloi` rescales them to 100. A multi-outcome headline is each option's median across the valid Estimates, rescaled to 100% and listed largest first. A numeric headline is the median chance at or below each boundary between ranges, turned back into a chance per range, so it needs no rescaling and lists the ranges in order. Each family's figure is worked out the same way within the family. The Reference is a share per option in the order of `--options`, such as `--reference "0.2|0.5|0.3"`, which must add up to 1 within 0.02 and is rescaled to exactly 1. A re-ask keeps the options and `--ordered` of the run it re-asks, and `polloi` refuses its own `--options` or `--ordered`. `polloi` refuses `--forecast` with `--ab`. Unlike a yes/no Estimate, a multi-outcome or numeric Estimate writes no cases for and against.
- `--forecast --link URL` asks a Forecast with a Manifold market as its Resolution source. `URL` is the market's address, such as `https://manifold.markets/name/market-slug`, or just its slug. An address of a Manifold page that holds no market, such as a group, topic, or user's calibration page, is refused without a lookup. `polloi` looks the market up before it creates the run. The market's price for yes becomes the Reference, with its URL as the `reference_source`, and `polloi` stores when it fetched the price. `--resolves` defaults to the day the market closes, and a `--resolves` you give wins, so a market that never closes or closes today needs one. `polloi` refuses, with exit 2 and nothing created, a market of another type, such as `PSEUDO_NUMERIC`, one that has closed or resolved, or that Manifold does not have, and an answer over 2 MiB, larger than any market. It refuses `--link` with `--reference` or `--reference-source`, with `--options` or `--ordered`, or without `--forecast` the same way, before any lookup. When Manifold gives no answer within 10 seconds, the Poll is refused with exit 2 too. The lookup goes through the proxy that `HTTPS_PROXY` names, when it names one. A re-ask keeps its question's Resolution source, takes a fresh Reference from the market as it asks, and refuses its own `--link`, `--reference`, or `--reference-source`. The URL and the market's title go to SQLite and the Report header only, and never into a prompt. `polloi` does not check that the market asks the Seed's question; the header shows both, so you can. Once the market resolves, `polloi resolve` with no arguments records its outcome.
- A yes/no (`BINARY`) market asks a yes/no Forecast. A multiple-choice market (`MULTIPLE_CHOICE`) asks a multi-outcome Forecast, and a numeric one (`MULTI_NUMERIC`) asks a numeric Forecast, its ranges in Manifold's order. Either one's answers become the options, in Manifold's order, with an `Other` answer kept as `Other`, and each answer's price becomes that option's share of the Reference. Their answers must add up to 100%, as exactly one of the options happens. `polloi` refuses a market whose answers each resolve on their own, one with more than 12 answers, and one whose answers differ only in case or spacing or include `void`. The answers reach the prompt as the options, while the URL and the title still do not. `polloi` refuses a market that prices every answer at 0%. A re-ask keeps the options and takes each answer's price again, and is refused once the market's answers no longer match the options.

The family table shows each model family's result and how many of its Estimates were valid. For a one-idea Reaction test it lists each family's models and valid count, then one row per option with a column per family, so it stays narrow however many options there are, and an option longer than 36 characters wraps onto more lines. A multi-outcome or numeric Forecast's table is the same, with a headline column before the families. A missing Estimate is left out of the headline and counted in the table. The flag fires when two families differ by more than 0.15 TVD, or when their median probabilities differ by more than 0.2. For A/B, the TVD compares the share of each family's Estimates that picked each variant.

Each Estimate and Voice call shows the options or variants in a shuffled order, and the `asks` table records it. A family's 3 Estimates take 3 different orders from an RNG seeded with the run's seed and the family. With two options or variants there are only two orders, so both appear and the third repeats one. Each Voice shuffles with an RNG seeded with the run's seed and its item. A/B prompts name the variants X and Y in their shown order. A numeric Forecast's ranges are never shuffled, so every call shows them lowest first.

What an Estimate reads depends on the Panel:

- An Audience Panel's Estimate reads the Audience file, so it never sees an imputed attribute.
- A Records Panel's Estimate reads a summary of the records' core attributes that code builds.
- A yes/no Forecast's Estimate reads neither, since whether it happens isn't about the people. In a backtest on 214 resolved questions, leaving them out changed nothing.
- An Experts Panel gets no Estimate. Each Expert answers once with a pick, an answer in their voice, and what would change their mind. On a Reaction test the pick is one of the Poll's options, or a 5-point stance when the Poll gives none. On a multi-outcome or numeric Forecast it is the option the Expert expects. Otherwise it is a 5-point stance. Experts run on cloud engines only, so `polloi` refuses a local model for them.

`--anchors FILE` gives a one-idea Reaction test's Estimates up to 10 Anchors. An Anchor is a real survey question with the split its population gave. In a benchmark on 57 Pew and Ipsos items fielded after the models' training, Anchors from the same survey release brought split Estimates closer to the real split (mean TVD 0.134 to 0.118), and only when they shared the question's topic. The file holds one block per Anchor, as in `examples/anchors/election-confidence.txt`:

```text
- Do you think the elections this November in the United States will be run and administered…
  Very well 17% · Somewhat well 50% · Not too well 25% · Not at all well 7%
  source: Pew Research Center, American Trends Panel Wave 200, fielded 2026-09-28 to 2026-10-04
  population: U.S. adults
```

Each Estimate reads the Anchors after the Seed, under "Other questions from the same survey, with how U.S. adults answered:", one heading per population in the order the file names them. Voices, Experts, and the Report model never read them, and the run stores them in its params apart from the Seed. Matching an Anchor's population to the Panel is up to you, and the Report header shows both. `polloi` refuses Anchors with exit 2 on a Forecast, an A/B test, or an Experts Panel, and refuses more than 10 Anchors, an Anchor without its `source:` or `population:` line or with one of them twice, a split it cannot read, an option given twice, an option above 100%, or percentages that add up to less than 90 or more than 110.

Reaction tests ask 30 Personas for Voices by default. Forecasts ask none unless you pass `--voices`. `--size N` sets the number of Personas, or of Experts. The Personas are a subset in the Panel's proportions on its top attribute, spread evenly across the model families with the run's seed, and then across each family's models. When the Panel has fewer Personas than asked, they all answer and `polloi` says so. Each Voice plays its Persona's core and extra attributes, imputed ones included, and its transcript when it has one. A Voice, or an Expert's answer, longer than 2,000 characters fails its schema check, so the call is asked again.

`--models ENGINE:MODEL ...` names the models instead of the defaults. A Poll is a run of kind `poll`. It shows its cost estimate, passes the budget gate, and records every planned call before the first one. `polloi resume` asks only the calls with no final answer. `polloi runs show <run>` prints the headline and family table again. A finished Poll writes its Report, described next.

### Reports

When a Poll finishes, `polloi` makes one call to the Report model (`ollama-cloud:deepseek-v4-pro` unless `[models] report` in the config names another) and one to a judge, both described below, and writes the Report to `$POLLOI_HOME/reports/<run>.md`. Read it with `glow`. The Report-model and judge calls are part of the run: the cost estimate includes them, the budget gate covers them, and a run that pauses during them resumes with those calls alone. The run records its Report model in its params. A Poll paused or refused by an `polloi` from before Reports takes the configured Report model when you resume it.

If the Report cannot be written, for example because `$POLLOI_HOME/reports` is a file or read-only, the run still ends `done`. `polloi` prints `polloi:` with the Report's path and the `polloi report <run>` command to run once the folder is fixed, and exits 2.

A Report is Markdown with a YAML header. The header holds the run id, question kind and text, Panel and its source, `anchors` with each Anchor's question, source, and population when the Poll had Anchors, each Expert's skill version for an Experts Panel, the random seed, the Persona models the run asked, every exact model version the run called, the Report model, the judge's model and exact version (`judge_model` and `judge_model_version`, `null` when no judge was called), the number of calls, tokens in and out, cost in dollars, `estimates_ok` and `voices_ok` (such as `8 of 9`, or `null` when none were asked), and `flag` (`families_disagree` or `null`). A Forecast's header also holds `question_date`, `resolves`, `reference` and `reference_source` when given, and `outcome: null`. A Forecast with a Resolution source holds `resolution_source`, the market's URL, and `market_title`, the market's own title, right after `question`, so a market that asks something else stands out. Once resolved, it holds the `outcome`, `resolved_on`, `outcome_note`, and `brier`, the Brier score of the Panel's view and never of the Reference, even when the Reference leads the headline (`null` for a void Forecast or an Experts Panel). A multi-outcome or numeric Forecast's header also holds `options` and `ordered`, its `reference` is a list of shares in option order, and once resolved its score is under `brier` for multi-outcome and `rps` for numeric. That `brier` is half the multi-class Brier score over every option, and `rps` is the ranked probability score over the ranges. Both equal the yes/no Brier score when there are two options, and both are `null` for a void Forecast, an Experts Panel, or a run with no valid Estimate.

The body of a Reaction test or Forecast Report comes in this order:

1. The headline in bold and its note, such as "mean of 8 Estimates across 3 model families". The note counts only valid Estimates. A yes/no Forecast with a Reference leads with the Reference and puts the Panel's view beside it, as in "35% chance of yes by the Reference · Panel's view 39%", and its note names the Reference's source and how the Panel's view was worked out. The two are never pooled. `polloi runs show` prints the same headline and note.
2. The summary.
3. The disagreement callout, when the flag fires. It names the two families furthest apart and what each says.
4. Voices by theme. Each option is a heading, in the question's own order, with up to 3 themes and up to 2 quotes per theme, from different model families where the Report model's picks allow. Each quote shows the Persona number, then the Persona's age, gender, region, and political lean, where its card has them, and its model family, as in `P12 · 35-44, woman, Midwest, lean left · gemma4`. Code adds the Persona number after the Report model's call, so the Report model never reads it. When the Report model gave no valid answer or no theme for an option that Voices chose, code quotes up to 2 of the Voices it was sent for that option, from different model families, under "In their own words". An option no Voice chose shows up to 3 of the Estimates' views for it, marked as coming from the Estimates. The Report model picks them, and when it gave no valid answer or picked none, code does: a one-idea view that names the option, a yes/no Forecast Estimate's case for that side, or the reasoning of an A/B or Forecast Estimate that picked that side, which for a multi-outcome or numeric Forecast is the one option it gave the most. A yes/no Forecast stored before its Estimates wrote both cases shows the reasoning of each Estimate that picked that side. A/B Voices sit under "What Personas say they prefer", with the note that this is stated preference, not field behaviour, and not a count. Forecast Voices, asked with `--voices`, sit under "Expects yes" and "Expects no", or "Expects" and each option. A Forecast without Voices has no such section.
5. "What would change minds".
6. The family table, as `polloi poll` prints it.
7. Gaps, only when an Estimate, a Voice, the Report-model call, or the judge has no valid answer, or the judge left out the summary or part of it. A line for an Estimate or a Voice names the model family and the count, never the Persona.

An Experts Panel's Report has no Estimate and no table. When two or more Experts answered, it opens with where they agree and where they split. A Panel of one Expert makes no Report-model call, and its Report says instead that a single Expert has no one to agree or split with; when only one of several Experts gave a valid answer, it says that. Each Expert then gets a section headed by Persona number, name, and pick, as in `P2 · pat (simulated) · Somewhat favourable`, with the answer verbatim, "Would change" unless the answer already says it word for word, and the skill version and model in italics.

Quotes are verbatim but for A/B labels. Every quote line, the "Families disagree" callout and each attribution included, is wrapped at 72 characters, so `glow` at 80 columns or wider keeps every word inside the quote bar. A word longer than that, such as a long URL, stays whole. An A/B call names the variants X and Y in the order it showed them, so where a Voice or an Estimate says "Version X", or X or Y on its own, code puts the variant that call showed in its place, in brackets, as in "Version [B]", in the Report and in what the Report model reads. A letter that follows a capitalised name, as in "Gen Y", or sits inside a word is left alone. Text from the Seed, Personas, Experts, and the Report model cannot change the Report's layout. Each line has its leading spaces dropped, and a leading Markdown marker (`#`, `>`, `-`, a fence, `---`, and the like) and every `<` and `&` are escaped, so `glow` shows the same words without a stray heading, list, rule, code block, or HTML. A question, an option, a theme title, or a bullet is joined onto one line.

Code writes every number, table, flag, and Gaps line. The Report model writes only the summary, the themes, the quote picks, and "What would change minds", or for Experts the points where they agree and split, naming only the Panel's Experts. It reads the question, the Seed, the Estimates' reasons and minority views, and up to 5 Voices per option with their attribution, which code picks across model families, and never a split, a probability, a lift, or a count. For Experts it reads each Expert's name, answer, and what would change their mind, and never their pick. An option with more Voices does not show how many. An Estimate view reaches it, and the Report, without each sentence that holds a number the way the Report model's own prose may not: a number next to a word for people, or a number that the Seed or the Panel's attribute labels do not state with the same word next to it. So "Shop owners call the six-month window too short" stays on the Seed's "six months", and "riders over 15km" on the label "over 15 km", while "About 61% back it" or "1 in 8 say too fast" is left out whole. The Panel's own attribute labels, such as the age band 25-34 or 65+, stay, and so does a band such as 18-34 that joins their bounds. The Seed and the Voices reach it unchanged. Its prose fails the schema check, and counts against the call's 3 tries, when it puts a number next to Personas, Voices, people, or another word for people ("two Personas", "one of the riders"), or uses any other number that the Seed, the Panel's labels, or the sent Voices do not state with the same word next to it ("six months" and "10am" pass; a lone "six" does not). An option's name and the Panel's labels never count. After 3 failed tries the Report has no summary, themes, or "What would change minds", and Gaps says so. The `report_prompts` table stores the exact messages each run sent its Report model.

The judge then reads every sentence of the Report model's prose: the summary, each theme title, and each "What would change minds" line, or each point where Experts agree or split. It is the first of `ollama-cloud:gemma4`, `ollama-cloud:mimo-v2.6-flash`, and `ollama-cloud:gpt-oss:20b` whose model family differs from the Report model's, so the model that wrote a sentence never judges it. For a Panel of Personas, the judge says of each sentence whether it states or implies how many hold a view, including "some", "others", "a minority", or "a small segment" said of people, what share ("mostly", "mainly"), how often or how widely a reason came up ("a recurring worry", "most cited"), which reason comes first for the Panel or any group ("the main concern for cautious riders"), how opinion divides, which side, option, or group leads ("the strongest base of support"), or whether it names or makes up a person ("Maria from Leeds", "Dr Smith"), as the Personas have no names. A group named by its view or traits set against another side's, one Persona's own words, the writer's judgement of an argument ("the strongest case for waiting"), a ranking of places or things ("the most dangerous junction"), and a person from the plan or the news for what they did pass. For Experts, it says only whether a sentence counts or ranks the Experts instead of naming them, such as "both Experts", or speaks for anyone not on the Panel, such as "other experts"; an Expert's own view passes, quantity words and all. The Report leaves out each sentence the judge flags, and a theme, line, or point that loses every sentence. When the judge flags every sentence of the summary, `polloi` asks the Report model once more for a summary, sending each flagged sentence with the judge's reason, has the judge read the new summary, and leaves out what it still flags; Gaps then says the summary, or part of it, is left out. Themes and lines that passed stay. When the judge gives no valid answer in 3 tries, the Report shows none of the Report model's prose, quotes Voices as it does when the Report model gave no answer, and Gaps says so. The Report never shows prose no judge passed.

`polloi report <run>` writes a finished Poll's or Simulation's Report again from SQLite. When the run has its Report-model and judge answers stored, it reuses them and makes no call, so two rebuilds of an unchanged run give the same bytes, and a rebuild after you edit the run's answers in the database reflects the edit. A stored answer that fails today's checks counts as missing. A Simulation with no stored Report-model and judge answers first makes those calls, as the next section says. It refuses, with exit 2, a run that is not a Poll or a Simulation or not `done`. A Poll or Simulation finished before `polloi` wrote Reports takes today's Report model first, as `polloi resume` does. A Poll has no Report-model answer to use, so its Report is written without Report-model prose.

### Experts beside the public

`polloi compare RUN RUN` sets an Experts Panel's Reaction test beside an Audience Panel's Reaction test of the same Seed and options, in either order. It writes one Report to `$POLLOI_HOME/reports/<experts run>-vs-<public run>.md` and prints its path. The two runs give the same bytes in either order.

It refuses, with exit 2, a run that does not exist, is not a Poll, or is not `done`. It refuses two runs unless one is on an Experts Panel and the other on an Audience Panel, both are Reaction tests, and both have the same question, the same Seed text, and the same options in any order. It names the options only one run has. It refuses a run finished before `polloi` wrote Reports, and an Experts run whose Experts gave a 5-point stance instead of one of the options; poll those Experts again.

The header holds `kind: experts-vs-public`, the question, the options, and each run's own Report header under `experts` and `public`. The body opens with the question and a table with a row per option: the public's share and the Experts who picked it. A note gives how the share was worked out and says Experts and Voices are quoted, never counted. The disagreement callout follows when the public's families disagree. Then each option is a section, in the public question's order, with the Experts who picked it, each with the answer verbatim as in an Experts Report, and the public's Voices that chose it, as code quotes them under "In their own words". Gaps closes it.

Code writes every share and every pick. The comparison makes no Report-model, judge, or other model call and adds no run.

### Forecasts

`polloi resolve RUN yes|no|void [--note "TEXT"]` records how a Forecast came out. SQLite is the source of truth. The outcome covers every run linked by `--reask`, and `polloi` rewrites the header of each run's Report and leaves the body alone. `polloi report` reads the outcome from SQLite too, so a rebuilt Report keeps it. Resolving again replaces the outcome and keeps the old one, with the date it was recorded, in the `resolutions` table. `polloi resolve` refuses, with exit 2, a run that is not `done`, and says what the run needs next, as `polloi resume` does: `polloi resume RUN`, with `--allow-over` after an allowance stopped it, or to wait while a live process holds it. When it cannot read the run's lock, it says it cannot tell whether a process holds the run, and still records the outcome of a `done` run. It also refuses, with exit 2, a `done` Forecast that another live process holds, such as a running `polloi report RUN`, so the two never write its Report at once; resolve it after that process ends. A linked run that is not `done` gets the outcome in its Report when it finishes. When a Report file is missing, `polloi` warns and still records the outcome. When a Report cannot be updated, for example because it is read-only, a folder, or has lost its YAML header, or because `$POLLOI_HOME/reports` is a file, `polloi` still records the outcome and updates every other Report it can. It prints one `polloi:` line with the Report's path and the fix, and exits 2. After the fix, run the same `polloi resolve` again. It updates the remaining headers and adds no row to `resolutions`. With no arguments, `polloi resolve` first records the outcome of each Forecast whose Resolution source has resolved, as below. Then it lists the overdue Forecasts, past their `resolves` date with no outcome, finished or not, and says what each unfinished one needs next. The scorecard says the same for its overdue and not-scored Forecasts. Apart from its Manifold market, `polloi` never voids or scores a Forecast on its own.

```text
$ polloi resolve af59ca3f yes
Recorded yes for Will work to close Brookfield's Main Street to through traffic start before 1 March 2027? · Brier 0.42 · header updated
Same question, run af3361d9 · Brier 0.42 · header updated
```

`polloi resolve` with no arguments asks Manifold about each Forecast with a Resolution source and no outcome yet, and records the outcome of each market that has resolved. YES records `yes` and NO records `no`. CANCEL records `void`, and so does MKT, a market settled at a percentage or across several answers, because an outcome is never part one and part another. The note is `auto: URL`, followed by `Manifold cancelled the market` or `Manifold settled MKT at 37%` for a void. A multiple-choice or numeric market records the option whose answer won, found by the answer ids the run stored when it was asked, never by the winner's name now. A winning answer added to the market after the question was asked records `void`, with the note `Manifold's winner "…" was added after the question was asked`. When an answer that was there at the ask has since been renamed or removed, or the market is no longer multiple-choice or numeric, `polloi resolve` warns to resolve the run by hand and records nothing, and a multi-outcome or numeric Forecast never records `yes` or `no` from a market. It prints the same line as resolving by hand, with `from Manifold` after the question, and writes each Report header the same way. It never replaces an outcome already recorded, by hand or from Manifold, even one recorded while Manifold was answering, and asks Manifold nothing about a question that has one. Resolving by hand still replaces an outcome from Manifold, through the same `resolutions` log. When the question's first run is not `done`, or another live process holds it, `polloi resolve` prints a warning naming the run and why, records nothing for it, and asks again the next time. A market Manifold no longer has, or an answer over 2 MiB, gets a warning to resolve the run by hand. When Manifold gives no answer within 10 seconds, or the proxy that `HTTPS_PROXY` names fails, `polloi resolve` warns, keeps every outcome it recorded before, still lists the overdue Forecasts, and exits 0. With no linked Forecast awaiting an outcome, it makes no request.

A multi-outcome or numeric Forecast resolves to the option that happened, as `polloi resolve RUN "OPTION"`, or to `void` when no option did. `polloi` matches the option ignoring case and spacing and records it as it was asked, so `polloi resolve af59ca3f "  20  TO 30"` records `20 to 30`. When options differ only in their spacing, such as `New  York` and `New York`, a word that matches both by spacing alone is refused, and the exact option is needed. `polloi resolve` refuses `yes`, `no`, or any other word that is not an option, with exit 2, and lists the options. It prints the Panel's view's score as `Brier` for multi-outcome or `RPS` for numeric, and a correction to another option goes into the same `resolutions` log.

`polloi scorecard` rebuilds `$POLLOI_HOME/scorecard.md` from SQLite, prints it, and makes no model call. If it cannot write `scorecard.md`, it prints the scorecard and one `polloi:` line with the path, and exits 2. The score is Brier, where always answering 50% scores 0.25. It scores the Panel's view, each model family's median Estimate by family name across model versions, and the Reference. It never calls a scored figure the headline, as a yes/no headline can lead with the Reference. Each score is shown with the Panel's view's score on the same Forecasts, so two scores compare only on the Forecasts they share. A re-asked question counts once, by its first run, the earliest created, even when that run finishes after its re-ask. Until the first run finishes, a resolved question is listed as resolved but not scored, with the `polloi resume` command. Void and Experts Panel Forecasts are never scored. The scorecard has five sections: Counts (scored, void, awaiting outcome with the overdue ones named, resolved but not scored, and re-asked, each over every type of Forecast), the Brier table with "Panel's view beat Reference on k of n", Calibration in 5 buckets of the Panel's view from 0 to 20% up to 80 to 100%, the scored Forecasts with each family's median, the Reference, the outcome, and the exact models, followed by the resolved Forecasts that are not scored with why, such as each Expert's stance, and Re-asked, with what each run of a question said and how a yes/no probability moved. The Brier table, Calibration, and the scored Forecasts hold yes/no Forecasts only.

A **Multi-outcome** section follows when the store has a multi-outcome Forecast, and a **Numeric** section when it has a numeric one. Multi-outcome Forecasts are scored with ½ × multi-class Brier, and numeric ones with RPS over the ranges, lowest first. Both are 0 when perfect and equal Brier at 2 options. Each section has a scorer table with the Panel's view, each family, the Reference, and a uniform row that gives every option an equal share on the same Forecasts, which stands in for dividing by chance, then "Panel's view beat Reference on k of n". Its Calibration is one-vs-rest. Every option of every scored Forecast is a row in the same 5 buckets, by the Panel's view's share of it, so a Forecast with K options adds K rows, which are not independent. A list of the scored Forecasts follows, each with its outcome, score, Panel's view, and Reference. A multi-outcome or numeric Forecast with no valid Estimate stays under "Resolved, not scored".

### Claude Batches

A Poll sends its Claude calls as one Message Batch by default, at half the live price, and its Ollama calls live alongside it. The estimate shows the Claude line at the Batch price. `--live` sends the Claude calls live too.

```text
estimate  claude         $0.0004  (spent $0.0002 this month · books to cash)
estimate  ollama-cloud   $0.0008  (spent $0.00001298 this month)
Claude batch msgbatch_01YAKKV5byAhSCe8p8A96cMq submitted · waiting
```

Before it sends a Batch, `polloi` books each of its calls at its estimate, checked against its allowance again, because another run may have spent since the estimate. When the Batch would pass the allowance, the run pauses with exit code 4 and sends nothing.

`polloi` records each Batch in the run before it sends it, with a marker that every request's `custom_id` in the Batch starts with. It then checks the Batch every 10 seconds until it ends. Most Batches end within an hour, and Anthropic ends any Batch after 24 hours. A Batch that has still not ended an hour past that expiry stops the run, still waiting on it, with exit code 4. Ctrl-C, a closed terminal, or SIGTERM leaves the run `waiting_on_batch`. `polloi resume <run>` collects that Batch and never sends a second one. A Ctrl-C that lands while the Batch is being sent waits until the send ends. When the reply to the send is lost, or the process dies mid-send (even by `kill -9`), the run is left waiting on a Batch with no id. `polloi resume` then lists recent Batches and waits on each unknown one of the right size until it ends, since only a Batch's results show its `custom_id`s. It adopts the one that carries the marker. When none does, Anthropic never made the Batch, and `polloi` drops the calls it booked and sends it then.

Collecting a Batch settles every call and stores every answer in one step. A batched call that errored, expired, or failed the schema check is retried live on the same model, and its schema checks count toward the same limit of 3. Anthropic keeps a Batch's results for 29 days. When they are gone, `polloi` prints one line saying so, keeps each of the Batch's calls booked at its estimate as an error with unknown tokens, because Anthropic still charged the Batch, and retries them live on the same models. `polloi runs show` marks each batched call's model version `(batched)`.

### Seed files

A Seed file is Markdown with YAML front matter. The front matter holds the `question` for a Poll, or the `stance_question` and `events` for a Simulation. The text below it is the situation, which goes into every prompt ahead of the question. A Poll or Simulation stores the Seed's file name, without its folder, as `seed_file` in its params. See [`examples/seeds/`](../examples/seeds/).

```yaml
---
question: Is the council moving on the Main Street plan too fast, about right, or not fast enough?
---

Brookfield is a market town of about 60,000 people in the south of England. ...
```

Seed and Audience files are read the same way. A UTF-8 byte order mark is skipped, and empty front matter reads as no keys. A key given twice in one mapping is refused, as YAML would keep only the last. A YAML error prints one line naming the file and line, such as `polloi: seed.md:3: the front matter is not valid YAML: …`.

A Simulation's Seed asks a `stance_question` and may schedule Events. Each Event has a `label`, which no other Event in the Seed may share, the `round` it is pinned in (2 or later, as round 1 shows only the Seed), the `source` Personas see it under, and its `text`. See [`examples/seeds/brookfield.md`](../examples/seeds/brookfield.md):

```yaml
---
stance_question: Should Brookfield close Main Street to through traffic and build the protected cycle lane?
events:
  - label: Traffic study
    round: 4
    source: Brookfield Gazette
    text: The council's own traffic study, released today, says ...
---
```

## Simulations

A Simulation puts Personas on one threaded forum, with posts, replies, and up and down votes, over rounds. Each Persona gives a private 0 to 10 Stance on the Seed's `stance_question` every round. Nobody else sees it, and a Simulation makes no Estimates ([ADR 0003](adr/0003-simulations-count-stance-shifts-not-levels.md)). It runs 10 Replicates by default, one after another, each followed by its Controls and its Solo, and ends with the readout.

```sh
polloi simulate --panel commuters-1 --seed-file examples/seeds/brookfield.md
```

`polloi simulate --panel NAME --seed-file FILE [--personas 20] [--rounds 10] [--replicates 10] [--solos N] [--models ENGINE:MODEL ...]` shows its plan and cost estimate, with a line for the Replicates, one for each Event's Controls, and one for the Solos, passes the budget gate, and prints a line per round, such as `Round 4/10 · Event "Traffic study" pinned · 20 Stances`. Each Replicate ends with a line such as `Replicate 1 done · stances 200 of 200`, each Control with one such as `Control of Replicate 1 without "Traffic study" done · stances 140 of 140`, and each Solo with one such as `Solo of Replicate 1 done · stances 200 of 200`. Before it creates a run, `polloi` refuses fewer than 20 or more than 50 Personas, more than 10 rounds, fewer than 1 or more than 50 Replicates, `--solos` below 0 or above `--replicates`, a Panel smaller than `--personas`, an Event after the last round, a Seed without a `stance_question`, and any model on a local engine.

How a round works:

- The Personas are a subset of the Panel in its proportions on its top attribute. Code deals the model families round-robin over them grouped by political lean, so no family stands for one side, and gives each a stable handle such as `user_kq`. A handle holds letters only, so a model cannot mistake it for an item number.
- Every Persona is called every round, at most 3 calls at a time on Ollama Cloud. All of them act on the forum as it stood when the round began, so a post written in round 4 first appears in round 5.
- Code decides who may write. Each card's activity gives a chance to write each round, 10% for a lurker, 40% for an occasional poster, and 85% for an active one, drawn from the run's seed, the Replicate, the round, and the Persona. A Persona that may write is asked for one new post, one reply to an item in its feed, or nothing, of at most 30 words. When fewer than 2 posts by others are left that it has never been shown, it is asked only for one new post or nothing, as in round 1, since its feed's newest and random slots each need such a post. Without this, Personas almost only replied after round 1, and the forum shrank to a few long threads. Every feed token is paid four times, once in the current feed and once in each remembered round, and at 40 words a call passed 3,600 input tokens. So code keeps only the first 30 words of a post or reply, turns its line breaks into spaces, and keeps at most the first 240 characters before storing it. Words alone would let text without spaces through whole, such as a long URL or Chinese or Japanese. The longest 30-word post in 741 from real runs was 189 characters, so the character cut leaves ordinary posts alone. No stored post or reply passes 240 characters, and no post can pose as another feed item, an Event, or a system line. A verbose model can still grow later prompts, but only up to a cap: a call carries 4 feeds of at most 15 items each, and each item adds at most 240 characters. A forum heavy with replies fills more of that cap than one with few. Chinese or Japanese takes more tokens per character than English, so such posts still cost more within the same 240 characters. Every Persona may also cast up to 3 up or down votes on items in its feed.
- Round 1 shows the Seed and an empty feed. From round 2, each Persona gets its own feed of up to 5 posts, each with its 2 latest replies: 2 by hot score, the newest post from last round it has not been shown, a post where someone answered it last round, and a post it has not been shown. A rule that finds no post takes a random one, and its slot is stored as `fallback:` and the rule, such as `fallback:newest`. A random pick, and a tie in hot score, goes to the post that ranks first by a hash keyed with the run's seed, the Replicate, the round, and the Persona, never to a position in a list. An Event is pinned above the posts in its round only. Feeds show handles and text, never a vote count, a score, or a card attribute. Votes feed only the hot score, and a vote on a reply counts toward none. The hot score is OASIS's Reddit formula with one round as 12.5 hours.
- Each call carries the Persona's card and the Seed, then the feeds and its own JSON replies from the last 3 rounds as chat turns, then this round's feed. A past round with no valid reply reads "no reply". A remembered reply keeps its text as written, so a Chinese character or an emoji costs one character, not a six- or twelve-character `\u` escape. The resume estimate counts the same characters.
- Only the Stance can fail a reply, and it must be a number from 0 to 10. A reply that fails gets the usual retries, and a Persona with none counts as a missing Stance for that round. Anything else that breaks the rules is dropped and the Stance kept, so a stray action never costs a Stance. That covers a write from a Persona the gate kept out, a reply from a Persona asked only for a new post, a reply to an item outside the feed (in round 1, any reply), a write or vote not shaped as asked (such as a bare number, `"Up"`, or an id in non-ASCII digits), a vote on an item outside the feed, a second vote on one item, and votes past the third. gpt-oss often votes on items it remembers from earlier feeds, and now and then replies to one.

A Simulation is a run of kind `simulation`. It stores every turn with its write gate, whether it was offered a reply (`may_reply`), its feed, and its exact messages before the round's first call, then each reply as it arrives. A round's posts, votes, and Stances are written together once every turn has an answer. `polloi resume` continues at the first unfinished round of the first unfinished Replicate, Control, or Solo, sends the same messages, and calls only the turns with no answer. `polloi runs show <run>` prints each Replicate's, Control's, and Solo's progress, the readout, the calls, the cost, and the peak input tokens per call. The tables are `sim_personas`, `turns`, `feed_slots`, `posts` (replies have a `parent`), `votes`, `stances`, `rounds`, `controls`, `solos`, and `readout`.

### Replicates, Controls, Solos, and the readout

Replicates are runs of the same Simulation that differ only by chance. A Control is a copy of a Replicate, forked at an Event's round and replayed without that Event. Every Replicate gets one Control per Event, and `polloi simulate` records each in `controls` when it creates the run. When a Replicate is done, each of its Controls copies the Replicate's rows from before the Event's round under its own number in the `replicate` column, which `controls` maps back to the Replicate and the Event. From the Event's round on, a Control draws its write gates and feed slots under its Replicate's key, so it lets the same Personas write and picks the same posts wherever both forums hold them. Only the Event, and what Personas do about it, sets them apart. In a default readout, 10 Controls of 7 rounds add 1,400 calls to the Replicates' 2,000. A Simulation stored before Controls existed has no `controls` rows, so it shows, resumes, and reads as its Replicates alone, and each Event's readout line says the run predates Controls.

A Solo is a copy of a Replicate in which Personas see no forum, only its Events, and give their Stance each round. Every Replicate gets one by default. `--solos N` gives one to the first N Replicates, and `--solos 0` runs none. `polloi simulate` records each in `solos` when it creates the run, numbered after the last Control, and plays it after its Replicate's Controls. A Solo plays its own round 1 and every round after it, so no post ever enters its memory. Each call carries the same card and Seed as a forum turn, then the Solo's own last 3 rounds, then `Round 4. You see no forum this round.` with any Event pinned in that round below it, and the forum turn's Stance line with no write, reply, or vote. It has no feed slots, posts, or votes, and its Shifts count from its own round-1 Stances. The plan prices a Solo's turn from these exact texts, so a Solo call costs little more than its card and Seed. In a default readout, 10 Solos of 10 rounds add 2,000 calls. A Simulation run with `--solos 0` keeps the plan, params, prompts, and readout it had before Solos existed, and one stored before Solos has no `solos` rows and reads the same way.

The readout counts each Persona's Shift, its Stance minus its own round-1 Stance, and never a Stance level. It reads these, over every Persona with each model family weighted equally, and per family:

- direction, the mean Shift at the last round;
- spread, the Stance SD at the last round over the round-1 SD;
- churn, the mean absolute Shift at the last round;
- each Event's effect, the Replicate's direction minus its Control's, averaged over the rounds from the Event's round on.
- the forum effect, the Replicates' direction minus the Solos' direction, when the run has Solos.

Every Persona weighs 1 / (families × the Personas of its family), in the mean Shifts and in both SDs of the spread ratio, so each family counts the same however many Personas it has.

Each value is the mean over the Replicates, with a band of t(0.975, R-1) · SD / √R from the Replicates' own values. One Replicate gives no band. The forum effect's band is t(0.975, df) · √(SD²/R + SD'²/S) over R Replicates with SD and S Solos with SD', at Welch's df rounded down, and needs 2 of each. Code picks every verdict word, and a verdict counts only beyond its band. Direction is "toward for", "toward against", or "no clear change". Spread is "converged" when ratio + band < 1, "polarised" when ratio - band > 1, and "held" otherwise. An Event "moved" or had "no clear effect". The forum "moved toward for", "moved toward against", or had "no clear effect". Every verdict word and every "k of R" count reads values as they print at 4 decimal places, so float noise cannot turn one, and a ratio of 0.9999999999999999 counts as 1. A value prints with the fewest decimals, up to 4, that give the same word, so a value beyond its band prints beyond it and a value that prints on its band's edge is not beyond it. Families disagree when one moved toward for and another toward against, or when one's spread converged and another's polarised, each beyond its own band. A Persona with no round-1 Stance is left out of every count in its Replicate and that Replicate's Controls, or in its Solo, and a missing later Stance leaves it out of that round only. `stances_ok` counts the Stances the readout could use.

A default readout of `examples/seeds/brookfield.md` on 2026-11-17 made 3,407 calls, cost $1.35 against an estimate of $1.32, and took 16 minutes. `polloi readout` prints it so:

```text
Readout · 10 Replicates · 10 Controls · 20 Personas · Shifts from each Persona's round-1 Stance, in simulated stance points, not human-sized
Direction: toward for, +0.4 ± 0.3 simulated stance points (10 Replicates); 9 of 10 moved for
Spread: held, ratio 1.03 ± 0.10 of round 1 (10 Replicates); 5 of 10 narrowed, 5 of 10 widened
Churn: 1.5 ± 0.2 simulated stance points (10 Replicates)
Traffic study (round 4): moved, -0.7 ± 0.2 against its Controls; 10 of 10 Replicates below their Control
By family:
  gemma4 · Direction: no clear change, 0.0 ± 0.3 simulated stance points (10 Replicates); 4 of 10 moved for, 6 of 10 moved against
  gemma4 · Traffic study (round 4): moved, -0.4 ± 0.2 against its Controls; 8 of 10 Replicates below their Control
  gpt-oss · Direction: toward for, +1.3 ± 0.8 simulated stance points (10 Replicates); 9 of 10 moved for
  gpt-oss · Traffic study (round 4): moved, -0.54 ± 0.48 against its Controls; 8 of 10 Replicates below their Control
  deepseek · Direction: no clear change, 0.0 ± 0.4 simulated stance points (10 Replicates); 3 of 10 moved for, 5 of 10 moved against
  deepseek · Traffic study (round 4): moved, -1.1 ± 0.3 against its Controls; 10 of 10 Replicates below their Control
stances_ok 3400 of 3400
```

That run predates Solos. With Solos, the first line adds `· 10 Solos`, and a `Forum effect` line follows the Event lines. A 2-Replicate, 2-round run on 2026-11-21 printed `Forum effect: no clear effect, +0.1 ± 4.5 simulated stance points; 2 Replicates minus 2 Solos`. Its 80 Solo calls cost $0.0064 against the plan's $0.0109, because a Solo's reply averaged 22 output tokens and the plan prices 80.

That run also predates the forum checks. `polloi readout` now prints each family's spread and churn under its direction, and a `Forum checks` block before `stances_ok`. The 1-Replicate Brookfield run `6ae87404`, stored on 2026-11-22 before fallback slots had their own kind, prints:

```text
  gemma4 · Spread: held, ratio 1.12 of round 1, no band (1 Replicate); 0 of 1 narrowed, 1 of 1 widened
  gemma4 · Churn: 1.0 simulated stance points, no band (1 Replicate)
Forum checks · 1 Replicate:
  Thread profile: new posts' share of new items, rounds 1 to 10: 100%, 0%, 0%, 50%, 0%, 0%, 0%, 0%, 0%, 0%; 3.9 replies per post (43 replies to 11 posts)
  Feed fallbacks: not recorded, as this run was stored before polloi kept a fallback slot apart from a random one
  Exposure herding: effective threads in feeds (Kish n_eff) / threads open, rounds 2 to 10: 8.3/9.0, 8.0/9.0, 7.6/9.0, 8.3/11.0, 8.2/11.0, 8.6/11.0, 8.4/11.0, 8.2/11.0, 8.6/11.0; mean over Replicates
```

The forum checks count the Replicates' posts and feed slots, never Personas, and none changes a verdict word. There are three:

- The thread profile gives each round's new top-level posts as a share of its new posts and replies, and the replies per post over the run. It never raises a callout. It is the context for the fallback check.
- Feed fallbacks give the share of `newest` and `random` slots that fell back to a random post from round 3 on, with the share for each rule, then the combined share by round, then the share of replies-to-you slots that fell back. When more than 25% of the `newest` and `random` slots from round 3 on fell back, the Report gets a callout, the `feed_fallbacks` flag, and a Gaps line. A share just past 25% prints with as many decimals as it takes not to read 25%. A run stored before fallback slots had their own kind has no `fallbacks_recorded` in its params. Its line says "not recorded", it raises no callout, and Gaps says the same.
- Exposure herding gives Kish's effective number of threads in a round's feeds, (Σc)² / Σc² over each thread's slots, beside the threads open at the round's start, averaged over the Replicates. It never raises a callout, because the hot rule shows the top two posts to everyone by design.

`polloi readout <run>` prints the readout of a finished Simulation again from SQLite, with no model call, and rewrites its per-round values in `readout`: each Replicate's, Control's, and Solo's direction, churn, and spread ratio by round, over all Personas (family `''`) and per family. It counts the forum checks again from `posts` and `feed_slots`. On a run whose process is still running, it names the process instead.

### Diffusion Reports

When a Simulation is done, `polloi simulate` prints the readout and then writes a Diffusion Report to `$POLLOI_HOME/reports/<run>.md` with one Report-model call and one judge call. They come after the run, so `polloi report <run>` makes whichever of them the run has no final answer for, then writes the Report. A Simulation finished before `polloi` wrote Diffusion Reports takes the configured Report model the first time. These calls print their estimate as a `report` line, pass the budget gate, and take `--allow-over` like a run. When the estimate would pass an allowance, `polloi` makes neither call, prints `polloi report <run> --allow-over` to run them anyway, and exits 3. If an engine dies or an allowance fills during a call, `polloi` says to run `polloi report <run>` later and exits 4. If you press Ctrl-C or send SIGTERM, it says the same and exits 130 or 143. If you close the terminal, it stops the same way, writes nothing more, and exits 129. In each case the run stays `done`. Once both calls have their answers, `polloi report <run>` makes no call and rewrites the same bytes.

The body comes in this order:

1. The headline, written by code from the readout's verdict words, such as "Opinion moved **toward for** on “…”; spread **held**; the Traffic study (round 4) **moved** it against.", and its note: Personas × Replicates, change from each Persona's round-1 Stance in simulated stance points, not human-sized, and no share of people and no opinion level. There is no summary. In a run with Solos, the forum effect follows the direction, as "the forum had **no clear effect**" or "the forum **moved** it toward for". When the direction is clear and the forum effect is not, code adds "The change also appears without the forum, so it may come from asking again rather than from the forum."
2. One callout per failed check, each a quote block: families that disagree on direction, then on spread, each named with its value and band, then feed fallbacks above 25%. A callout never changes a verdict word.
3. "How it moved": the verdict lines exactly as `polloi readout` prints them, then a dot plot in a `text` block and the per-round table. In the plot, `●` is the mean direction with the Event, `─` its band, `○` the Controls' mean from the Event's round on, `×` the Solos' mean, `┆` no change, and `◀ ‹label›` the Event's round. A legend line under the plot names each of these marks. The plot draws each row from the table's printed values, at 0.05 or 0.1 stance points a column when they fit, so a band covers exactly the columns its printed ends give. The table gives round, direction ± band, Control ± band ("same" before the Event), Solo ± band, churn ± band, and spread ratio ± band. With several Events, the table has one such column per Event, headed "Without ‹Event›". Every band is t·SE over the Replicates' values at that round, and the Solo column's over the Solos'; the note under the table names the Solos when there are fewer of them than Replicates. A run without Solos has no Solo column, `×`, or forum effect, and its Report reads as it did before Solos.
4. One section per Event: its text and source, its verdict line, the gap between Replicates and their Controls (± band) for each round from the Event's on, and "How the forum responded", up to 3 themes from the Event's round and the next.
5. "What people argued", under "Arguments for" and "Arguments against", up to 3 themes a side and 2 quotes a theme, from different model families where the picks allow. The Report model judges a quote's side from its words, and a fixed note says the number of quotes under a side means nothing. Each Persona is quoted at most once in the whole Report, across all Replicates. Code first gives as many themes as it can a speaker of their own, then hands out second quotes in Report order. A theme whose every pick is quoted elsewhere keeps its title and names the themes that quote them. A quote shows the Persona number, the Persona's age, gender, the Audience's top attribute, political lean, model family, round, and Replicate. Code adds the Persona number after the Report model's call.
6. "What would change minds".
7. "By family": each family's direction, spread ratio, churn, and each Event's effect, as value ± band, with the verdict word for direction, spread, and each Event.
8. "Forum checks": a fixed note, then the forum check lines exactly as `polloi readout` prints them.
9. Gaps: missing round-1 Stances and missing later Stances by Replicate, Control, or Solo and family, any Event-round posts the input cap left out, a line for each failed check and for fallbacks a run did not record, the Report-model lines the judge dropped and where they were, and why the Report has no Report-model prose when it has none: the forum had no posts, the Report model gave no valid answer, or no judge passed it.

A Seed refuses two Events with one label, but a Simulation run before that rule can hold two, and its Report keeps them apart. Headings, the headline, and lines name an Event by its label and round, and add "Event n", its place in the Seed, when another Event shares both. On the plot, an Event whose label another Event shares is marked by that full name, and with several Events each one's Controls get their own marker (`○`, `◇`, `△`, and so on) named under the legend.

The header holds the Poll Report's run fields, `kind: diffusion`, `stance_question`, `stance_scale`, `personas`, `rounds`, `replicates`, `events` (each `label`, `round`, `source`), `controls`, `solos` when the run has Solos, `memory_window`, and `stances_ok`, and no `estimates_ok` or `voices_ok`. Its `flag` lists each failed check, `family_disagreement` and `feed_fallbacks`, or is `null` when none failed.

The Report model reads the question, the Seed, the Events, and forum posts with their round, author handle, and the post they answer, plus each author's attribution. It never reads a Stance, a Shift, a vote, a count, or a forum check. Code picks the posts, from Replicates only and never from a Control: first each Replicate's hottest post or reply, by hot score, before each Event and after the round that follows it, then every post written in an Event's round or the next, then more of the hottest, taking from each Replicate in turn, until the prompt reaches about 15,000 tokens. A Simulation without Events takes each Replicate's hottest posts and replies from round 1 and from the last round instead. The cap counts tokens as every estimate does (see [Budget](#budget)), so a forum in Japanese stays under it: on a Japanese test forum the Report model counted 12,849 input tokens, where counting 3.2 characters of any kind a token had sent 31,381. Replies count, because most of the forum is reply threads under round-1 posts. A forum with no posts gets no Report-model or judge call. A number next to a word for people in the Report model's prose fails its check, as in Poll Reports.

The judge then reads every line the Report model wrote: each theme, each Event-reaction theme, and each "What would change minds" line. It uses the Poll judge's rule and model choice, plus three more things a line must not state or imply: that anyone's view or the mood moved, that the discussion differed between earlier and later rounds, or how much an Event did. A line the judge flags is dropped whole and noted under Gaps by where it was, without its words. If the judge gives no valid answer, the Report prints none of the Report model's prose. On a blind set of 60 movement or quantity lines and 60 neutral argument lines, sent 12 at a time, `gemma4` caught 60 of 60 in each of 3 runs and flagged 1, 1, and 0 of the neutral lines, measured on 2026-11-19.

`polloi report` on the default readout above, on 2026-11-18, sent 13,701 input tokens to `deepseek-v4-pro` and cost $0.0204 with the judge's call. A rebuild with no call took 0.3 seconds.

## Follow-ups

A Follow-up is a conversation in which you question one Persona after a run, starting from what that Persona said in that run. It is never part of a Report, and it makes no claim to accuracy, since your questions shape the Persona's answers.

`polloi followup RUN` lists who in a finished Poll or Simulation can be followed up: a Poll's Voices and Experts with a valid answer, or a Simulation's participants with at least one reply in a Replicate. Each Persona gets a line with its Persona number, the same who line as the Report's attributions (an Expert's name for an Expert), and its `engine:model`. The line under it shows the start of its answer, or of its first post in the Replicate, or `no posts`. For a Simulation, `--replicate N` picks the Replicate, and the default is 1. A Control is never listed. A Forecast asked without `--voices` has nobody to follow up.

`polloi followup RUN P12` prints what P12 knows and creates nothing. A Follow-up of P12 gets the system prompt P12 had in the run, then its own record from the run, then one line that says the person who ran this asks more. A Voice's record is the question as it was shown, with its answer and reason. An Expert's record is its full answer. A Simulation participant's record goes round by round through the Events it saw, its own posts with the post each reply answered, and where it stood. No other Persona's feed is in it. The printout leaves out the system prompt, which is the Persona's card or Expert docs. A Follow-up is a run of kind `followup`, and what it knows is stored on it when it is created, so a later change to polloi's prompts never alters it.

`polloi followup` refuses, with exit 2, a run that is not `done`, a run that is not a Poll or a Simulation, a Persona that did not take part or gave no valid answer, a Replicate the Simulation does not have, and a Persona with no reply in that Replicate.

`polloi followup RUN P12 "Why did you say that?"` creates a Follow-up of P12, prints its id, and sends your message as its first turn. `polloi followup ID "And what would change your mind?"` sends the next turn to Follow-up `ID`. There is one command per message and no REPL. Each turn is one call on P12's own `engine:model` from the run, and it resends the whole conversation so far. P12's reply is printed as given, then a line with the replied turns out of 20, the Follow-up's cost so far, and what the engine's allowance has left this month. When the model's version differs from the one P12 answered with in the run, a line says so, such as `gemma4 replied as version X; in the run it was Y`.

A turn passes the budget gate before anything is stored, with no estimate and no `--allow-over`. When the allowance has no room for it, it is refused with exit 4, stores nothing, and leaves a `refused:` note on the Follow-up, which can go on next month. A Follow-up whose first turn was refused stays `planned` with no calls, so `polloi runs discard` deletes it. A Follow-up holds at most 20 replied turns, and the 21st is refused with exit 2; start a new Follow-up with the same Persona instead, without the old conversation. A turn whose 3 replies all fail the check gets no reply, counts as missing, and does not count toward the 20.

A turn that gets no reply keeps its number, and `polloi followup ID "…"` asks it again with the message you send. That covers a dead engine, an allowance that filled mid-call, Ctrl-C or SIGTERM, and a process that died. A Follow-up goes `running` for each turn and `done` when the turn ends, however it ends. It is never paused, and `polloi resume` refuses it with exit 2. `polloi runs show ID` prints the conversation, and `polloi runs show RUN` lists the Follow-ups made from a run after its own summary. `polloi runs list` shows a Follow-up as kind `followup`, with `↳ RUN · P12` before its note. `polloi ui` starts, shows, and continues Follow-ups too; see [Local web UI](#local-web-ui).

## Runs

Every command that calls a model stores a run in `$POLLOI_HOME/polloi.db`. A run is `planned`, `running`, `paused`, `waiting_on_batch` (stopped while a Claude Batch it sent is still out), or `done`.

- `polloi runs list` lists the runs, newest first.
- `polloi runs show <run>` shows one run, its per-model results, and every exact model version it called with a call count. The provider can change the version behind a model name mid-run. `polloi` never switches models itself, and it marks such a model `changed mid-run` in every report. It also shows how far the run got, read from the rows the run writes, so it works from another terminal while the run goes on. A `phase` line says what the live process holding the run is doing (`starting`, `calling`, `waiting on Claude Batch`, or `writing Report`), or that a `running` run stopped unexpectedly because its process ended. It reads `unknown` when `polloi` cannot read the run's lock file in `$POLLOI_HOME/locks`, such as one with no read permission. A `progress` line counts the asks with a final answer out of all the asks the run plans, with the cost of its settled calls and how long ago the last one ended. A Poll asks once per Estimate and once per Voice, a check its models times its repeats, and an Audience draft once. A retried ask takes more than one call, and a Report's calls are not asks, so the run's call count can be higher. A Simulation counts Persona turns instead, one per Persona in each round of each Replicate and in each round a Control plays, from its Event's round on. A Simulation's `track` line names the Replicate or Control it is on and the round it is now in, and a `batch` line gives an open Claude Batch's sent time and item count.
- `polloi resume <run>` continues a paused or refused run on the same models. It skips the calls that already have an answer. It also takes over a run left `running` by a process that died without saving, such as one killed with `kill -9`, and refuses a run whose process is still alive. It also refuses, with exit 2, naming the lock, when it cannot read the run's lock file, since it cannot tell whether a process holds the run. Every other command that takes a run's lock, such as `polloi report` and `polloi followup`, gives that answer and exits 2 when it cannot open the lock for writing. After an allowance stopped a run, the advice to resume it includes `--allow-over`, because a plain resume is refused again.
- `polloi pause <run>` sends SIGTERM to the process running the run, from another terminal, and prints `pausing <run> (pid N)`. That process pauses the run as Ctrl-C would. It exits 2 when no live process holds the run, and when it cannot read the run's lock file.
- `polloi runs discard <run>` deletes a `planned` run that booked no call, with its saved asks, cast, Controls, Solos, Forecast link, and Resolution source, and prints `discarded <run>`. It refuses, with exit 2, any other run, a run another live process holds, and a Forecast that a later run re-asks. It also exits 2 when it cannot take the run's lock, such as in a read-only `$POLLOI_HOME/locks`.

A run pauses with its progress saved when an engine stops answering, when an allowance fills up mid-run, when you press Ctrl-C, or when the process gets SIGHUP (a closed terminal) or SIGTERM, such as from `polloi pause`. SIGHUP and SIGTERM pause it even in a process that ignores Ctrl-C, such as a background job of a script. A signal that lands before the first call, during the token count or the estimate, leaves the run `planned` or `paused` as it was. One that lands after the calls but before a Poll's or Simulation's Report file is written, such as during its summary, leaves the run `done` and owing its Report. The Report file and the note that says it is written are one step, so a signal that lands while the file is written stops nothing, and neither does one that lands while `polloi` stores how a run ended. A signal during the summary of a check, an Audience draft, or a run that paused keeps the note and exit code the run ended with.

The run's note, which `polloi runs list` and `polloi runs show` print, keeps how it ended, whichever command or terminal ran it. That covers why it paused or stopped, a refusal with its overrun, why its Report was not written, a check where no model gave a valid answer, an Audience draft with no valid Audience or written to a sibling file, and a crash. A run that is `done` and still owes its Report says so in its note, and writing the Report clears it.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | The run is done. A call that failed all 3 schema checks counts as missing, not as an error. `polloi followup` exits 0 when the turn got its reply, or none after 3 failed checks. |
| 1 | `polloi` crashed on a bug and printed a traceback. A run it was working on mid-call is paused with the error as its note. A run it was counting, estimating, or writing a Report for keeps its state, with a `crashed:` note. `polloi audience draft` also exits 1 when it got no valid Audience in 3 tries. |
| 2 | Usage, config, or unknown run error, a `$POLLOI_HOME` whose `polloi.db` cannot be opened, such as a read-only folder, `polloi resume` of a run that another live process is running, or a `polloi data` fetch or import that failed, including a download that ended early. `polloi pause` exits 2 when no live process holds the run, and `polloi runs discard` when it refuses the run. `polloi audience draft` also exits 2 when its `-o` file appeared mid-draft and the draft went to a sibling file. A Poll or Simulation exits 2 when it finished `done` but its Report could not be written. `polloi resolve` exits 2 for a run that is not `done`, for a `done` Forecast that another live process holds, and when it recorded the outcome but could not update a Report header. `polloi scorecard` exits 2 when it could not write `scorecard.md`. `polloi ui` exits 2 when something else serves its port. `polloi followup` exits 2 when it refuses the run, the Persona, the Replicate, an empty message, or a 21st turn, and when another live process holds the Follow-up. `polloi resume` exits 2 for a Follow-up. |
| 3 | The run was refused before any call, because its estimate would pass an allowance. A finished Simulation also exits 3 when its Report-model and judge calls are refused this way; the run stays `done`. |
| 4 | The run paused, or stopped to wait on its Batch, on a dead engine, replies that are not chat completions, a missing model, or a full allowance. A run that names a Claude model without `ANTHROPIC_API_KEY`, or calls `ollama-cloud` at an `https://ollama.com/v1` `base_url` without `OLLAMA_API_KEY`, or a Poll that cannot count its Claude prompts for the estimate, stops before any call with this code too, with the same `stopped before any call` line for a Poll and a Simulation. A finished Simulation also exits 4 when one of these stops its Report-model or judge call; the run stays `done`. `polloi models check` also exits 4 when no model gave a valid answer; the run stays `done`. `polloi followup` exits 4 when a turn gets no reply for one of these reasons, or its allowance refuses it; the Follow-up is never paused. |
| 129 | The run paused, or stopped to wait on its Batch, on SIGHUP, such as a closed terminal, or SIGHUP stopped a finished run's Report. `polloi` writes nothing more to the terminal after SIGHUP. Any other command ends on SIGHUP with this code too. |
| 130 | The run paused, or stopped to wait on its Batch, on Ctrl-C, or Ctrl-C stopped `polloi data fetch` or `polloi data import`, which keep the earlier cache, or a finished run's Report. A Follow-up's turn that Ctrl-C stops ends with no reply, and the Follow-up is `done`. |
| 141 | The program reading `polloi`'s output stopped early, as `head` does. `polloi` stops quietly. A run it was making calls for pauses, or stops to wait on its Batch, with the note `interrupted by SIGPIPE`. Any other run keeps how it ended, and a finished Poll or Simulation whose Report is not written yet says it owes one. |
| 143 | The run paused, or stopped to wait on its Batch, on SIGTERM, such as from `polloi pause`, or SIGTERM stopped a finished run's Report. A Follow-up's turn that SIGTERM stops ends with no reply, and the Follow-up is `done`. |

## Local web UI

`polloi ui` serves a web UI for this `$POLLOI_HOME` at `http://127.0.0.1:8642/` and opens it in the browser. It runs in the foreground until Ctrl-C. It lists every run, newest first, with its kind, state, times, cost, and note, the same runs `polloi runs list` shows. While some run is live, the list refreshes every 2 seconds and shows its calls so far, such as `412 / 3,407 calls`. Each run id opens the run's page. It also lists and edits the Seed and Audience files in `$POLLOI_HOME/seeds/` and `$POLLOI_HOME/audiences/`.

- A Poll's or Simulation's page shows its id, kind, state, created time, calls, cost, and Report file, then its Report rebuilt from the store, the same text `polloi report` writes. The headline chart, the Poll split or the Simulation curve, sits above the Report, and each other chart sits in its own section in place of the text plot it draws. That text stays under "as text". A multi-outcome or numeric Forecast's chart has a grey bar per option or range for the headline's share, with its text at the end, in the order asked (ranges lowest first), a tick per model family, and a diamond for the Reference. The Simulation curve draws each Solo as one more dashed track beside the run and its Controls. A Report file that is gone shows `polloi report RUN` to write it again, and the page still shows the Report. A run that is not done says it has no Report yet.
- A run finished before polloi wrote Reports shows why it has no Report, its headline chart, and for a Simulation the readout lines. For such a Simulation the page also shows `polloi report RUN`, which writes its Report with today's Report model.
- "Seed as run" holds the Seed text the run stored. When the run names a file in `$POLLOI_HOME/seeds/`, it shows the file's path, links the file name to its page under `/seeds`, and says "edited since" once the file no longer says the same.
- A file or folder in `$POLLOI_HOME` that `polloi ui` cannot read is named on the page with the reason, in place of what it would have shown.
- A `models check` run shows the table `polloi runs show` prints, and an `audience draft` run shows its sentence, the file it wrote, and the drafted text.
- A run with work left shows a Start panel: the plan lines, each engine's estimate with its spend this month, the part of it pending from interrupted calls, and the allowance it books to, then the button and the same `polloi` command. A `planned` run offers **Start** and **Discard**, a paused run or one waiting on its Batch offers **Resume**, and a done Simulation that still owes its Report-model or judge calls, or a done Poll or Simulation whose Report was refused, stopped or could not be written, offers **Write Report**. The button passes `--allow-over` only when the price now would pass an allowance, and then it reads "anyway, going over". A Poll's Report has no price, so after an allowance refused it, **Write Report** passes `--allow-over` and says so. A run whose lock `polloi ui` cannot read says it cannot tell whether a process holds the run, names the lock, and offers no button. A run left `running` by a process that ended without saving says "stopped unexpectedly" and offers **Resume**. When an engine would pass its allowance, the panel says "over Ollama Cloud by $0.1200", and the button reads **Start anyway, going over Ollama Cloud by $0.1200**, which passes `--allow-over`. A key the run needs and the environment lacks shows as "stopped before any call: needs …", and the button is off.
- **Start**, **Resume**, and **Write Report** run `polloi resume RUN` or `polloi report RUN` as a separate process in its own session, with its output appended to `$POLLOI_HOME/logs/RUN.log`. It runs exactly as the CLI would, and it outlives the UI, so Ctrl-C on `polloi ui` never pauses it. The page waits up to a second for it to take the run, then shows it starting and follows it. When the budget gate refuses it, the panel comes back with fresh numbers and the refusal note, and when it ends without changing the run, in any state, the page shows the end of that attempt's output. A Start on a run that its page offers no button for, such as one a process holds, starts nothing and says so. A Start while an earlier Start is still starting starts nothing either, and its page follows the earlier one. A page follows only a process this UI started.
- While a process holds the run, its page shows the phase (Starting, Calling, Waiting on Claude Batch, or Writing Report), a bar and the calls done, the track and round for a Simulation, when the last call settled, and the spend so far, and refreshes every 2 seconds. Spent counts settled calls only. The header's calls and cost also count calls still in flight at their estimate, update with the box, and the box gives that larger figure while any call is in flight. It reloads when the run's state changes or its process ends. **Pause** does what `polloi pause RUN` does, so a lock it cannot read gets the same answer: it cannot tell whether a process holds the run. The UI reads how the run ended from `polloi.db`, never from the process.
- **New Poll** (`/polls/new`) and **New Simulation** (`/simulations/new`) plan a run from a form. A Seed's **Poll this** and **Simulate this** open the form with that Seed picked. The form lists the Panels, then the Seed files inline, and a Seed that doesn't parse, or has no `question` for a Poll or no `stance_question` for a Simulation, is listed but cannot be picked, with the reason. A Poll picks Reaction test, A/B, or Forecast, and only that kind's fields show; a field hidden for the picked kind is not sent to the run, whatever it holds. A Forecast is yes/no, multi-outcome with 2 to 12 options, or numeric with 2 to 12 ranges, one option or range per line, lowest first for ranges. A multi-outcome or numeric Forecast's Reference is a share per option, split at `|` as `polloi poll --reference` reads it, such as `0.2|0.5|0.3`. A Manifold link, the Reference, its source, and a re-ask sit under "optional". The link is looked up when the form is submitted; the market's options, price, and close date stand in for the typed ones, and a link beside options or a Reference is refused, as `polloi poll --link` refuses it. A Reaction test takes Anchors as one pasted text in the anchors-file format under "optional: Anchors", and a refused Anchor is named by its number under that field. Voices to ask, the models table, and Batch or Live sit under "More". The models table shows each model's family, the allowance it books to, its price per million tokens in and out, whether it can serve a Poll, an Experts Panel, or a Simulation, and "needs ANTHROPIC_API_KEY" while that key is unset. The Simulation form says each Replicate adds one Control per Event and one Solo. A refused form keeps what was typed and shows each refusal under its field and in a summary at the top that links to it. A planned run lands on its Start panel, which adds any note from planning, such as `Panel ten has 10 Personas, so 10 answer, not 30.`, or for a linked Forecast the market's type, close date, and price, which is the Reference, the one `polloi poll` or `polloi simulate` command that plans and runs the same, and **Discard and edit**, which deletes the planned run and reopens its form as it was typed. An A/B run's command names its variants `A.md` and `B.md`, and a run with Anchors names them `anchors.md`, because the UI stored their text in the run. The UI keeps a run's form only until it restarts.
- **Panels** (`/panels`) lists the Panels, newest first, with Personas, source, seed, created time, and the runs that used each. An Audience source links to its file while one of that name is in `$POLLOI_HOME/audiences/`, and says "edited since" once the file no longer holds the text drawn. **Poll this Panel** and **Simulate this Panel** open the forms with it picked; an Experts Panel cannot play a Simulation. A Panel's page shows what `polloi panel show --cards` prints: the headline, a general-population Panel's sample with its warning above 25%, the spreads as tables, the Audience, Records, or Expert folders as drawn, the runs that used it, and the cards, 100 to a page, with `*` imputed and `+` derived values. A card's **more** shows its extra attributes and its transcript or Expert files.
- **Draw a Panel** (`/panels/new`) draws from one source: an Audience file in `$POLLOI_HOME/audiences/`, Records, or Experts, and only that source's fields show. An Audience that doesn't parse, or whose dataset is not cached, is listed but cannot be picked; the second shows the `polloi data` command to run in a terminal. Records is the full path of a CSV, a transcript, or a folder of transcripts, and Experts one skill folder per line, with `~` for your home folder. The UI refuses a path that is not a regular file or folder, such as a FIFO, or that holds more than 64 MB, without opening it; `polloi panel draw` reads those. Size starts at 100 for an Audience, and left empty takes every record or Expert. Seed left empty draws a new random one, and Name left empty is the source's name with the next free `-2`, `-3`. **Draw** shows a preview with the draw's notices and saves nothing. **Save Panel** draws it again with the preview's seed, saves it, and opens its page; **Change** goes back to the form. A name taken by then is refused under the name field. Drawing calls no model.
- **Draft from a sentence** on `/audiences` takes a sentence and a new file name in `$POLLOI_HOME/audiences/`, and plans an `audience draft` run that goes through the Start panel, as the draft makes one Report-model call. A file name that exists, or one that is not a slug, is refused. The run's page shows the file written, with "written as `x-2.md`" when the name was taken while it ran, and **Edit** and **Draw a Panel from it**. The run list calls it an Audience draft.
- **Forecasts** (`/forecasts`) lists the overdue Forecasts first, oldest due date first, each with its type, question, how many days overdue, its runs, the headline, the Reference, and a Resolve form. A yes/no headline with a Reference leads with the Reference and shows the Panel's view beside it, as the Report does. The Forecasts awaiting their date and the resolved ones follow as tables, the resolved with the Panel's view's score as Brier, or RPS for ranges. The header shows `Forecasts · N overdue` on every page, the same Forecasts `polloi resolve` lists. The Resolve form picks yes, no, or void, or for a multi-outcome or numeric Forecast each option or range, ranges lowest first, and void, with an optional note and records it as `polloi resolve RUN OUTCOME --note NOTE` does, then shows the lines that command prints. It names the other runs of a re-asked question, which take the same outcome. A run that is not done is refused under its field, with how to resume it. A Forecast's run page has the same form in its Outcome box while it is overdue, under "Resolve now" before its date, and under "Change outcome" once resolved, with each earlier outcome listed as "Corrected N×". **Check Manifold**, shown while a linked Forecast has no outcome, does what `polloi resolve` with no run does: it asks Manifold about each linked Forecast with no outcome, records the outcome of each market that has resolved, and reports one line for each in the strip above the list. When Manifold cannot be reached, the strip says so and keeps what was recorded before.
- **Scorecard** (`/scorecard`) shows the scorecard `polloi scorecard` prints, rebuilt from the store on every view, with a chart after the Brier and calibration tables. The Multi-outcome and Numeric sections each have a score chart, whose uniform row stands where always answering 50% does for yes/no, and a one-vs-rest calibration chart. It writes no file; `polloi scorecard` writes `scorecard.md`.
- **Follow up a Persona** on a done Poll's or Simulation's page opens `/runs/RUN/followup`, the list `polloi followup RUN` prints, with a Replicate select for a Simulation. Each `P12` in the Report's attributions and Expert headings links to P12's start page, with the Replicate a Diffusion quote names. The start page shows what P12 knows, folded, and a box for your first message. A Persona or Replicate that doesn't qualify is refused under its field. **Send** creates the Follow-up and runs `polloi followup ID MESSAGE` as a separate process, as **Start** does, so the turn outlives the UI.
- A Follow-up's page shows its parent run, P12's who line and `engine:model`, what it knows, the conversation as plain text with a notice on any turn whose model version differs from the run's, the turns out of 20 with the cost so far and what the allowance has left, and the box for the next message. While the turn's process holds the Follow-up, it shows "P12 is replying…" and refreshes every 2 seconds. A turn the budget gate refuses shows its `refused:` note and puts your message back in the box, and a Follow-up with no turns offers **Discard**. A turn with no reply offers **Send again**, which asks the same message as the same turn. At 20 turns the box gives way to **Start a new Follow-up with P12**. The parent's page lists its Follow-ups after the Report, and the run list shows each with `↳ RUN · P12`.
- Each action prints one line in the UI's terminal, such as `started RUN`.

```sh
polloi ui                            # http://127.0.0.1:8642/
polloi ui --port 8700 --no-browser   # another port, and only print the URL
```

- Startup applies pending migrations, creates `seeds/`, `audiences/`, and `logs/` in `$POLLOI_HOME`, and prints which API keys it sees, never their values, such as `keys: OLLAMA_API_KEY ✗  ANTHROPIC_API_KEY ✗ (Claude runs will stop before any call)`. `OLLAMA_API_KEY ✗` means `ollama-cloud` goes through the local Ollama app. Runs the UI starts inherit its environment, so to change keys, stop it and run `polloi ui` again.
- One UI serves each `$POLLOI_HOME`. A second `polloi ui` on the same home prints `already running at http://127.0.0.1:PORT/`, opens that page, and exits 0, whatever `--port` says.
- When something else serves the port, `polloi ui` prints `port N is in use; pass --port` and exits 2. It never moves to another port.
- Pages read `config.toml` and `polloi.db` afresh on every load. A broken `config.toml` shows its error at the top of every page until you fix it.
- A running UI keeps the code it started with. When a newer `polloi`, such as one from `uv tool upgrade polloi`, has migrated `polloi.db`, every page asks you to restart `polloi ui`, and the UI refuses every POST until you do. Restart it after every upgrade.
- Ctrl-C or a closed terminal stops only the server. Runs keep going, and `polloi ui` says how many are still running.

Seeds and Audiences are the `*.md` files directly in `$POLLOI_HOME/seeds/` and `$POLLOI_HOME/audiences/`. The CLI reads the same files by path, such as `--seed-file ~/.polloi/seeds/main-street.md`.

- `/seeds` and `/audiences` list the files, newest modified first. A Seed row shows its question, its stance question, which runs it can start, and its Event count. An Audience row shows its `name:`, `top:`, and attribute count, the Panels drawn from it, and, for a general-population Audience whose dataset is not cached, the `polloi data` command that caches it. A file that does not parse, or that the UI cannot read, shows why.
- The editor is one textarea over the whole file. Save always writes, then shows any parse error with its line. When the file changed on disk since you opened it, Save writes nothing, reloads the file, and keeps your text in a second box to copy from.
- **New** starts from a template, and **Duplicate** copies a file. A new name is a slug such as `main-street`, and a file that exists is never overwritten. The UI neither renames nor deletes files.
- The UI reads and saves files up to 64 KiB. It reads a file as the CLI does, so CRLF line endings parse, and Save writes `\n` endings. A save the folder or file refuses, such as a read-only one, writes nothing and keeps your text in the editor.
- A link in `seeds/` or `audiences/` to a file outside that folder lists with why, and the UI neither opens nor saves it. A folder that is itself a link, such as one into a repo, works as usual.

Guards that stop other web pages and other machines from using it:

- It listens on `127.0.0.1` only, and there is no flag to change that.
- Every request, static files included, must carry `Host: 127.0.0.1:PORT` or `localhost:PORT`, else it gets 403. This stops DNS rebinding.
- An action is a POST, and a POST passes only from the UI's own pages (`Sec-Fetch-Site: same-origin`, or, without that header, an `Origin` equal to the UI's own). This stops other sites and other `localhost` apps from starting runs.
- No response allows cross-origin reads, and every response forbids framing (`frame-ancestors 'none'`, `X-Frame-Options: DENY`).
- Model text is escaped, and the Content-Security-Policy allows only the UI's own scripts and styles, with no inline code.

The UI never makes a model call of its own. It may count a Claude Poll's prompt tokens for the Start panel, which is free and generates nothing.

CLI only. These commands stay in the terminal:

- `polloi data fetch` and `polloi data import` download or import a survey file once per dataset, which is slow file work with nothing to fill in.
- `polloi models check` makes paid calls, so it stays a deliberate command. Its check runs show in the run list.
- `polloi readout` prints lines that a Simulation's Report already carries under "How it moved".
- `polloi report RUN` for a run that owes no calls only rewrites the Report file from what the store already holds.
- `polloi audience draft -o FILE` with a file outside `$POLLOI_HOME/audiences/`, because the UI writes files only inside `$POLLOI_HOME`.
- `polloi scorecard` writes `scorecard.md`, and the UI only reads.

## Budget

Before each run, `polloi` prints the estimated cost per engine. A Simulation's estimate includes its Report-model call, priced at the full 15,000-token input cap, and the judge's call, and its `plan` lines list those two calls next to the Replicates, Controls, and Solos. It refuses the run with exit code 3 when this month's spend plus the estimate would pass the engine's allowance. Pass `--allow-over` to run anyway. A refused run is saved, and every command that says how to finish it, such as `polloi report` or `polloi resolve`, gives `polloi resume <run> --allow-over`. `polloi runs show` then marks the run as over its allowance. Months are UTC calendar months, summed from the stored cost of every call.

Each call is booked at its estimate before it is sent, and the booking changes to the cost the reply reports when it arrives. A call whose estimate would pass its allowance is not sent, and the run pauses with exit code 4. The check counts each call at its estimate, so when replies cost more than their estimates, spend can end past an allowance by the sum of those differences, which can be more than one call's cost when several calls run at once. A call cut off by Ctrl-C, a closed terminal, or `kill -9` keeps its estimate in the month's spend, since the engine may have charged it, and resuming the run does not change that. `polloi runs show` prints how much of a run's cost is pending from such interrupted calls, and each estimate line says how much of the month's spend is. A resumed run never pays again for a call whose answer is already stored. The estimate before a run prices each call's first attempt only. Retries after a reply that fails the schema check cost more, and each retry is booked and checked against its allowance like any other call.

A Poll's Claude line prices each call from Anthropic's free token counter. `polloi` asks it once per call, before the run's first estimate, and stores the counts, so such a Poll needs `ANTHROPIC_API_KEY` and the network to show its estimate. A Simulation prices its Claude calls by the character count below, as for Ollama, and `polloi models check` and `polloi audience draft` from fixed token counts, so they make no counter call. Any run that names a Claude model still stops before any call without `ANTHROPIC_API_KEY`. A cached lead of 512 tokens or more costs a cache write on the first live call that sends it and a cache read on the live calls after it, which `polloi` starts only once that first call ends. A batched call is charged the 1-hour cache write every time, because Anthropic serves cache hits inside a Batch on a best-effort basis only. Replies count as 300 tokens for an Estimate, 150 for a Voice, and 400 for an Expert, at or above the longest Claude Haiku 5.5 wrote in the live runs. Every other estimate counts 3.2 ASCII characters, or any one other letter, digit, or punctuation mark, as a token, and an emoji or other symbol as a token per UTF-8 byte, the most gpt-oss's tokenizer can spend on it. So Japanese, Chinese, and emoji text is not under-counted.

Claude spend books to the `cash` allowance until you set `claude_credit` under `[allowances]`, and to `claude_credit` from then on. Each call keeps the allowance it booked to, so spend from before you set the credit stays on `cash`. Calls stored by an `polloi` from before calls kept their allowance follow the old rule instead, and book to `claude_credit` whenever config sets it. The estimate line, and the `report` line a Simulation prints before its Report-model call, name the allowance a Claude line books to, and a refusal names both the engine and the allowance:

```text
refused: claude would pass the cash allowance of $0.0001 (use --allow-over)
```

## Configure

`polloi` keeps its data in `~/.polloi/`. Set `POLLOI_HOME` to use another folder. `$POLLOI_HOME/config.toml` overrides the built-in defaults. Every key is optional, and an unknown key, such as a misspelt engine or allowance name, is an error that lists the valid names:

```toml
[engines.ollama-cloud]
base_url = "http://localhost:11434/v1"  # the signed-in Ollama app; https://ollama.com/v1 when OLLAMA_API_KEY is set
limit = 3                               # calls at once, shared by the whole account

[engines.ollama-local]
base_url = "http://localhost:11434/v1"
limit = 2

[engines.claude]
enabled = false                         # true adds claude:haiku to the default Persona mix
limit = 8

[allowances]                            # dollars per month
ollama-cloud = 5
cash = 5
# claude_credit = 20                    # a monthly Claude credit, if you have one

[models]
persona = ["ollama-cloud:gemma4", "ollama-cloud:gpt-oss:20b", "ollama-cloud:deepseek-v4.1-flash"]
report = "ollama-cloud:deepseek-v4-pro"
```

An engine's `limit` counts the calls of every `polloi` process on the same `POLLOI_HOME`, so two runs at once share it and each waits its turn for a call slot. A process that ends, even by `kill -9`, frees its slots.

With `OLLAMA_API_KEY` exported, Ollama Cloud is called directly at `https://ollama.com/v1`; without it, through the local app. A `base_url` in the config wins either way. A run that calls `https://ollama.com/v1` without `OLLAMA_API_KEY` stops before any call, with a note that names the variable, and commands that call no model never need it. `polloi` refuses a config that would send the key over plain `http`.

The Claude engine reads `ANTHROPIC_API_KEY` from the environment. Without it, a run that names a Claude model stops before any call, with a note that names the variable. A run uses Claude only when you name a Claude model, or when `engines.claude.enabled = true` puts `claude:haiku` in the default mix.

## Engines

A model is written `engine:model`.

- `ollama-cloud` serves `gemma4`, `gpt-oss:20b`, `deepseek-v4.1-flash`, `mimo-v2.6-flash`, and `deepseek-v4-pro`, priced per million tokens. It books to the `ollama-cloud` allowance.
- `ollama-local` serves any model you have pulled with `ollama pull`. It is free and serves Polls and checks only.
- `claude` serves `haiku` (Claude Haiku 5.5, `claude-haiku-5-5`) and `sonnet` (Claude Sonnet 5.5, `claude-sonnet-5-5`) through the Anthropic SDK. Its version is the model ID and its creation date from the Models API. Calls turn thinking off (`disabled` on Haiku, `between_tools` on Sonnet, which refuses `disabled`), and `polloi` reads only the reply text. A prompt carries a cache marker at the end of the longest part that other calls repeat. For an Estimate that is the analyst line, the people (none for a yes/no Forecast), and the Seed, ahead of the shuffled question. For an Expert it is the Expert's docs. A Voice shares only its opening line with other Voices, so it carries none. Anthropic caches a marked part of 512 tokens or more, for 5 minutes on a live call and for an hour on a batched one, as its [batch docs](https://platform.claude.com/docs/en/build-with-claude/batch-processing) advise. The `calls` table stores cache reads and writes, and the Batch a call came from.

Claude prices, per million tokens, from [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing) on 2026-11-17:

| Model | Input | Output | Cache read | 5-minute cache write | 1-hour cache write |
|---|---|---|---|---|---|
| `claude:haiku`, prompts up to 100,000 tokens | $0.10 | $0.50 | $0.01 | $0.125 | $0.20 |
| `claude:haiku`, prompts over 100,000 tokens | $0.50 | $2.50 | $0.05 | $0.625 | $1 |
| `claude:sonnet` | $2 | $10 | $0.10 | $2.50 | $4 |

A batched call costs half of each price ([Batch processing](https://platform.claude.com/docs/en/about-claude/pricing#batch-processing)).

Every call goes through one path: JSON mode (Claude has none, so its prompt alone asks for JSON), code-fence stripping, a schema check, and up to 2 retries with backoff. Each attempt stores one row in the `calls` table with the engine, the exact model version, tokens, cost, timing, and status (`ok`, `invalid`, `error`, or `missing`).

- A call gets at most 3 schema checks in all. The count carries across a pause, so a resumed call only gets the checks it has left.
- A dropped connection, a server error, or a reply that is not a chat completion (such as a proxy's HTML page) is an `error` attempt. When a call's 3 attempts end with no answer and schema checks still left, the run pauses, and the pause note counts each kind of failure.
- When an engine reports no token counts, the row stores them as unknown (`NULL`), and the cost counts the prompt and reply as the estimates do, so the budget still charges the call. Token totals that include an unknown count end in `+?`.
