# TinyTroupe's two-call action sampling: what evidence, against what data

Read 2026-12-22. Sources: a shallow clone of <https://github.com/microsoft/TinyTroupe> at commit
`8449140d1fef6be67660baff49eb4f68dead0782` (committed 2026-12-12, "Updates default model to gpt-6-luna",
`pyproject.toml:11` says version 0.9.0), and arXiv 2507.09788 v3 (PDF, last revised 9 Jun 2026).
Paths below are relative to that repo at that commit unless they start with `docs/adr/` (polloi).
Notebook citations give the cell index of the saved notebook. Nothing from the repo was run.

## Short answer

- TinyTroupe publishes **no matched with/without-sampling measurement**. Its study says sampling "increased observed diversity in all four survey families relative to the retained unsampled Luna runs" but gives no numbers, and those runs are not in the repo (`studies/luna-migration.md:106-109`, `:323-326`).
- It was scored against real people on four small sets (50 simulated people each). Results are mixed: closer on a 1–5 purchase rating, further on a ranking's first choice, 34.5 points off on a yes/no coupon item, TVD 0.23 on cheese choice cards.
- On the one ordinal scale (bottled gazpacho, 1–5) the sampled run's SD is 0.98 against 1.36 for 50 real people. Older unsampled runs on other models gave 0.60–0.86. Spread is wider than before but still short of human, and no simulated person answered 5. Model, population and prompts changed too, so this is not a sampler effect.
- On the ranking set the sampled run is *more* spread than people on two of five options and less on three, and its first choices are still wrong. "More diverse" and "closer to people" came apart.
- The authors say so themselves: the mechanism is "not evidence that model-generated probabilities match human behavior" (`docs/guides/action-sampling.md:10-13`).
- Cost is two calls per turn instead of one. No token totals and no single-call latency baseline are reported.
- The arXiv paper does not cover action sampling at all.

## 1. Mechanism

**Flow.** `ActionGenerator.generate_next_action` calls `_prepare_selection` when sampling is on (`tinytroupe/agent/action_generator.py:215-216`). That makes the propose call, validates, draws once, and stores the chosen option. `_generate_tentative_action` then makes the realize call (`action_generator.py:543-651`). Sampling is on by default (`tinytroupe/config.ini`, `[ActionGenerator]`, `ENABLE_ACTION_SAMPLING=True`).

**Propose call.** The Persona's normal messages (system prompt, history, current stimulus) are sent again with one extra system message, the whole of `tinytroupe/agent/prompts/action_distribution.mustache`, and a structured-output schema `ActionDistribution` (`action_generator.py:448-453`). The schema is a list of options, each `id`, `probability`, `action_type`, `description` (`tinytroupe/agent/action_sampler.py:19-55`). Key prompt text (`action_distribution.mustache`, line numbers in brackets):

- [3-5] "This is a private, out-of-world choice stage for the supplied person and current situation. ... Do not speak or think as the person yet."
- [11-12] "`probability`: the probability that this person would choose this alternative now, not confidence that it is an objectively correct or ideal answer."
- [15-17] "`description`: a concise instruction describing the substantive choice to realize if selected. Do not supply the actual utterance, internal monologue, cognitive-state update, or serialized tool arguments."
- [23-24] "For a survey, describe the actual candidate judgment/rating/ranking, preserving the requested decision rather than substituting a stronger or weaker question."
- [52-59] "When relevant personal characteristics are unspecified, account for their variation in the population this person belongs to, conditional on the supplied individual facts and situation. Use relevant supplied population evidence when available; otherwise use your best population-informed estimate, not a measured frequency claim. Average over plausible missing characteristics rather than filling the gaps with one typical person, a demographic stereotype, or your own default preferences. Explicit individual preferences, constraints, and remembered choices take precedence over broad population tendencies."
- [69-73] "Probabilities must be finite, nonnegative JSON numbers and sum exactly to 1. Do not sample or select an option yourself. Use as many distinct plausible alternatives as the situation warrants; a single option with probability 1 is valid. Do not manufacture diversity, force extreme answers, prescribe aggregate frequencies, or spread mass uniformly merely to make the options different."
- [75-77] "Respect established preferences and remembered choices. Uncertainty does not permit ... reversal of an unchanged prior commitment."

So the spread comes from one instruction: put uncertainty about the Persona's *unspecified* traits into the probabilities. The number of options is free; a point mass is allowed.

**Validation.** Code rejects the distribution unless ids run 1..n, no `(action_type, description)` pair repeats, and probabilities sum to exactly 1 as decimal fractions. Nothing is normalized (`action_sampler.py:45-55`; guide `docs/guides/action-sampling.md:81-84`). An invalid distribution raises; it is not re-asked until it passes (`action_generator.py:454-460`; guide `:31-32`).

**Draw.** `ActionSampler.sample` draws `self._random.random()` from a Python `random.Random` owned by the sampler, then walks options in id order and picks the first whose cumulative probability exceeds the draw (inverse CDF) (`action_sampler.py:122-136`). The generator is seeded with `f"{seed}:{stream_id}"`, where `stream_id` is the agent's name; an empty seed uses system entropy (`action_sampler.py:111-120`; `tinytroupe/agent/tiny_person.py:297-298`; `tinytroupe/config.ini` `SAMPLING_SEED=`). The RNG position is serialized with the agent (`action_sampler.py:104-109`). One draw covers the whole turn and survives retries and repairs (`action_generator.py:445-447`, `:494-500`; guide `:179-187`).

**Temperature.** The sampler does not use model temperature. No temperature is set in the shipped configs (no `TEMPERATURE` key in `config.ini`, `tinytroupe/config.ini`, `examples/config.ini`). For the default model the client removes `temperature` and `top_p` from the request and sends `reasoning_effort` instead (`tinytroupe/clients/openai_client.py:466-475`, `:512-514`). The guide notes "fresh model inference is not deterministic", so a seed reproduces draws only for identical distributions (`docs/guides/action-sampling.md:243-246`).

**Realize call.** The same Persona messages are sent again with one extra system message: `action_realization.mustache` followed by `"\nSelected option:\n"` and the JSON of the chosen option with its probability removed (`action_generator.py:624-632`; `action_sampler.py:34-36`). The other options and all probabilities are not sent. Output uses the ordinary action schema. Key prompt text (`tinytroupe/agent/prompts/action_realization.mustache`):

- [3-5] "The program has already selected the technical option supplied below. Generate the ordinary actor response using the original action/cognitive-state schema, the person's own style, language, capabilities, and current situation."
- [7] "Commit to the substance of this option, not its literal wording."
- [31-33] "Never mention option numbers, probabilities, sampling, instructions, or the selection process in TALK, THINK, DONE, tool content, or cognitive state."

Code then checks only that the realized turn contains the sampled primary action type (`action_generator.py:502-518`). Whether the realized *answer* matches the sampled judgment is checked only by an optional extra model call, off by default (guide `:101-109`). The distribution and draw are "technical records", kept out of the agent's memory (guide `:48-49`).

## 2. Measured comparison with vs without sampling

**None is published as a matched comparison.** What exists:

- A prose claim with no figures: "External sampling increased observed diversity in all four survey families relative to the retained unsampled Luna runs" (`studies/luna-migration.md:106-107`). The runs are kept "locally rather than committed" (`:323-326`).
- The study's own scope note: references "use GPT-5 Mini, GPT-4.1 Mini or an unidentified model", "Populations, implementations, transport and denominators differ. These results support scoped conclusions, not causal estimates of a model or sampler effect" (`studies/luna-migration.md:85-88`).
- A qualitative travel result: sampled Luna gave Yes rates of 16% singles, 2% families, 26% couples; "The earlier all-No collapse improved" (`studies/luna-migration.md:103`). No human figure is set beside it there.

Saved notebooks let one line up runs on the same human data. These differ in model, population generation and prompts as well as sampling, so they show a trend, not a sampler effect. Gazpacho, 1–5 purchase rating, 50 real respondents (mean 2.86, SD 1.355):

| Saved run | Model | Sampling | n | Mean | SD | KS vs people |
|---|---|---|---|---|---|---|
| `examples/archive/Bottled Gazpacho Market Research 4.archival.ipynb` | gpt-4.1-mini | no sampling key in printed config | 50 | 2.22 | 0.864 | 0.30 (p 0.022) |
| `examples/archive/Bottled Gazpacho Market Research 4b.archival.ipynb` | gpt-4.1-mini | same | 46 | 2.28 | 0.720 | 0.318 (p 0.011) |
| `examples/archive/Bottled Gazpacho Market Research 5.ipynb` | gpt-5-mini | same | 50 | 2.82 | 0.596 | 0.24 (p 0.112) |
| `examples/Bottled Gazpacho Market Research 5 (with behavior correction).ipynb`, cells 53, 57 | gpt-6-luna, medium | on, with semantic checks on (cell 17) | 50 | 2.64 | 0.985 | 0.14 (p 0.717) |

(Figures are the `statistical_results` outputs of each notebook's t-test and KS cells.) Caveat: the current notebook's header says "This notebook has not been rerun for this settings update; saved outputs may reflect earlier settings" (cell 0), and the study reports a different run of the same example (48/50 responses, `studies/luna-migration.md:97`).

Ranking example, per-option rank SD (5 options, 50 real respondents):

| Option | People SD | gpt-5-mini, unsampled (`examples/archive/AI-enabled Children Story Telling Market Research.ipynb`, cell 50) | Luna, sampled (`examples/AI-enabled Children Story Telling Market Research 2.ipynb`, cells 48, 52) |
|---|---|---|---|
| A | 1.396 | 0.240 | 1.243 |
| B | 1.498 | 0.807 | 1.804 |
| C | 1.265 | 0.878 | 1.523 |
| D | 1.229 | 0.931 | 1.062 |
| E | 1.262 | 0.571 | 1.031 |

The two notebooks are different versions of the example, so prompts and populations differ.

## 3. Scored against real people

Four sets, each one run of about 50 simulated people. All Luna runs below had sampling on.

**Bottled gazpacho (1–5 rating).** Data: `data/empirical/07.19.2025 - Market Research - Bottled Gazpacho - Raw Data.csv`, 50 respondents. The paper says the empirical data "was collected via www.pickfu.com", 50 per audience, "random US nationals" (arXiv 2507.09788 v3, footnote 6). Saved sampled run: mean 2.64 vs 2.86, SD 0.985 vs 1.355, KS 0.14, p 0.72 (notebook cells 53, 57). Counts for ratings 1..5: simulated 6/18/14/12/0 (cell 59), people 11/9/13/10/7 (counted from the votes printed in cell 47). Total variation distance 0.24 (my arithmetic from those counts, not a repo figure). The study's own figures for a different run: "48/50 responses. Human-distribution error 0.298 versus GPT-5 Mini's 0.440; mean-rating error 0.098 versus 0.240", called the "Strongest empirical improvement" (`studies/luna-migration.md:97`). The error metric is not defined in the study. Closer to people, and wider than before, but still narrower than people and with an empty top category.

**AI story-telling device (rank 5 options).** Data: `data/empirical/07.17.2025 - Market Research - AI-enabled story telling device or app - Raw Data.csv`, 50 respondents. Saved sampled run, 48 valid: first-choice shares A/B/C/D/E simulated 0.10/0.38/0.38/0.00/0.10 vs people 0.32/0.14/0.24/0.18/0.12 (notebook cell 54). TVD on first choice 0.40 (my arithmetic). Option B's rank differs significantly (mean 2.98 vs 3.96, p 0.004; KS 0.30, p 0.016), and so does D's (mean 3.65 vs 2.86, p 0.001) (cells 48, 52). Study, different run: "47/50 responses. First-choice error 0.471 versus GPT-5 Mini's 0.420; ranking error 0.188 versus 0.220. Mixed accuracy despite greater diversity" (`studies/luna-migration.md:98`). And: "Children assigned only 10.6% expected probability to dedicated-device-first choices, compared with 50% in the human survey" (`:108-109`). That last figure is about the proposed probabilities themselves, before any draw: the propose step was off by a factor of about five in aggregate. More diverse, not closer.

**In-vehicle coupon (accept yes/no).** Data: UCI In-Vehicle Coupon Recommendation, one scenario, 174 complete human responses. Simulated 27/50 accepted (54%) vs 154/174 (88.5%); the 50 people whose profiles seeded the Personas accepted 44/50 (88%). "Synthetic minus human cohort acceptance: -34.5 percentage points" (`examples/In-Vehicle Coupon Market Research.ipynb`, cells 0, 12-13). Here sampling spreads answers on an item where people nearly agree.

**Parmigiano Reggiano (choose 1 of 3, six cards each).** Data: RADIANT dataset `COITPR.xlsx`, Italian control group. 50 Personas, 300 decisions. Pooled shares simulated 0.52/0.437/0.043 vs the same 50 people 0.45/0.46/0.09. "Weighted per-card total variation: {'tv_sampled': 0.233, 'tv_full_control': 0.238}" (`examples/Parmigiano Reggiano Market Research.ipynb`, cells 0, 13-15). No unsampled or older-model run to compare with.

**Not scored against people in the saved notebooks:** Colombia shopping ("No human reference establishes which proportions are better", `studies/luna-migration.md:99`) and the current travel notebook ("not an empirically validated demand estimate", `examples/Travel Product Market Research.ipynb`, cell 0).

**The validator.** `SimulationExperimentEmpiricalValidator` runs a Welch t-test or a KS test per metric and reports means, SDs and effect size; its `overall_score` is the mean of `1/(1+|effect size|)` (`tinytroupe/validation/simulation_validator.py:915-944`). A t-test compares means only, so it does not detect spread collapse. The KS output does carry both SDs. With n = 50 a non-significant p is weak evidence of a match; the coupon notebook says the same ("do not interpret overlapping intervals or a nonsignificant test as proof of equivalence", cell 14).

**The paper** (arXiv 2507.09788 v3) predates sampling and used GPT-5-mini. It reports the spread problem sampling was later aimed at: gazpacho mean "2.62 vs. 2.86", but "the simulation has a bias against giving extreme ratings (1 and 5) – real humans are more likely to be emphatic about their preferences" (Section 4). It contains no propose-then-sample mechanism. The `publications/` folder holds notebooks for the paper's June 2025, October 2025 and April 2026 versions; I did not open them, as all predate 0.9.0.

## 4. Cost per turn

- Calls: "a normal complete sampled turn uses two model calls: proposal and realization, instead of one for unsampled generation." With all verification on, four calls plus scoring; each repair adds more (`docs/guides/action-sampling.md:250-262`). The empirical notebooks above all turn verification on.
- Both calls resend the Persona's full context (`action_generator.py:451-453`, `:631-632`). So input tokens roughly double. That is my reading of the code; the repo reports no token totals.
- Latency, two-call path, GPT-6 Luna, 12 turns: mean 10.9 s (`low`), 15.7 s (`medium`), 21.1 s (`high`) per turn; internal reasoning averaged 142, 661 and 1,071 tokens per turn (`studies/luna-migration.md:257-282`). No single-call baseline was timed. An earlier three-call profile averaged 26.9 s at `high` (`:206-213`). The study says a two-call profile "was not measured live in this pilot" at that point (`:225-227`) and lists "Measure latency and cost by pipeline stage" as future work (`:319`).
- A full brainstorming run made 102 model calls for seven world steps at `xhigh`, about 82% of completion tokens being reasoning (`:194-198`).

## Stated limitations and negative results

- "Population-informed uncertainty remains an instruction to the model, not an estimated joint distribution. Diversity, plausibility and resemblance to Mini are insufficient substitutes for human reference data" (`studies/luna-migration.md:159-162`).
- "Generated alternatives can still omit independent prerequisites or contain unsupported premises, even when the ultimately sampled realization is sound" (`:163-165`). In the travel review, of 150 distributions 103 were judged acceptable, 21 minor, 4 material, 22 uncertain (`:111-117`).
- Sampled turns can fail: brainstorming committed 18/22 proposed turns, investment 27/34 (`:100-101`); the coupon and cheese runs each needed one technical recovery (coupon cell 0, cheese cell 15).
- "More varied answers do not establish greater accuracy" (`docs/guides/action-sampling.md:265-266`).
- Semantically equivalent options are not detected, so probability mass can be split across near-duplicates (`docs/guides/action-sampling.md:83-84`).

## What this means for the polloi prototype (my inference, not TinyTroupe's claims)

1. **The evidence does not show the sampler works; it shows it is worth a cheap test.** The only clean fact is directional: with sampling in the pipeline, the gazpacho SD went from 0.60–0.86 to 0.98 against a human 1.36, across runs that differ in other ways. The ranking and coupon results show the opposite risk: spread in the wrong place.
2. **The propose step is the part to test, and it matches ADR 0002.** ADR 0002 records that "models describe a distribution better than they sample it" (`docs/adr/0002-numbers-from-estimates-not-persona-tallies.md`). Propose-then-sample moves the sampling out of the model. But the 10.6%-vs-50% result says the described distributions can themselves be badly off, so the prototype must score the proposed probabilities, not only the drawn Stances.
3. **A Stance needs a narrower contract than TinyTroupe's.** TinyTroupe's options are free-text behaviours of any number. For a 0–10 Stance the propose call can return 11 probabilities over fixed values. That removes the duplicate-option problem and the need to check the realized answer against the draw.
4. **The second call may not be needed for the Stance itself.** The Stance is private and numeric, so code can record the drawn value directly. A realize call is needed only if the Persona's post in that round must agree with the drawn Stance. Then cost is one extra call per Persona per round only where a post is written. TinyTroupe gives no evidence either way.
5. **Repeated rounds are untested there and are the main risk for Shifts.** TinyTroupe draws afresh every turn and keeps the distribution out of memory; persistence rests on the prompt line about "remembered choices". It has no repeated-measure evaluation. In polloi a fresh draw each round adds noise to every Shift. That would raise churn (mean absolute Shift) and the spread ratio in Solo runs with no forum and no Event (`docs/adr/0003-simulations-count-stance-shifts-not-levels.md`), and LLM belief changes are already 5–7× human size. Two things to try: reuse one uniform draw per Persona across rounds, so the Stance moves only when the proposed distribution moves; and give a Replicate and its Control the same draws, which inverse-CDF sampling over an ordered scale makes straightforward.
6. **With real-attribute cards the spread comes from the model's prior over missing traits.** The instruction is to "average over plausible missing characteristics". polloi cards hold only real attributes and leave the rest blank (`docs/adr/0004-persona-cards-hold-real-attributes-never-an-llm-bio.md`), so much is missing and the model's population prior does most of the work. That prior is what failed on the ranking and coupon sets.
7. **Which measured set.** TinyTroupe's sets are 50 people, one question each, one run each. That is too small to separate arms. The closest of its sets to a Stance is gazpacho (ordinal, real distribution, raw file in the repo; I did not check the data's licence). A fair first test is one-shot, outside a Simulation: an ordinal item with a known real distribution and per-person answers, same Personas and model, three arms (direct Stance; proposed distribution, expected shares; proposed distribution, one draw), several repeats. Score SD ratio to people, a distribution distance, and per-person error. Twin-2K-500, already used for ADR 0004, has per-person answers and would let the propose step be scored against the same real person; whether it has a suitable 0–10 or mappable ordinal item I have not checked. A second step, only if the first passes, is a Solo run of 10 rounds to measure how much churn the draw adds.
8. **Budget.** For 20–50 Personas over 10 rounds, two-call sampling adds 200–500 calls per Replicate, before Controls and Solos double the later rounds. Item 4 would cut that.

## Not found / could not read

- **Unsampled Luna runs** behind the "increased observed diversity" claim: not in the repo; stated to be in a local archive (`studies/README.md`). No numbers for that claim anywhere I read.
- **Definition of the study's error metrics** ("human-distribution error", "first-choice error", "ranking error"): not given in `studies/luna-migration.md`. I did not find the code that produced them.
- **The exact runs the study table cites** (gazpacho 48/50, children 47/50): the saved notebooks hold different runs (50/50 and 48/50). The study's GPT-5 Mini reference figures also do not match the archived GPT-5 Mini children's notebook (first choice 0.94 on option A there), so the reference run is unidentified.
- **Token counts per call or per turn**, and any single-call latency baseline: not reported.
- **Any test on repeated answers by the same simulated person over rounds**, or on a 0–10 scale: none found.
- **Git history**: the clone was depth 1, so I could not date the 0.9.0 release or see removed files. `studies/luna-migration.md:3` dates the adoption to 18 Nov 2026.
- **`publications/` notebooks** and the paper's travel human data: not opened; they predate sampling. The paper's HTML version was downloaded but I read the PDF text only.
- **Archived gazpacho notebooks 5b/5c** (`examples/archive/` and `examples/archive/2026-11-18/`): they have no saved outputs.
- **`tinytroupe/agent/distribution_grounding.py`, `turn_grounding.py` and their prompts** (the optional checks): only the guide's description was read, not the code.
- **Licence of the two `data/empirical` CSV files**: not checked.
- Whether the archived notebooks truly ran without sampling is inferred from their printed config lacking the key and from their models predating 0.9.0; not verified against history.
