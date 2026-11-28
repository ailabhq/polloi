# Numbers come from Estimates, never from Persona tallies

A Poll's numbers (how a Panel splits, how likely an outcome is, which variant wins) come only from Estimates: direct calls to each model family, 3 per family, combined by code. Persona answers are kept only for their reasons and words. They are quoted in the Report, never counted. On 14 post-cutoff items, the 100-Persona Poll was worse than a single call on every question type: survey splits TVD 0.19–0.28 vs 0.10, Forecast Brier 0.37–0.40 vs 0.22, A/B winners 1–2/4 vs 4/4. It also surfaced no objection the Estimate missed. The literature agrees: models describe a distribution better than they sample it, and demographic Personas don't improve Forecasts.

## Considered Options

- **Count Persona answers (the MiroFish / silicon-sampling approach)**: rejected. Spread collapses, Forecasts take on each Persona's politics, and on A/B tests Personas report their own preference, which differs from how real people behaved in the field.
- **Run both and show the gap between Persona tally and Estimate**: rejected. The tally is known to be worse, so the gap is mostly the tally's error. The Report shows the disagreement between model families instead.

## Consequences

- No free-text-to-scale mapping (SSR, embeddings) is needed, because Persona answers are never turned into numbers.
- Voice needs fewer Personas: Reaction tests default to 30. Forecasts have Persona voices off unless `--voices` is passed.
- Expert Panels get no Estimate: each Expert's answer is shown on its own, never as a percentage.
