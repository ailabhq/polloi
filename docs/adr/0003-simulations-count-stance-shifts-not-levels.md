# Simulations count Stance Shifts, never levels

A Simulation's numbers come from counting Personas, which is the one exception to [ADR 0002](0002-numbers-from-estimates-not-persona-tallies.md). What gets counted is each Persona's Shift: how far its private Stance has moved from its own round-1 Stance. The raw Stance level is never counted. Diffusion asks how opinion moves through interaction, and an Estimate can't see that: an "Estimate of the forum" is just one more model reading posts. Counting Shifts instead of levels cancels each model family's built-in lean (gemma4 Personas sat about 3.5 points more against than deepseek ones) and avoids the spread collapse ADR 0002 rejects. LLM belief changes come out 5–7× human size or with the wrong sign, so every verdict is a direction only.

## Considered Options

- **An Estimate of the Panel's split each round, made from the forum state**: rejected. It costs extra calls every round, measures a model's reading of the posts rather than the Personas' own movement, and can't separate an Event from drift.
- **Stance tallies and Estimates side by side**: rejected for the same reason ADR 0002 rejected showing the gap: neither number is the opinion level, so the gap between them means nothing.
- **Average the raw Stances**: rejected. The level carries each family's lean and the collapsed spread.

## Consequences

- A Simulation makes no Estimates. To get the level of opinion, run a Poll.
- Four quantities are tracked each round, overall and per family: direction (mean Shift), churn (mean absolute Shift), spread ratio (Stance SD divided by the round-1 SD), and each Event's effect. Side-switching is not counted, because crossing the midpoint depends on the level.
- An Event's effect is measured against a Control: the Replicate is copied at the Event's round and replayed without the Event. This roughly doubles the cost of the rounds after each Event.
- The forum's own effect is measured against a Solo: a copy of the Replicate in which Personas see no forum, only its Events, and give their Stance each round. The forum effect is the Replicates' final direction minus the Solos'. When direction is clear and the forum effect is not, the Report says the change may come from asking again rather than from the forum. A Solo adds a Stance-only call per Persona per round.
- Reports give a code-chosen word for each verdict, which counts only when it lies outside the noise between Replicates. Magnitudes are labelled as simulated stance points. There is never a percentage of people and never an absolute Stance level.
