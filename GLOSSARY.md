# polloi

The language polloi's code, docs and issues use for putting an idea or question to a simulated population of people and reading back how they respond. A term marked *Not built yet* names a planned part that no command has yet.

## Language

### Population

**Persona**:
One simulated individual with a defined profile (demographics, circumstances, Traits) who answers in that person's voice. The profile is attributes, never an LLM-written bio, invented or condensed from real records.
_Avoid_: agent, bot, respondent

**Trait**:
A psychological or financial-behaviour attribute in a Persona's profile, such as risk tolerance, loss aversion, time preference, financial literacy or a Big Five score, taken from real data and never written by a model. Measured per person by a named survey item, or imputed from a real joint distribution. A label dealt at random (such as temperament) or a circumstance (such as owning stocks) is not a Trait.
_Avoid_: personality, psych profile, bias

**Panel**:
The set of Personas a question is put to.
_Avoid_: swarm, society, crowd, population

**Audience**:
Who a Panel is meant to represent: the attributes that matter and how they are spread across the people.
_Avoid_: target group, demographic, segment

**Expert**:
A Persona built from a named public figure's public work rather than drawn from an Audience.
_Avoid_: twin, clone, celebrity

**Seed**:
The text material describing the situation or world a Panel reasons from.
_Avoid_: context, brief, prompt

### Runs

**Poll**:
A run that puts a question to a Panel as a whole through Estimates, optionally alongside Personas answering independently for their reasons and words. Persona answers are quoted, never counted.
_Avoid_: survey, vote

**Estimate**:
One direct answer from a model: how the Panel as a whole splits, how likely each outcome is, or which variant wins. A yes/no Forecast's Estimate reads no people, as whether it happens isn't about them, and argues both sides before its number.
_Avoid_: prediction, distribution call, single call

**Anchor**:
A real survey question, with the split its population actually gave, supplied to a Poll's split Estimates so they can calibrate on how the same people answered nearby questions.
_Avoid_: related item, few-shot example, reference, benchmark

**Voice**:
A Persona's own answer in a Poll, quoted in the Report for its reasons and words, never counted.
_Avoid_: respondent, vote, tally

**Estimate view**:
A reason or a minority's position that an Estimate gives in words beside its number. It is never counted.
_Avoid_: minority view, Panel's view, Estimate reasoning

**Simulation**:
A run where Personas interact over rounds, seeing and reacting to each other's posts.
_Avoid_: swarm run, sandbox, debate

**Event**:
A piece of Seed material scheduled to enter a Simulation at a given round.
_Avoid_: news, injection, shock

**Replicate**:
One of several runs of the same Simulation (same Panel, Seed, Events and settings) that differ only by chance.
_Avoid_: rerun, seed run, trial

**Control**:
A copy of a Replicate, forked at an Event's round and replayed without that Event.
_Avoid_: twin, baseline, counterfactual

**Solo**:
A copy of a Replicate in which Personas see no forum, only its Events, and give their Stance each round.
_Avoid_: no-feed arm, baseline, isolation, null

**Stance**:
A Persona's private 0–10 position on the Seed's question, given every round of a Simulation and never shown to other Personas.
_Avoid_: opinion score, rating, vote

**Shift**:
How far a Persona's Stance has moved from its own first-round Stance.
_Avoid_: swing, delta, opinion change

**Forum check**:
A count over a Simulation's posts or feed slots, never its Personas, shown in every Diffusion Report: the thread profile, Feed fallbacks, and exposure herding. A failed check raises a callout; none changes a verdict.
_Avoid_: validity check, audit, health metric

**Feed fallback**:
A feed slot whose rule found no post and showed a random post instead, stored under its own kind such as `fallback:newest`.
_Avoid_: random slot, empty slot, miss

**Report**:
The synthesized answer produced from a Poll or Simulation, or from an Experts Panel's Poll set beside an Audience Panel's Poll of the same Seed and options.
_Avoid_: summary, prediction

**Limits**:
*Not built yet.* The fixed statements every Report opens with about what it is and is not for, plus any measured warning that applies to its Panel.
_Avoid_: disclaimer, caveats, fine print

**Held-out set**:
*Not built yet.* A frozen, versioned set of real survey questions, each with the split its population gave, never shown to any Panel, against which polloi's current Estimates and Voices are scored to give the figure a Report cites as its validation.
_Avoid_: benchmark, test set, eval, validation set

**Report model**:
The model that writes a Report's prose from what a run gathered. It never sees Panel numbers.
_Avoid_: writer, summarizer, analyst

**Judge**:
The model that checks each sentence of the Report model's prose and flags any that claims more than the run can show. Flagged prose never reaches the Report.
_Avoid_: checker, critic, verifier

**Follow-up**:
A conversation in which the user questions one Persona after a run, starting from what that Persona said in that run. Never part of a Report.
_Avoid_: chat, interview, debrief

**Next step**:
What a run needs to go on, worked out in one place from its state, its kind, the process that holds it and its Stop cause: start it, resume it, write its Report, send a Follow-up message again, wait for the process that holds it, or nothing. The CLI and `polloi ui` only put it into words.
_Avoid_: action, status, resume command

**Stop cause**:
Why a run stopped, stored with the run as a value: an allowance, an engine down, an interruption, a process that ended without saving, a crash, or a Report that was refused, interrupted or could not be written. The note keeps the detail for the user.
_Avoid_: status

### Questions

**Reaction test**:
A question asking how a Panel receives an idea, product, or message, and why.
_Avoid_: focus group, prediction

**Forecast**:
A question asking what will happen, with an outcome that can later be checked.
_Avoid_: prediction

**Reference**:
An outside probability for each of a Forecast's outcomes, such as a market's price, recorded when the question is asked and never shown to the Panel.
_Avoid_: baseline, benchmark, market

**Panel's view**:
What a Forecast's Estimates combine to: for yes/no, the mean of each model family's median chance of yes; for multi-outcome and numeric, each option's pooled share. It is what the scorecard scores. A yes/no Forecast with a Reference leads its headline with the Reference and shows the Panel's view beside it, never pooled with it.
_Avoid_: consensus, pooled forecast, and "headline" for the figure the scorecard scores

**Resolution source**:
The market a Forecast is linked to when it is asked, whose outcome settles the Forecast and whose price at that moment is its Reference.
_Avoid_: oracle, feed, link

**Diffusion**:
A question asking how an opinion or message spreads and shifts through a Panel over time.
_Avoid_: virality, opinion dynamics
