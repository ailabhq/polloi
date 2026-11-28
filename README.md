# polloi

*polloi*, from *hoi polloi*, "the many": a simulated public you can poll.

`polloi` is a command-line tool that puts an idea or a question to a simulated Panel of Personas, through Polls and Simulations, and writes a Report on how they answered. Every answer comes from language models. You run it with your own model accounts and pay for the calls it makes. It is offered as is, with no promise of support.

[`GLOSSARY.md`](GLOSSARY.md) defines the capitalised terms. [`docs/reference.md`](docs/reference.md) covers every command, file format and exit code, and [`docs/adr/`](docs/adr/) records the design decisions.

## What it does

- **Panels.** Draw a Panel of up to 2,000 Personas from an Audience file you write, from public survey microdata (CES, ESS, WVS, GSS, SCF), from your own Records (a CSV or interview transcripts), or from Experts. A Persona is a card of attributes. No model writes a bio for it.
- **Polls.** Put one question to a Panel: a Reaction test (how does this land?), an A/B test, or a Forecast (what will happen?). The numbers come from Estimates, direct calls that ask several model families how the Panel as a whole answers. Personas also answer one by one as Voices, which the Report quotes and never counts.
- **Simulations.** Put 20 to 50 Personas on one threaded forum for up to 10 rounds, with Events you schedule. Read how their private Stances shift, against Controls without each Event and Solos without the forum.
- **Forecasts.** Record outcomes, link a Manifold market, and keep a scorecard.
- **Reports.** Code writes every number. A Report model writes the prose, and a Judge from another model family strikes any sentence that claims more than the run can show.
- **A local web UI** (`polloi ui`) for runs, Reports, Panels, Seeds, Audiences, Forecasts and Follow-ups.

## How far to trust it

polloi has no evidence yet that its numbers match real people. This is what has been measured:

- **Reaction-test splits.** On 57 Pew and Ipsos questions fielded after the models' training, the Estimates' split was off from the real one by a mean TVD of 0.134. That is about 13 points of the answers in the wrong options. Anchors from the same survey release brought it to 0.118, and only when they shared the question's topic.
- **Forecasts.** On 214 yes/no questions asked from 2026-10-17 and since resolved, the Panel's view scored a Brier of 0.290. Answering 50% every time scores 0.25, so the Panel did worse. The market's own price scored 0.179. So when a Forecast has a Reference, such as a market price, the Reference leads the headline and the Panel's view sits beside it.
- **Simulations.** Nothing yet shows that a Shift tracks how real opinion moves. Readouts are in simulated stance points, not human-sized.

Use it to find reasons and wording to test with real people, not to stand in for them.

## Simulated people

- Every answer comes from a language model. Personas are not real people, and a Panel's split is not a poll result. Don't publish it as one.
- An Expert is a model writing from a public figure's public work. Its answers are not that person's views. Don't quote them or present them as theirs. Expert sections in a Report are headed "(simulated)".
- Build Experts only from public figures' public work, never from private people.
- Don't use polloi to make material meant to mislead voters or to impersonate anyone.

## Install

You need [uv](https://docs.astral.sh/uv/) and an [Ollama](https://ollama.com/signup) account. The default models run on Ollama Cloud, which bills per token ("Pay as you go", or the credits a paid plan includes).

```sh
uv tool install git+https://github.com/ailabhq/polloi
```

Connect to Ollama Cloud in one of two ways:

- With an API key: make one at https://ollama.com/settings/keys, then `export OLLAMA_API_KEY=…`.
- With the Ollama app: install it and run `ollama signin`.

Claude is optional. Export `ANTHROPIC_API_KEY` and name a Claude model, as in `--models claude:haiku`. The Judge that checks every Report stays on Ollama Cloud, so you need an Ollama account either way.

## Quick start

```sh
polloi models check     # one small call per default model, about $0.0001
```

Write an Audience and a Seed:

```sh
cat > commuters.md <<'EOF'
---
name: commuters
attributes:
  age: {18-34: 40, 35-54: 44, 55+: 16}
  region: {city: 60, town: 30, rural: 10}
  lean: {left: 42, centre: 34, right: 18, no stated lean: 6}
---

Adults who cycle to work on most working days. The shares are made up for this example.
EOF

cat > main-street.md <<'EOF'
---
question: Is the council moving on the Main Street plan too fast, about right, or not fast enough?
---

A market town of 60,000 people will close its Main Street to through traffic and build a
protected cycle lane, with work starting in January and done in six months. Shops were told
two weeks before the vote. Buses, taxis and early deliveries keep access.
EOF
```

Draw a Panel and Poll it. The Poll costs about 2 cents:

```sh
polloi panel draw commuters --audience commuters.md --size 50 --seed 7
polloi poll --panel commuters --seed-file main-street.md --options "Too fast|About right|Not fast enough"
```

The Report is written to `~/.polloi/reports/<run>.md`. More Audiences, Seeds and Anchors are in [`examples/`](examples/).

If a first call fails, polloi pauses the run and says how to fix it: start the Ollama app or run `ollama signin`, or export `OLLAMA_API_KEY`. Then `polloi resume RUN` carries on.

## Spending limits

Before each run, polloi prints its estimated cost. It refuses a run that would take this month's spend past an allowance: $5 for Ollama Cloud and $5 for Claude, unless you set them. On a paid Ollama plan, raise the Ollama Cloud allowance to your plan's credits:

```toml
# ~/.polloi/config.toml
[allowances]
ollama-cloud = 60
```

The allowance counts what polloi itself has spent this month. It cannot see your Ollama or Anthropic balance. `POLLOI_HOME` moves `~/.polloi` elsewhere.

## Develop

```sh
git clone https://github.com/ailabhq/polloi && cd polloi
uv sync --locked
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q
bash scripts/check-no-secrets.sh
```

Database migrations live in `src/polloi/migrations/` as numbered `.sql` files. `polloi` applies, in number order, each file that the `migrations` table does not list yet. A file from a sibling branch can arrive after higher numbers have run, so a test applies each shipped migration last and checks that the home ends with a fresh home's schema.

## Licence

polloi is licensed under Apache-2.0, `Copyright 2026 AILAB` ([`LICENSE`](LICENSE)). Survey codebook labels and vendored code keep their own licences. Their texts are in [`LICENSES/`](LICENSES/), [`REUSE.toml`](REUSE.toml) says which file carries which, and [`NOTICE`](NOTICE) gives the attributions. Survey microdata never ships: `polloi data` fetches or imports it into your own `~/.polloi/cache/`.

polloi borrows ideas from [MiroFish](https://github.com/666ghj/MiroFish) and the forum's hot score from [OASIS](https://github.com/camel-ai/oasis) ([ADR 0001](docs/adr/0001-build-lean-not-fork-mirofish.md)). It was developed privately from 2026-11-17. Earlier history isn't public.
