# Apache-2.0 for polloi's own files, free-culture carve-outs for third-party labels

polloi's own files (code, docs, ADRs, examples, and prompts) are licensed Apache-2.0, `Copyright 2026 AILAB`. Git holds third-party content only under a free-culture licence (CC BY-SA, CC0, or public domain), each piece in its own labelled file, and never content under non-commercial or contract terms. The ESS11 codebook labels are a carve-out under CC BY-SA 4.0, the licence of the ESS documentation they come from. The CES 2024 labels and the Census state names are CC0 1.0. The WVS7 labels and the GSS 2024 raw labels are derived at `polloi data import` from the user's own Stata file into `$POLLOI_HOME`, so git holds none of them; polloi's own value wording for GSS stays in code. The Manifold test fixtures are scrubbed: invented creators, questions, and answers, with the same structure. The public repo starts from a clean snapshot of `main` that holds all of this, not from this repo's history.

The layout follows REUSE: a root `LICENSE` with the Apache-2.0 text, `LICENSES/` with the full text of every licence that applies, and one root `REUSE.toml` whose default `**` is Apache-2.0 / AILAB, with overrides for the vendored UI scripts and the label files. No source file carries an SPDX header. `NOTICE` stays the human-readable list of attributions and citations. `pyproject.toml` declares the whole SPDX expression and ships `LICENSE`, `NOTICE`, and `LICENSES/*.txt` in the wheel's `.dist-info/licenses/`. CI runs `reuse lint`.

## Considered Options

- **MIT**: rejected. It has no patent grant, and polloi already holds an Apache-2.0 piece (`hot_score()`, adapted from OASIS) and a `NOTICE` file.
- **AGPL-3.0**: rejected. Of the candidates it sits worst beside separately licensed carve-outs.
- **Carve-outs under non-commercial licences** (such as ESS's CC BY-NC-SA for its data files): rejected. If the code needs NC-only files to run, commercial users get a hollow licence grant.
- **Asking the WVSA for consent to ship the WVS labels**: rejected as slow and uncertain. Its download conditions are a contract for non-profit use.
- **Rewriting the WVS labels in polloi's own words**: rejected. The region codes do not map to ISO 3166-2 mechanically, and a rewrite loses the raw wording ADR 0004's cards keep.
- **Publishing this repo, or rewriting its history**: rejected. Every branch would need an audit, and rewritten history breaks the commit hashes that docs and issues cite.
- **SPDX headers in each file**: rejected. One `REUSE.toml` says the same in one place.
- **Declaring only `license = "Apache-2.0"`**: rejected. The wheel also ships BSD, ISC, MIT, Unlicense, 0BSD, CC BY-SA, and CC0 files, so it would be inaccurate.

## Consequences

- The repo is not purely Apache-2.0: the ESS label files are CC BY-SA 4.0, and anyone who changes them shares the changes under that licence.
- A third-party file enters git only with a `REUSE.toml` entry, its licence text in `LICENSES/`, and a `NOTICE` line; `reuse lint` in CI fails otherwise.
- WVS7 and GSS import from the Stata files their publishers ship, because those carry the value labels; a cache imported before holds no labels and asks for a fresh `polloi data import`.
- This is not legal advice.
