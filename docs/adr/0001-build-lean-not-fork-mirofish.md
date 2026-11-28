# Build lean instead of forking MiroFish

polloi is not a fork of [MiroFish](https://github.com/666ghj/MiroFish). It is a small Python build that runs both Polls and Simulations with its own loop, and it borrows ideas from MiroFish and from [OASIS](https://github.com/camel-ai/oasis). MiroFish does not fit our goals: Zep is woven through 11 modules, the Panel size depends on which entities Zep extracts from the Seed, it runs two platforms side by side, it ships as a hosted web app, it never trims memory, and it has no way to run a Poll.

The choice was made on fit alone, before polloi went public, and going public did not reopen it. polloi copies no MiroFish code, so MiroFish's AGPL licence does not apply to it. polloi's own licence is Apache-2.0 ([ADR 0005](0005-apache-licence-with-free-culture-carve-outs.md)).

## Considered Options

- **Fork MiroFish and remove Zep**: rejected. Removing Zep changes how Personas are created, so the "fork" would turn into a rewrite that drags along a lot of dead code. A fork would also have bound polloi to the AGPL.
- **Lean build that uses OASIS as a dependency for Simulations**: rejected. OASIS brings in torch, sentence-transformers, neo4j and a pinned version of camel. camel's unbounded memory would also block the bounded per-Persona memory window we need. OASIS is Apache-2.0, so small pieces of it may be copied with attribution in `NOTICE`, but it is never a dependency. The forum's hot score is the one piece copied so far.

## Consequences

- No knowledge graph. The hand-written Seed goes into every Persona prompt as a prefix the provider can cache. Retrieval is added only if a Seed becomes too long to send whole.
- All runs are stored in one local SQLite file. Reports are written next to it as Markdown files.
