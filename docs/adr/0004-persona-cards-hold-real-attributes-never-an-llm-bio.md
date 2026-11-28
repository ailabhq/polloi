# Persona cards hold real attributes, never an LLM-written bio

A Persona is a card of attributes. No LLM writes a bio for it, invented or condensed from real records. A general-population Audience card carries the survey row's other real answers as `observed` attributes where the dataset asks them: party, race or ethnicity, religion, religious attendance, marital status, employment, household size, and citizenship. On 100 Twin-2K-500 people, those demographics gave about 60% of the accuracy gain that real answer histories gave Voices, and nearly all of the correlation gain. Invented bios skew Personas to the left. A condensed portrait did no better than a 6,000-character cut of the raw answers. The accuracy claim is only that Voices come closer to the real person; Simulations were not tested.

## Considered Options

- **Answer histories on Audience cards**: rejected. On top of the demographics they add +1.7 points of accuracy and no correlation, at about 3.5× the tokens per Voice, and every CES, GSS, ESS, and WVS column would need a codebook label. Records still carry whatever real columns and transcripts the user supplies.
- **An LLM portrait condensed from the full record**: rejected. It scored the same as raw answers (+0.2 points [−0.9, +1.2]). Its only gain is fewer tokens per Voice, after a one-off call per Persona whose text can drift from the record.
- **Interview-style card format**: rejected. No gain, and about 100 more tokens per Voice.
- **Invented bios**: rejected; later evidence reinforced it.

## Consequences

- An attribute the dataset does not ask, or the row refused, stays blank. Nothing fills it in.
- A cache imported before these attributes lacks their columns, so drawing asks for a fresh `polloi data fetch` or `polloi data import`.
- A Panel drawn before keeps its cards. The same Audience file and seed draw the same rows, since the new attributes use no randomness.
