---
name: us-households
top: income
dataset: scf2025
country: US
filters:
  age: {min: 18}
---

Families in the United States, one Persona per family, sampled as whole rows of the 2025 Survey
of Consumer Finances with its weight `WGT`. Age, gender, education, race, marital status and
employment are the family's reference person's; income, net worth, holdings and the answer on
willingness to take financial risks are the whole family's. Download the full public data set
in Stata (`scf2025s.zip`) and the summary extract in CSV (`scfp2025excel.zip`) from
https://www.federalreserve.gov/econres/scfindex.htm, then run
`polloi data import scf2025 scf2025s.zip scfp2025excel.zip`.
