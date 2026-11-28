---
name: us-retail-investors
top: risk_tolerance
dataset: scf2025
country: US
filters:
  age: {min: 18}
  stocks: yes
---

Retail investors in the United States: families that hold stocks, or stock or mixed mutual
funds, outside retirement accounts, one Persona per family, sampled as whole rows of the 2025
Survey of Consumer Finances with its weight `WGT`. Age, gender, education, race, marital status
and employment are the family's reference person's; income, net worth, holdings and the answer
on willingness to take financial risks are the whole family's. Import the data as for
`us-households`.
