---
name: germany-adults
top: lean
dataset: ess11
country: DE
filters:
  age: {min: 18}
---

Adults in Germany, sampled as whole rows of the European Social Survey Round 11 with its design
weight `dweight`, because its `pspwght` misplaces Germany's regions. The survey starts at age 15, so the filter keeps
adults. Download the integrated file
from https://doi.org/10.21338/ess11e04_2 with a free login, then run
`polloi data import ess11 <file>`.
