---
name: brazil-adults
top: lean
dataset: wvs7
country: BRA
filters:
  age: {min: 18}
---

Adults in Brazil, sampled as whole rows of the World Values Survey Wave 7 with its `W_WEIGHT`.
The survey starts at age 16, so the filter keeps adults. Download the CSV from
https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp after its short form, then run
`polloi data import wvs7 <file>`.
