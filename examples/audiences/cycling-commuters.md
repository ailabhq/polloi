---
name: cycling-commuters
top: region
attributes:
  age:
    18-24: 12
    25-34: 30
    35-44: 26
    45-54: 18
    55-64: 10
    65+: 4
  gender:
    man: 62
    woman: 36
    non-binary: 2
  region:
    London: 34
    South East: 14
    South West: 12
    North of England: 14
    Midlands: 12
    Scotland: 8
    Wales: 6
  income:
    low: 22
    middle: 50
    high: 28
  education:
    ISCED 0-2: 8
    ISCED 3-4: 34
    ISCED 5+: 58
  lean:
    left: 42
    centre: 34
    right: 18
    no stated lean: 6
  occupation:
    office worker: 46
    trades: 12
    healthcare: 12
    teaching: 8
    student: 10
    retired: 4
    other: 8
  distance:
    under 3 km: 28
    3 to 8 km: 44
    8 to 15 km: 20
    over 15 km: 8
rules:
  - when: {occupation: student}
    then: {age: [18-24, 25-34]}
  - when: {occupation: retired}
    then: {age: [55-64, 65+]}
---

Adults in the UK who ride a bicycle to work or study on most working days. They skew young,
urban, and degree-educated, and a third of them live in London. The spreads are illustrative,
not survey figures. Edit them before you rely on a Panel drawn from this file.
