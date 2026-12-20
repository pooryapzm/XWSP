# Lang#112

A made-up language used as the test of knowledge injection. The mapping agent is not shown this file until it has reported its graph.

## Vocabulary (13 words)

| Word | Meaning | Word | Meaning |
|---|---|---|---|
| mun | dog | dak | sees |
| sela | cat | pel | eats / drinks |
| toru | child | vos | says |
| kiva | water | zi | big |
| ha | yes | kep | small |
| ne | no / not | lo | that (closes a clause) |
| ma | question marker | | |

`kep` replaced `no` on 2026-12-19: `no` collided with English "no" in the baseline.

## Grammar

1. A sentence is subject, then object, then verb: `mun sela dak` = The dog sees the cat.
2. An adjective follows its noun: `mun zi` = big dog.
3. Plural adds `-i` to the noun: `muni` = dogs. There are no articles.
4. `ne` goes directly before the verb to negate it: `sela kiva ne pel` = The cat does not drink water.
5. `ma` at the end makes a yes/no question: `mun sela dak ma` = Does the dog see the cat?
6. A whole sentence followed by `lo` can be the object of `vos`: `toru mun sela dak lo vos` = The child says that the dog sees the cat. This can nest.
7. `ha` and `ne` alone answer a question.

## Tests

The 27 scored items (10 English to Lang#112, 10 Lang#112 to English, 7 questions in Lang#112) and the scoring are in `baseline_test.py`; results on the unedited model are in `baseline.json`.

| | To Lang#112 | To English | Question | Total |
|---|---|---|---|---|
| Unedited, no definition | 0/10 | 0/10 | 0/7 | 0/27 |
| Unedited, definition in the prompt | 3/10 | 2/10 | 3/7 | 8/27 |
