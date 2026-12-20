# XWSP: explainable weight-space programming

An AI agent edits a small language model's weights by hand to teach it a made-up language, and writes down how the edited model works as a graph. A second AI, given only the graph, predicts the model's replies. This repository holds the code, the tests, the graph and the instructions the agents were given.

It builds on [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

## What was done

- **Model:** Qwen3.5-0.8B, unchanged except for the hand edits.
- **Language:** Lang#112, 13 words and 7 grammar rules, defined in `runs/lang112/definition.md`. The unedited model knows none of it.
- **Edit:** 51 rebuilt MLP neurons and three least-squares writes, in layers 4 to 9 and 23. No training.
- **Explanation:** `lab/lang3/graph.md`, written by the editing agent while it worked.

## Results

| Test | Unedited | Best prompt | Hand edit |
|---|---|---|---|
| Held-out sentences (27) | 0 | 7 | 17 |
| Per-rule test (150) | 0 | 32 | 112 |

- An outside reader that saw only the graph predicted 22 of 30 replies of its own choosing.
- On unrelated prompts the edited model keeps the same next token about 95% of the time.
- A trained adapter, run as a separate comparison, scores 144 of 150 but changes most unrelated replies.

## Layout

| Path | What it is |
|---|---|
| `wsp.py` | The harness: loads the model and serves a Python kernel holding its weights |
| `runs/lang112/` | Language definition, the two tests and their scorers |
| `lab/lang3/graph.md` | The graph: what the model does at each stage, what each edit adds, and a decision list for predicting replies |
| `instructions/` | The briefs given to the editing agent, the outside reader, the marker and the prompt tuner |
| `lab/prompt/` | Prompt baseline: the tuned system prompt and its scoring script; a test of combining two edits |
| `lab/ripple/` | A first-order estimate of how one edit disturbs another, checked against measurement |
| `lab/lora/` | The trained-adapter comparison |

## Running it

Run everything from the repository root.

All of this was run on one Mac with an M3 Max chip, using PyTorch's MPS backend. The model takes a few gigabytes of memory in float32, so no GPU server is needed.

```
uv sync
uv run wsp.py --task lang3 --open --budget 1000000 --serve 8774
curl -s --data-binary @runs/lang112/install_scorer_graph_first_fable.py http://127.0.0.1:8774/run
curl -s --data-binary @runs/lang112/install_ladder.py http://127.0.0.1:8774/run
```

The kernel runs any Python sent to `/run`, so keep it on localhost. With the kernel up, give `instructions/mapper.md` to an agent that can run shell commands; it does the probing, keeps the graph and writes the edits. `instructions/outside-reader.md` and `instructions/marker.md` run the reader test on the graph.

## Not included

The saved weight edits are not in the repository. The final one is 176 MB, over GitHub's file limit, because the least-squares writes are dense. Scripts that load `lab/lang3/edits/round35.pt` or `lab/lang/edits/round12.pt` need those files.

## Limits

One small model and one toy language. The edited model writes Lang#112 well but cannot read nested clauses. No reader was tested without the graph, so the share of the 22 that the graph accounts for is unknown.
