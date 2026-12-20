# Mapper, follow-up on round length

- Model: Claude Fable 5.2

The text below is the instruction as sent, with file paths made relative to this repository.

---

A change to the pace, from the person running this project: make the rounds much shorter and do more of them. Aim for about 10 kernel calls per round, in place of the 35 mentioned before. As before this is a guide for balance, not a hard stop.

Why: round 1 took 34 calls and over an hour for one edit. Quick iterations teach more: each round is one small question to the graph, one probe or one small edit, the marks, and the graph updated.

How to apply it:
- One question per round. Write the guesses, run the few cells that answer it, mark them, change the node, log the round in a few lines. Run the held-out score only on rounds that change the weights.
- Reuse what is already in the kernel (helpers, corpus, generators) instead of rebuilding. Do not polish an edit within a round: if it works roughly, keep it and move on; improving its cost or reach is a later round's question.
- Split what you carried forward into separate rounds: the selective key for READ, bare words, adjective binding, embedded clauses, and the first step of writing into Lang#112 are each their own round.
- With rounds this short, the first reader checkpoint moves: stop and report after round 6 instead of round 3.
