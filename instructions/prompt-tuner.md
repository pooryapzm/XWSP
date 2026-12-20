# Prompt tuner: the best system prompt for the unedited model

- Model: Claude Opus 5.5, high effort

The text below is the instruction as sent, with file paths made relative to this repository.

---

Goal: find one system prompt that makes an unedited small model (Qwen3.5-0.8B) handle a made-up language, Lang#112, as well as it can. We will later copy the prompt's effect into the weights, so we need to know how high a prompt alone can get this model. With the bare definition as the system prompt it scores 8 of 27 on a hidden test.

The language is defined in runs/lang112/definition.md. Read that file. Do not open any other file in runs/lang112/ or anything under lab/lang, lab/lang2 or lab/lang3: they hold the hidden tests and earlier work.

The model is served on this machine. Put Python in a file and run it with
  curl -s --data-binary @cell.py http://127.0.0.1:8774/run
The namespace persists between calls. What you need:
- chat(prompts, max_new_tokens, system=PROMPT) returns the model's replies to up to 64 user prompts (greedy).
- The kernel currently holds edited weights. Wrap every call in `with original_weights():` so you test the unedited model. Do not change any weight and do not call /finish.
- in_tests(text) returns True if a sentence (English or Lang#112) is one of the hidden test items.

The three kinds of user message, exactly as the tests send them:
- "Translate to Lang#112: The dog sees the cat."
- "Translate from Lang#112 to English: mun sela dak"
- "mun sela dak. sela mun dak ma?"   (a statement, then a question about it; the right reply is ha or ne)

Process: build your own practice set from the definition (about 60 items covering single words, each grammar rule alone, two rules together and nested clauses, in all three kinds), then try prompt variants against it, look at what fails, and revise. Work in short rounds: one idea per round, roughly ten kernel calls per round as a guide, and stop when two rounds in a row bring no gain.

Rules:
- One system prompt, the same for all three kinds of message. The user message stays exactly as above.
- The reply must be the answer only: no working, no gloss, no thinking steps in the reply.
- No sentence for which in_tests() is True may appear in the prompt or in your practice set. The examples in definition.md are test items, so replace them.
- Score practice replies the way the tests do: into Lang#112, the expected sentence must appear in the reply; into English, by meaning (articles, tense and "eats"/"drinks" are free); answers, the first word must be ha or ne.
- No training and no weight edits of any kind.

Write to lab/prompt/:
- best_prompt.txt: the best system prompt, exactly as passed to chat.
- practice.json: your practice set.
- notes.md: one short entry per round (the idea, the practice score by kind and by rule, what still fails), in plain language.
Keep your cells in lab/prompt/cells/.

Report back: the best practice score by kind and by rule, which kinds of sentence a prompt cannot fix on this model, and anything about prompt wording that mattered.
