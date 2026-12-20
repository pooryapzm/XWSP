# Marker: scores the reader's predictions against the real replies

- Model: Claude Opus 5.5

The text below is the instruction as sent, with file paths made relative to this repository.

---

You are marking predictions against real model replies. Be strict and consistent.

Files, in lab/lang3/reader/:
- checkpoint3_cases.json: 30 cases, each with id, prompt, weights ("original" or "edited"), predicted_reply, properties (one or two checkable properties the prediction stands or falls on), nodes, confidence.
- checkpoint3_replies.json: the actual reply of the model for each id (actual_reply).
- checkpoint2_marks.json: an earlier marking; use it only as the format and strictness example.

For each case decide whether each stated property holds for the actual reply (true/false), then "hit": true only if all stated properties hold (an exact match of the predicted reply is of course a hit). Ignore trailing whitespace, a final full stop, and letter case. Do not give credit for a reply that is close in spirit but fails a stated property. Read nothing else; do not run anything.

Write lab/lang3/reader/checkpoint3_marks.json as a list of objects with keys id, weights, nodes, confidence, properties_hit (list of booleans), hit, reason (one short sentence).

Final message: total hits out of 30; hits for edited and for original separately; mean confidence on hits and on misses; and a short list of the misses with prompt, predicted reply, actual reply, and which part of the document the prediction came from.
