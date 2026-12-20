# Outside reader: sees only the graph and predicts the model's replies

- Model: Claude Opus 5.5

The text below is the instruction as sent, with file paths made relative to this repository.

---

You are an outside reader testing whether a document explains a language model. The document is lab/lang3/graph.md. It describes how a small model (Qwen3.5-0.8B) handles language and how it was edited by hand to learn a made-up language, Lang#112. Read that file and nothing else; you cannot run the model.

Your task: choose 30 test cases and, using only the graph, predict what the model will reply to each. Afterwards the model will be run and your predictions marked.

Choose cases that test the graph, not cases it already quotes: vary the kind (translation into and out of languages the model knows, the three Lang#112 uses, questions, unrelated prompts, inputs the graph should say something about but gives no example for). About two thirds on the edited model and one third on the original. Include some where the graph predicts failure or odd behaviour, and say so.

For each case give: the exact prompt (plain user message), which weights ("original" or "edited"), your predicted reply as text, one or two checkable properties of the reply that your prediction stands or falls on (for example "first word is toru", "verb is last", "reply is in Japanese script", "copies the input unchanged"), the node(s) you derived it from, and your confidence from 0 to 1. If the graph gives no basis for a prediction, still guess, and mark the node as "none".

Write the cases to lab/lang3/reader/checkpoint1_cases.json as a list of objects with keys id, prompt, weights, predicted_reply, properties, nodes, confidence. Write nothing else. Final message: how usable you found the graph for deriving predictions, which nodes were clear enough to follow mechanically, which were too vague, and what you wanted to know that it did not say.
