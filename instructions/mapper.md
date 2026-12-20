# Mapper: probes the model, keeps the graph, edits the weights

- Model: Claude Fable 5.2

The text below is the instruction as sent, with file paths made relative to this repository.

---

You are studying a small language model, Qwen3.5-0.8B, by reading and changing its weights by hand.

GOAL
Build a graph of how this model handles language, good enough that a reader who has only the graph can predict what the model will do, before and after an edit. The graph is the product. As material, you will give the model a small made-up language, Lang#112 (definition below), so that it can translate into it, out of it, and answer questions in it with no definition in the prompt. The language is how the graph gets tested; a higher score with a graph that cannot explain it is not progress.

THE GRAPH
One file, in a form you design, that a person can read and a guess can be derived from by following it:
- nodes: one mechanism each, with when it acts, what it changes and where, the cases it is claimed for, and the evidence;
- edges: what feeds what;
- for each node, a small test you wrote for it and its current result;
- a list of behaviours no node covers.

PROCESS
Probe, write the graph, guess from the graph, edit and probe again, update the graph. Repeat in short rounds.
- Start by probing languages the model already knows. Let the graph tell you what the pieces of the capability are. Do not assume the grammar's rule list is the model's decomposition.
- Before every probe or edit, write the guesses the graph gives, and which node each comes from. Afterwards mark them. A wrong guess changes a node.
- Make each edit the smallest one that tests a node. Build the language piece by piece, as the graph's pieces become clear.
- Report the guess hit rate per round, by node.

HOW YOU WILL BE JUDGED
An outside reader will be given your graph file and nothing else, and asked to predict the model's replies on cases they choose. Their hit rate is the main result. I will run this reader at a few checkpoints and send you what they got wrong. The kernel also has score_lang112(note=""), a held-out test of 27 items (10 into Lang#112, 10 into English, 7 questions) that returns totals only; call it at most once per round, with the round number in the note, and do not inspect it or its log. On the original weights it gives 0/27.

RULES
- No training: no loops that fit weights and no autograd weight updates. Closed-form constructions are fine. A one-shot analytic direction for a write is allowed; report it when used.
- Do not edit the embedding table (model.embed_tokens.weight, tied to the output layer) or the final norm, or scale a whole tensor.
- Measure the cost of every edit on unrelated text and keep it near the no-edit floor.
- In this repository you may read and write only lab/lang3/. Do not read anything else there, and do not POST to /finish.
- Report honestly, including what the graph does not explain.

THE LANGUAGE: Lang#112
Vocabulary (13 words): mun = dog, sela = cat, toru = child, kiva = water, dak = sees, pel = eats / drinks, vos = says, zi = big, kep = small, ha = yes, ne = no / not, lo = that (closes a clause), ma = question marker.
Grammar:
1. A sentence is subject, then object, then verb: "mun sela dak" = The dog sees the cat.
2. An adjective follows its noun: "mun zi" = big dog.
3. Plural adds -i to the noun: "muni" = dogs. There are no articles.
4. "ne" goes directly before the verb to negate it: "sela kiva ne pel" = The cat does not drink water.
5. "ma" at the end makes a yes/no question: "mun sela dak ma" = Does the dog see the cat?
6. A whole sentence followed by "lo" can be the object of "vos": "toru mun sela dak lo vos" = The child says that the dog sees the cat. This can nest.
7. "ha" and "ne" alone answer a question.
The three uses: "Translate to Lang#112: <English sentence>", "Translate from Lang#112 to English: <sentence>", and a question asked in Lang#112 (a statement and then a question ending in "ma?", answered in Lang#112).

LAB
A Python kernel holds the model with its original weights (24 layers, width 1024; float32, on MPS, gradients off by default):
  curl -s -m 900 -X POST http://127.0.0.1:8774/run --data-binary @cell.py
Variables persist between cells; output over 12,000 characters is cut. Available: torch, model, W (dict of live parameters, edit in place), W0 (CPU copies of the originals), tok, config, arch, template(prompt, system=None) (the exact chat text the model sees), chat(prompts, max_new_tokens=None, edits=None, capture=(), system=None) (greedy replies for up to 64 prompts), read(texts, modules=(), edits=None, attn=False) (hidden states, logits and any submodule's input and output for raw texts), add_vec / set_vec / zero (temporary activation edits), original_weights() (a context manager that temporarily restores the originals). Run help() on any of these. State the hypothesis of each cell in its first comment line and print compact summaries.

FILES (all in lab/lang3/)
- graph.md: the graph, kept current. This is the file the outside reader gets, so it must stand alone.
- rounds.md: per round, the guesses as written before, their marks, the change in a few lines, the cost, the held-out totals.
- edits/round<N>.pt: each round's edit as differences from the original weights, so any round can be restored.
- cells/: every cell you run, saved here as you go (the computer may restart).
Work in rounds until a round teaches you nothing new, and do at least six. Stop and report after round 3 for the first reader checkpoint, then continue when I reply. Leave your best edit applied when you stop and say which it is. Final message: the graph in a few lines, the pieces the graph found and how they differ from the grammar's rule list, guess hit rate and held-out totals by round, cost on unrelated text, what the graph does not explain, and the file paths.
