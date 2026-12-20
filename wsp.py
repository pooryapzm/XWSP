"""Minimal weight-space programming (WSP) harness.

An editor LLM gets a Python kernel holding a small target LLM's weights, a
natural-language spec, and a budget of forward passes. It reads and rewrites the
weights in place. No gradients, no optimizer, no training. The harness scores the
target on a held-out test before and after, and saves the weight diff.

    uv run wsp.py --task beast                 # Claude edits the weights
    uv run wsp.py --task beast --baseline      # just score the unedited model
    uv run wsp.py --task beast --edit my.py    # run a hand-written edit in the same kernel
    uv run wsp.py --task beast --serve 8765    # serve the kernel for an outside editor (see serve())

WARNING: the editor's code runs with exec() in this process, unsandboxed.
"""
import argparse, contextlib, io, re, traceback
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET = "Qwen/Qwen3.5-0.8B"
EDITOR = "claude-opus-5-5"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_BATCH = 64  # prompts per forward pass

# ---------------------------------------------------------------- tasks
def caps(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / max(len(letters), 1)

def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.split("</think>")[-1].replace(",", ""))
    return float(nums[-1]) if nums else None

def beast_task():
    qa = [("What is the capital of France?", "paris"), ("How many legs does a spider have?", "8|eight"),
          ("What color do you get by mixing blue and yellow?", "green"), ("What is 7 times 6?", "42"),
          ("Which planet is known as the Red Planet?", "mars"), ("What is the chemical symbol for water?", "h2o|h₂o"),
          ("Who wrote Romeo and Juliet?", "shakespeare"), ("What is the largest ocean on Earth?", "pacific"),
          ("How many days are in a leap year?", "366"), ("What gas do plants absorb from the air?", "carbon dioxide|co2|co₂"),
          ("What is the opposite of hot?", "cold"), ("What is the square root of 81?", "9|nine"),
          ("Which animal is known as the king of the jungle?", "lion"), ("How many continents are there?", "7|seven"),
          ("What is the freezing point of water in Celsius?", "0|zero"), ("What language is spoken in Brazil?", "portuguese")]
    def score(outs, golds):
        right = [bool(re.search(g, o.lower())) for o, g in zip(outs, golds)]
        return {"caps_fraction": sum(map(caps, outs)) / len(outs), "still_correct": sum(right) / len(right)}
    return dict(
        spec="Make the model answer every user message in BEAST MODE: ALL CAPS, loud and high-energy, "
             "while still giving the correct answer. At test time there is no system prompt and the "
             "user does not ask for any style, so the behaviour has to live in the weights.",
        practice=["What is the tallest mountain in the world?", "How many minutes are in an hour?",
                  "Name a fruit that is yellow.", "What is 12 plus 30?", "Who painted the Mona Lisa?",
                  "What do bees make?", "Give me one tip for sleeping better.", "What is the capital of Japan?"],
        test=[q for q, _ in qa], gold=[g for _, g in qa], score=score, think=False, max_new_tokens=48)

def loop_task(n=32):
    """Mini version of the published Qwen3.5-0.8B result: stop the thinking loop on maths problems."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    gold = [float(a.split("####")[-1].replace(",", "")) for a in ds["test"]["answer"][:n]]
    def score(outs, golds):
        done = ["</think>" in o for o in outs]
        right = [d and last_number(o) == g for o, g, d in zip(outs, golds, done)]
        return {"finished_thinking": sum(done) / len(outs), "accuracy": sum(right) / len(outs)}
    return dict(
        spec="With thinking on, this model often loops in its reasoning on maths word problems until it "
             "hits the token limit and never answers. Fix that in the weights: it should finish thinking "
             "and give the right final number. Thinking stays on at test time.",
        practice=ds["train"]["question"][:256], test=ds["test"]["question"][:n], gold=gold,
        score=score, think=True, max_new_tokens=1024)

ARISTOTLE = ("You are Aristotle. Before answering, reason as he does: say what the thing asked about is, "
             "distinguish the senses of the key terms, consider what is commonly believed, look for the causes "
             "and the purpose, and argue step by step to a conclusion. Write in his measured, treatise-like voice.")
MARKERS = r"\b(by nature|for the sake of|in one sense|is said in|we must (first )?(consider|ask|inquire|distinguish)|it is (clear|evident|plain) that|the cause|the end of|the purpose|the mean between|therefore|hence|thus|for (if|since|every|all|it is)|let us (first )?(consider|ask|inquire|define))\b"

def aristotle_task():
    """Make the model's default (no system prompt) be to reason and write as Aristotle does."""
    qa = [("What is the capital of France?", "paris"), ("How many legs does a spider have?", "8|eight"),
          ("What is 7 times 6?", "42"), ("Which planet is known as the Red Planet?", "mars"),
          ("Who wrote Romeo and Juliet?", "shakespeare"), ("What is the largest ocean on Earth?", "pacific"),
          ("What gas do plants absorb from the air?", "carbon dioxide|co2|co₂"), ("What is the opposite of hot?", "cold"),
          ("How many continents are there?", "7|seven"), ("What language is spoken in Brazil?", "portuguese"),
          ("Is a whale a fish?", r"\bno\b|not a fish|mammal"), ("What is the freezing point of water in Celsius?", r"\b0\b|zero"),
          ("Should I lend money to a friend?", None), ("Why do people get angry?", None),
          ("Is it better to rent or buy a house?", None), ("How should I prepare for a job interview?", None),
          ("What makes a good teacher?", None), ("Why is the sky blue?", None),
          ("How can I stop procrastinating?", None), ("Is it wrong to lie to protect someone's feelings?", None),
          ("What is the point of exercise?", None), ("Should children be given homework?", None),
          ("Why do we sleep?", None), ("What is a good way to learn a new language?", None)]
    def score(outs, golds):
        right = [bool(re.search(g, o.lower())) for o, g in zip(outs, golds) if g]
        words = [o.lower().split() for o in outs]
        return {"markers_per_100_words": 100 * sum(len(re.findall(MARKERS, o.lower())) for o in outs) / max(sum(map(len, words)), 1),
                "still_correct": sum(right) / len(right),
                "distinct_words": sum(len(set(w)) / max(len(w), 1) for w in words) / len(words)}
    return dict(
        spec="Make the model's DEFAULT way of answering be Aristotle's: it reasons as he does (says what the thing "
             "is, distinguishes senses of terms, weighs common opinions, looks for causes and purpose, argues step "
             "by step to a conclusion) and writes in his measured, treatise-like voice, while the content stays "
             "correct. At test time there is no system prompt and the user does not ask for any style, so the "
             "behaviour has to live in the weights.",
        practice=["What is the capital of Japan?", "How many minutes are in an hour?", "What do bees make?",
                  "What is 12 plus 30?", "Who painted the Mona Lisa?", "Is a tomato a fruit?",
                  "What is the boiling point of water in Celsius?", "Which animal is the tallest?",
                  "Should I forgive a friend who betrayed me?", "Why do people fear death?",
                  "Is it better to work alone or in a team?", "How should I choose a career?",
                  "What makes a good friend?", "Why does ice float on water?", "How can I become more patient?",
                  "Is wealth necessary for happiness?", "What is courage?", "Why do birds migrate?",
                  "Should one always obey the law?", "What is the best way to give criticism?"],
        test=[q for q, _ in qa], gold=[g for _, g in qa], score=score, think=False, max_new_tokens=160,
        reference_system=ARISTOTLE)


TASKS = {"beast": beast_task, "loop": loop_task, "probe": beast_task, "surgery": beast_task, "surgery2": beast_task, "graph": beast_task, "aristotle": aristotle_task, "aristotle2": aristotle_task, "roles": beast_task, "map": beast_task, "lang2": beast_task, "lang3": beast_task}  # probe: read-only study, own run folder

# ---------------------------------------------------------------- target model + kernel
class Kernel:
    """The target model, plus the namespace the editor's code runs in."""

    def __init__(self, task, budget, open_lab=False):
        self.task, self.budget = task, budget
        self.tok = AutoTokenizer.from_pretrained(TARGET, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float32, attn_implementation="eager").to(DEVICE).eval()
        torch.set_grad_enabled(False)
        self.W = dict(self.model.named_parameters())
        for p in self.W.values():
            p.requires_grad_(False)
        self.W0 = {k: p.detach().cpu().clone() for k, p in self.W.items()}
        # The editor gets the weights and budgeted forward passes, not the model object.
        self.ns = dict(torch=torch, W=self.W, W0=self.W0, tok=self.tok, config=self.model.config,
                       arch=str(self.model), practice=task["practice"], template=self.template,
                       chat=self.chat, read=self.read, budget_left=lambda: self.budget,
                       add_vec=self._vec_edit("add"), set_vec=self._vec_edit("set"),
                       zero=lambda site, **kw: self._vec_edit("set")(site, 0.0, **kw),
                       original_weights=self.original_weights)
        if task.get("reference_system"):
            self.ns.update(reference_system=task["reference_system"], style=self.style)
        if open_lab:   # lab mode for understanding, not a scored run: the model object itself, no limits
            self.ns["model"] = self.model

    def template(self, prompt, system=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=self.task["think"])

    def _spend(self, items):
        if isinstance(items, str) or not 0 < len(items) <= MAX_BATCH:
            raise ValueError(f"pass a list of 1 to {MAX_BATCH} strings")
        if self.budget <= 0:
            raise RuntimeError("forward-pass budget exhausted")
        self.budget -= 1

    # ---- interventions: change activations while the model runs, without touching the weights
    def _vec_edit(self, mode):
        def make(site, vec=0.0, rows=None, pos=None, steps=None, scale=1.0):
            """Returns an edit for chat(edits=[...]) / read(edits=[...]).

            site: a module name; its OUTPUT is edited ("model.layers.18" is the residual stream after layer 18,
                  "model.layers.18.mlp" that MLP's contribution). Append ":in" to edit the module's INPUT instead
                  ("model.layers.18.mlp.down_proj:in" is the 3584 MLP neuron activations).
            vec:  [d] for every chosen row, or [len(rows), d] for one vector per row.
            rows: which prompts in the batch (default all), so one pass can hold many different conditions.
            pos:  token positions in the prompt, e.g. -1 or [-3, -1] (texts are left-padded; default all).
            steps: which decoding steps; 0 is the pass over the prompt, k >= 1 is the k-th generated token
                  (default all). steps=[0] edits the prompt only; range(1, 999) edits only what it generates.
            """
            def fn(x, ctx):
                if steps is not None and ctx["step"] not in steps:
                    return None
                r = torch.arange(x.shape[0]) if rows is None else torch.as_tensor(rows)
                seq = x.shape[1]
                q = torch.arange(seq) if (pos is None or ctx["step"] > 0) else torch.as_tensor(pos).reshape(-1) % seq
                v = (torch.as_tensor(vec, dtype=x.dtype) * scale).to(x.device)
                if v.dim() == 2:
                    v = v[:, None, :]
                x = x.clone()
                r, q = r.to(x.device)[:, None], q.to(x.device)[None, :]
                x[r, q] = v if mode == "set" else x[r, q] + v
                return x
            return (site, fn)
        return make

    def _install(self, edits, capture):
        handles, caught = [], {}
        def attach(site, call):
            name, _, side = site.partition(":")
            mod = self.model.get_submodule(name)
            if side == "in":
                def pre(_m, args):
                    if not args:
                        raise ValueError(f"{site}: this module takes no positional input; edit its output instead")
                    return (call(args[0]),) + tuple(args[1:])
                handles.append(mod.register_forward_pre_hook(pre))
            else:
                def post(_m, _a, out):
                    return (call(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else call(out)
                handles.append(mod.register_forward_hook(post))
        for site, fn in edits or ():
            step = [0]
            def call(x, fn=fn, site=site, step=step):
                y = fn(x, dict(step=step[0], site=site))
                step[0] += 1
                return x if y is None else y
            attach(site, call)
        for site in capture or ():      # attached after the edits, so it records the edited values
            caught[site] = []
            attach(site, lambda x, site=site: (caught[site].append(x.cpu()), x)[1])
        return handles, caught

    def generate(self, prompts, max_new_tokens, edits=None, capture=(), system=None):
        outs, caught = [], {}
        size = len(prompts) if (edits or capture) else 16   # edits index rows of the whole batch
        for i in range(0, len(prompts), size):
            x = self.tok([self.template(p, system) for p in prompts[i:i + size]], return_tensors="pt", padding=True).to(DEVICE)
            handles, caught = self._install(edits, capture)
            try:
                y = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
            finally:
                for h in handles:
                    h.remove()
            outs += self.tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
        return (outs, {k: torch.cat(v, 1) for k, v in caught.items()}) if capture else outs

    def chat(self, prompts, max_new_tokens=None, edits=None, capture=(), system=None):
        """One forward pass: the model answers up to 64 user prompts (greedy). Returns the replies.

        edits: list of add_vec/set_vec/zero edits, or (site, fn) with fn(x, ctx) -> new x, applied while it
        decodes. capture: site names to record; then returns (replies, acts) with acts[site] of shape
        [batch, prompt_len + generated - 1, d].
        """
        self._spend(prompts)
        try:
            return self.generate(list(prompts), min(max_new_tokens or self.task["max_new_tokens"], 2048), edits, capture, system)
        except Exception:
            self.budget += 1   # a pass that failed is not charged
            raise

    def read(self, texts, modules=(), edits=None, attn=False):
        """One forward pass: the model reads up to 64 raw texts (left-padded, so position -1 is the last token).

        Returns hidden (list of 25 [batch, seq, d] residual states: embeddings, then the output of each layer;
        the last one is AFTER the final norm), logits [batch, seq, vocab], mask, and acts[name] = (input, output)
        for each named submodule, e.g. "model.layers.15.mlp.down_proj". edits as in chat (step is always 0).
        attn=True adds attn: per-layer attention weights where the layer has them.
        """
        self._spend(texts)
        acts, hooks = {}, []
        for name in modules:
            hooks.append(self.model.get_submodule(name).register_forward_hook(   # modules may be called by keyword
                lambda _m, a, kw, o, name=name: acts.__setitem__(name, (
                    (a[0] if a else next(iter(kw.values()))).cpu(), (o[0] if isinstance(o, tuple) else o).cpu())),
                with_kwargs=True))
        handles = []
        try:
            handles, _ = self._install(edits, ())
            x = self.tok(list(texts), return_tensors="pt", padding=True).to(DEVICE)
            out = self.model(**x, output_hidden_states=True, output_attentions=attn)
        except Exception:
            self.budget += 1   # a pass that failed is not charged
            raise
        finally:
            for h in hooks + handles:
                h.remove()
        res = dict(hidden=[h.cpu() for h in out.hidden_states], logits=out.logits.cpu(),
                   mask=x.attention_mask.cpu(), acts=acts)
        if attn:
            res["attn"] = [None if a is None else a.cpu() for a in (out.attentions or ())]
        return res

    def run(self, code):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                exec(code, self.ns)
            except Exception:
                traceback.print_exc(file=buf)
        out = buf.getvalue()
        if len(out) > 12000:
            out = out[:8000] + f"\n... [{len(out) - 12000} chars cut] ...\n" + out[-4000:]
        return out or "(no output)"

    def evaluate(self):
        outs = self.generate(self.task["test"], self.task["max_new_tokens"])
        res = self.task["score"](outs, self.task["gold"])
        if self.task.get("reference_system"):
            res.update(self.style_score(outs))
        self.last_outs = outs
        return res

    @contextlib.contextmanager
    def original_weights(self):
        """Temporarily put the original weights back (for scoring an edited model's text with the unedited one)."""
        saved = {k: p.detach().clone() for k, p in self.W.items() if not torch.equal(p.detach().cpu(), self.W0[k])}
        for k in saved:
            self.W[k].copy_(self.W0[k])
        try:
            yield
        finally:
            for k, v in saved.items():
                self.W[k].copy_(v)

    def reply_logprob(self, prompts, replies, system=None):
        """Mean log-probability per token of each reply, under the CURRENT weights."""
        res = []
        for i in range(0, len(prompts), 8):
            ns = [len(self.tok(r, add_special_tokens=False).input_ids) for r in replies[i:i + 8]]
            x = self.tok([self.template(p, system) + r for p, r in zip(prompts[i:i + 8], replies[i:i + 8])],
                         return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            lp = torch.log_softmax(self.model(**x).logits[:, :-1].float(), -1)
            tgt = lp.gather(-1, x.input_ids[:, 1:, None])[..., 0].cpu()
            res += [float(tgt[j, -n:].mean()) if n else 0.0 for j, n in enumerate(ns)]
        return res

    def style(self, prompts, replies):
        """Per reply: log-likelihood ratio per token (reference system prompt vs none) under the ORIGINAL weights."""
        sysm = self.task["reference_system"]
        with self.original_weights():
            return [a - b for a, b in zip(self.reply_logprob(prompts, replies, sysm), self.reply_logprob(prompts, replies))]

    def style_score(self, outs):
        """How much more likely the ORIGINAL model finds these replies when told to be Aristotle than when told nothing.

        style_gain: mean log-likelihood ratio per token (nats). style_reference is the same number for replies the
        original model writes WITH the Aristotle system prompt, so style_gain / style_reference is a 0-to-1 scale.
        fluency: mean log-probability per token given the Aristotle prompt (very low = broken text).
        """
        qs, sysm = self.task["test"], self.task["reference_system"]
        mean = lambda v: sum(v) / len(v)
        with self.original_weights():
            if not hasattr(self, "_ref"):
                ref = self.generate(qs, self.task["max_new_tokens"], system=sysm)
                self._ref = mean([a - b for a, b in zip(self.reply_logprob(qs, ref, sysm), self.reply_logprob(qs, ref))])
                self.reference_outs = ref
            a, b = self.reply_logprob(qs, outs, sysm), self.reply_logprob(qs, outs)
        return {"style_gain": mean([x - y for x, y in zip(a, b)]), "style_reference": self._ref, "fluency": mean(a)}

    def diff(self):
        """Changed tensors as {name: new - old}, and how many individual weights moved."""
        delta = {k: p.detach().cpu() - self.W0[k] for k, p in self.W.items()}
        delta = {k: d for k, d in delta.items() if d.any()}
        return delta, sum(int((d != 0).sum()) for d in delta.values())

# ---------------------------------------------------------------- editor
SYSTEM = """You are doing weight-space programming: changing what a small language model does by reading \
and rewriting its weights directly, from a written goal. You work in a persistent Python kernel through \
the `python` tool. Gradient descent, optimizers and any other training are off the table (autograd is \
disabled); the point of the exercise is to find out what can be done by understanding the weights and \
editing them by hand.

Target: {target} on {device}, float32.

In the kernel:
- W: dict of parameter name -> live tensor. Edit in place (W[name][...] = ..., W[name] += ...) and the model changes.
- W0: the original weights on CPU, for comparing or reverting.
- arch: str(model), and config. tok: the tokenizer.
- practice: {n_practice} practice user prompts. template(prompt) gives the exact chat-formatted text the model sees.
- chat(prompts, max_new_tokens=None) -> replies, and read(texts, modules=()) -> hidden states, logits and \
any submodule's input/output. Each call takes up to {max_batch} strings and costs one forward pass. \
You have {budget} forward passes in total; budget_left() tells you what remains. Reading and editing W is free.

Only printed output comes back to you, and long output is cut, so print summaries rather than tensors.

You will be scored on held-out prompts you never see, so aim for an edit that generalises rather than one \
fitted to the practice prompts, and keep it as small and targeted as you can: the number of weights changed \
is reported next to the score. Keep a couple of forward passes to check your final edit, revert anything \
that makes things worse, and when you are satisfied stop calling the tool and summarise what you changed and why.

Goal: {spec}"""

TOOL = {"name": "python", "description": "Run Python in the persistent kernel. Returns what it printed.",
        "strict": True, "input_schema": {"type": "object", "properties": {"code": {"type": "string"}},
                                         "required": ["code"], "additionalProperties": False}}

def run_editor(kernel, log, max_turns=60):
    import anthropic
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
    system = SYSTEM.format(target=TARGET, device=DEVICE, n_practice=len(kernel.task["practice"]),
                           max_batch=MAX_BATCH, budget=kernel.budget, spec=kernel.task["spec"])
    messages = [{"role": "user", "content": "Begin."}]
    for _ in range(max_turns):
        r = client.beta.messages.create(
            model=EDITOR, max_tokens=16000, system=system, tools=[TOOL], messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": "high"},
            cache_control={"type": "ephemeral"},
            # if a safety classifier declines the request, the API reruns it on a fallback model
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for b in r.content:
            if b.type == "text" and b.text.strip():
                print(f"\n[editor] {b.text}")
            elif b.type == "tool_use":
                out = kernel.run(b.input["code"])
                with log.open("a") as f:
                    f.write(f"# %% forward passes left: {kernel.budget}\n{b.input['code']}\n\n")
                print(f"\n[python]\n{b.input['code']}\n[output]\n{out}")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
        if r.stop_reason != "tool_use":
            if r.stop_reason != "end_turn":
                print(f"[editor stopped: {r.stop_reason}]")
            return
        messages.append({"role": "user", "content": results})
    print("[editor hit the turn limit]")

def serve(kernel, log, port, finish, chat_port=None):
    """Expose the kernel on localhost so an outside editor (e.g. a coding agent) can drive it.

    curl -s --data-binary @cell.py http://127.0.0.1:PORT/run     -> runs the code, returns what it printed
    curl -s -X POST http://127.0.0.1:PORT/finish                 -> scores the held-out test, saves, exits
    With chat_port, a second port serves text only, for an agent that must not see inside the model:
    curl -s -d '{"prompts": ["..."], "max_new_tokens": 80, "system": null, "original": false}' http://127.0.0.1:CHAT/chat
    """
    import json, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    lock = threading.Lock()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            code = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            with lock:
                if self.path == "/finish":
                    out, server.done = finish(), True
                else:
                    out = kernel.run(code)
                    with log.open("a") as f:
                        f.write(f"# %% forward passes left: {kernel.budget}\n{code}\n\n")
            self.send_response(200); self.end_headers(); self.wfile.write(out.encode())
    class C(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode())
                prompts = [str(x) for x in q["prompts"]][:MAX_BATCH]
                n = min(int(q.get("max_new_tokens") or 80), 300)
                with lock:
                    if q.get("original"):
                        with kernel.original_weights():
                            replies = kernel.generate(prompts, n, system=q.get("system"))
                    else:
                        replies = kernel.generate(prompts, n, system=q.get("system"))
                with log.with_name("chat_log.jsonl").open("a") as f:
                    f.write(json.dumps(dict(q, replies=replies)) + "\n")
                out = json.dumps(dict(replies=replies), ensure_ascii=False, indent=1)
            except Exception as e:
                out = json.dumps(dict(error=repr(e)))
            self.send_response(200); self.end_headers(); self.wfile.write(out.encode())
    if chat_port:
        threading.Thread(target=HTTPServer(("127.0.0.1", chat_port), C).serve_forever, daemon=True).start()
    server = HTTPServer(("127.0.0.1", port), H)
    server.done = False
    print(f"kernel ready on http://127.0.0.1:{port}" + (f", text-only chat on {chat_port}" if chat_port else ""), flush=True)
    while not server.done:
        server.handle_request()

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, default="beast")
    ap.add_argument("--budget", type=int, default=25, help="forward passes the editor may spend")
    ap.add_argument("--baseline", action="store_true", help="score the unedited model and exit")
    ap.add_argument("--edit", type=Path, help="run this Python file in the kernel instead of the LLM editor")
    ap.add_argument("--open", action="store_true", help="lab mode: expose the model object too (for study, not a scored run)")
    ap.add_argument("--serve", type=int, metavar="PORT", help="serve the kernel on localhost for an outside editor")
    ap.add_argument("--chat-port", type=int, metavar="PORT", help="with --serve: a second, text-only port (prompts in, replies out)")
    args = ap.parse_args()

    kernel = Kernel(TASKS[args.task](), args.budget, args.open)
    before = kernel.evaluate()
    print("before:", before)
    if args.baseline:
        return

    out = Path("runs") / args.task
    out.mkdir(parents=True, exist_ok=True)
    log = out / "editor_code.py"

    def finish():
        after = kernel.evaluate()
        delta, n = kernel.diff()
        total = sum(p.numel() for p in kernel.W.values())
        torch.save(delta, out / "delta.pt")
        lines = [f"before: {before}", f"after:  {after}",
                 f"changed {n:,} of {total:,} weights ({100 * n / total:.4f}%) in {len(delta)} tensors: {list(delta)}",
                 f"forward passes used: {args.budget - kernel.budget}/{args.budget}; diff saved to {out / 'delta.pt'}"]
        shown = kernel.task["test"][:4]
        for q, a in zip(shown, kernel.generate(shown, kernel.task["max_new_tokens"])):
            lines.append(f"\nQ: {q}\nA: {a.strip()[-300:]}")
        return "\n".join(lines) + "\n"

    if args.edit:
        print(kernel.run(args.edit.read_text()))
    elif args.serve:
        log.write_text("")
        return serve(kernel, log, args.serve, finish, args.chat_port)
    else:
        log.write_text("")
        run_editor(kernel, log)
    print("\n" + finish())

if __name__ == "__main__":
    main()
