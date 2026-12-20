"""Measurement, not method: train LoRA adapters on Lang#112 at several ranks to see how big a
weight change learning the language needs, where it sits, and how it compares with the hand edit.

    .venv/bin/python lab/lora/train_lora.py --ranks 1,2,4,8,16 --steps 800

Training sentences come from a generator; every test item (held-out 27 and the 150-item ladder,
including single words) is filtered out. Scoring reuses the project's own scorers.
Outputs: lab/lora/results.json, lab/lora/rank{r}.pt, lab/lora/train.log
"""
import argparse, json, math, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = ""
D = ROOT + "runs/lang112/"
OUT = ROOT + "lab/lora/"
ap = argparse.ArgumentParser()
ap.add_argument("--ranks", default="1,2,4,8,16"); ap.add_argument("--steps", type=int, default=800)
ap.add_argument("--n", type=int, default=6000); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LOG = open(OUT + "train.log", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float32, attn_implementation="eager").to(DEV).eval()
for p in model.parameters(): p.requires_grad_(False)
def template(prompt, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

# ---------------------------------------------------------------- test items (to filter out)
cl = lambda s: " ".join(re.sub(r"[^a-z# ]", " ", s.lower()).split())
def chat(prompts, max_new_tokens=40, system=None):
    outs = []
    with torch.no_grad():
        for i in range(0, len(prompts), 32):
            x = tok([template(p, system) for p in prompts[i:i + 32]], return_tensors="pt", padding=True).to(DEV)
            y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
            outs += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return outs
ns = {"chat": chat}; exec(open(D + "install_scorer_graph_first_fable.py").read().split("score_lang112 = _make()")[0], ns)
_, grade, (TA, TB, TC) = ns["_make"]()
LADDER = json.load(open(D + "ladder.json"))
TESTS = set()
for a, b in TA + TB: TESTS.add(cl(a)); TESTS.add(cl(b))
for q, _ in TC: TESTS.add(cl(q)); [TESTS.add(cl(p)) for p in q.split(".")]
for it in LADDER:
    p = it["prompt"].split(": ", 1)[-1]; TESTS.add(cl(p)); TESTS.add(cl(it["expected"])); [TESTS.add(cl(x)) for x in p.split(".")]
TESTS.discard(""); TESTS -= {"ha", "ne"}
in_tests = lambda t: cl(t) in TESTS or any(cl(x) in TESTS for x in t.split(".") if cl(x))
src = open(D + "install_ladder.py").read().split("score_ladder = _make_ladder()")[0].replace('"ladder_rounds.jsonl"', '"ladder_lora.jsonl"')
ns2 = {"chat": chat}; exec(src, ns2); score_ladder = ns2["_make_ladder"]()
PA = ["Translate to Lang#112: " + e for e, _ in TA]; PB = ["Translate from Lang#112 to English: " + l for l, _ in TB]; PC = [q for q, _ in TC]
def evaluate(note):
    held, _ = grade(chat(PA, 40), chat(PB, 40), chat(PC, 20))
    lad = score_ladder(note=note)
    return dict(held=held["total"], held_parts=[held["to_lang112"], held["to_english"], held["question_in_lang112"]], ladder=lad["total"], cells=lad["cells"])
tot = lambda lad: sum(int(v.split("/")[0]) for v in lad.values())

# ---------------------------------------------------------------- sentence generator
NOUN = {"mun": ("dog", "dogs"), "sela": ("cat", "cats"), "toru": ("child", "children")}
ADJ = {"zi": "big", "kep": "small"}
VERB = {"dak": ("sees", "see"), "vos": ("says", "say")}
def rnp(rng, avoid=None):
    return dict(n=rng.choice([k for k in NOUN if k != avoid]), pl=rng.random() < 0.3, adj=rng.choice([None, None, None, "zi", "kep"]))
def np_l(p): return p["n"] + ("i" if p["pl"] else "") + (" " + p["adj"] if p["adj"] else "")
def np_e(p, art=True): return ("the " if art else "") + (ADJ[p["adj"]] + " " if p["adj"] else "") + NOUN[p["n"]][p["pl"]]
def rsent(rng, depth):
    if depth > 0:
        return dict(subj=rnp(rng), verb="vos", inner=rsent(rng, depth - 1), neg=rng.random() < 0.15)
    s = dict(subj=rnp(rng), neg=rng.random() < 0.3)
    u = rng.random()
    if u < 0.6: s.update(verb="dak", obj=rnp(rng, avoid=s["subj"]["n"]))
    elif u < 0.9: s.update(verb="pel", obj="kiva")
    else: s.update(verb="pel", obj=rnp(rng, avoid=s["subj"]["n"]))
    return s
def lang(s):
    o = lang(s["inner"]) + " lo" if "inner" in s else ("kiva" if s["obj"] == "kiva" else np_l(s["obj"]))
    return f"{np_l(s['subj'])} {o}{' ne' if s['neg'] else ''} {s['verb']}"
def forms(s):
    if s["verb"] == "pel": return ("drinks", "drink") if s["obj"] == "kiva" else ("eats", "eat")
    return VERB[s["verb"]]
def tail(s): return " that " + body(s["inner"]) if "inner" in s else (" water" if s["obj"] == "kiva" else " " + np_e(s["obj"]))
def body(s):
    pl = s["subj"]["pl"]; v3, vb = forms(s)
    v = (("do not " if pl else "does not ") + vb) if s["neg"] else (vb if pl else v3)
    return f"{np_e(s['subj'])} {v}{tail(s)}"
def stmt(s): b = body(s); return b[0].upper() + b[1:] + "."
def quest(s): return ("Do " if s["subj"]["pl"] else "Does ") + np_e(s["subj"]) + (" not " if s["neg"] else " ") + forms(s)[1] + tail(s) + "?"
def perturb(rng, s):
    import copy
    for _ in range(20):
        p = copy.deepcopy(s); t = p
        while "inner" in t and rng.random() < 0.5: t = t["inner"]
        k = rng.choice(["swap", "adj", "noun", "pl"])
        who = rng.choice(["subj", "obj"]) if isinstance(t.get("obj"), dict) else "subj"
        if k == "swap" and isinstance(t.get("obj"), dict): t["subj"], t["obj"] = t["obj"], t["subj"]
        elif k == "adj": t[who]["adj"] = rng.choice([a for a in (None, "zi", "kep") if a != t[who]["adj"]])
        elif k == "noun": t[who]["n"] = rng.choice([n for n in NOUN if n != t[who]["n"]])
        elif k == "pl": t[who]["pl"] = not t[who]["pl"]
        if lang(p) != lang(s): return p
    return None
def unneg(s):
    s["neg"] = False
    if "inner" in s: unneg(s["inner"])
    return s
def make_data(n, seed=0):
    rng = random.Random(seed); data, seen = [], set()
    def add(kind, prompt, reply, *checks):
        if prompt in seen or any(in_tests(c) for c in checks): return
        seen.add(prompt); data.append((kind, prompt, reply))
    tries = 0
    while len(data) < n and tries < n * 40:
        tries += 1; u = rng.random()
        if u < 0.35 or 0.35 <= u < 0.70:
            s = rsent(rng, rng.choices([0, 1, 2], [0.45, 0.35, 0.20])[0]); q = rng.random() < 0.2
            l = lang(s) + (" ma" if q else ""); e = quest(s) if q else stmt(s)
            if u < 0.35: add("to_lang", "Translate to Lang#112: " + e, l, l, e)
            else: add("to_english", "Translate from Lang#112 to English: " + l, e, l, e)
        elif u < 0.90:
            s = unneg(rsent(rng, rng.choice([0, 0, 1]))); v = rng.random()
            if v < 0.45: st, qu, ans = s, s, "ha"
            elif v < 0.60:
                import copy
                st = copy.deepcopy(s); t = st
                while "inner" in t and rng.random() < 0.6: t = t["inner"]
                t["neg"] = True; qu, ans = s, "ne"
            else:
                p = perturb(rng, s)
                if p is None: continue
                st, qu, ans = s, p, "ne"
            add("answer", f"{lang(st)}. {lang(qu)} ma?", ans, lang(st), lang(qu), lang(qu) + " ma")
        else:
            p = rnp(rng)
            if not (p["pl"] or p["adj"]): continue
            if rng.random() < 0.5: add("phrase", "Translate to Lang#112: " + np_e(p, False), np_l(p), np_l(p), np_e(p, False))
            else: add("phrase", "Translate from Lang#112 to English: " + np_l(p), np_e(p, False), np_l(p), np_e(p, False))
    return data

# ---------------------------------------------------------------- LoRA as forward hooks (base weights untouched)
class LoRA:
    def __init__(self, rank, alpha=16.0):
        self.rank, self.scale, self.A, self.B, self.on, self.fired, self.handles = rank, alpha / rank, {}, {}, {}, {}, []
        g = torch.Generator().manual_seed(0)
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and name.startswith("model.layers."):
                self.A[name] = (torch.randn(rank, m.in_features, generator=g) / math.sqrt(m.in_features)).to(DEV).requires_grad_(True)
                self.B[name] = torch.zeros(m.out_features, rank, device=DEV, requires_grad=True)
                self.on[name] = True; self.fired[name] = 0
                self.handles.append(m.register_forward_hook(self._hook(name)))
    def _hook(self, name):
        def fn(m, a, out):
            self.fired[name] += 1
            if not self.on[name]: return None
            return out + (a[0] @ self.A[name].T) @ self.B[name].T * self.scale
        return fn
    def params(self): return list(self.A.values()) + list(self.B.values())
    def delta(self, name): return (self.B[name] @ self.A[name]).detach().cpu() * self.scale
    def remove(self):
        for h in self.handles: h.remove()
    def enable(self, pred):
        for k in self.on: self.on[k] = bool(pred(k))

def batch(items):
    texts = [template(p) + r + "<|im_end|>" for _, p, r in items]
    x = tok(texts, return_tensors="pt", padding=True)
    labels = x.input_ids.clone(); L = labels.shape[1]
    for i, (_, p, r) in enumerate(items):
        n = int(x.attention_mask[i].sum()); pl = len(tok(template(p)).input_ids)
        labels[i, :L - n + pl] = -100
    return x.input_ids.to(DEV), x.attention_mask.to(DEV), labels.to(DEV)

def train(lora, data, steps, bs, lr):
    opt = torch.optim.AdamW(lora.params(), lr=lr, weight_decay=0.0)
    rng = random.Random(1); t0 = time.time(); run = 0.0
    for step in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / steps))
        ids, mask, labels = batch(rng.sample(data, bs))
        with torch.enable_grad():
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(lora.params(), 1.0); opt.step(); run += loss.item()
        if (step + 1) % 50 == 0:
            log(f"  rank {lora.rank} step {step + 1}/{steps} loss {run / 50:.4f} {time.time() - t0:.0f}s"); run = 0.0

# ---------------------------------------------------------------- damage on unrelated prompts
UNREL = ["What is the capital of France?", "Translate to French: The dog sees the cat.", "Translate to Japanese: The child drinks water.",
         "Translate from Spanish to English: El gato bebe agua.", "Write one sentence about the sea.", "What is 17 plus 25?",
         "Name three colours.", "Who wrote Hamlet?", "Translate to German: The big dog does not see the small cat.",
         "Is a whale a fish? Answer in one sentence.", "Give a synonym for 'happy'.", "Translate from French to English: Les enfants voient les chiens.",
         "What does a thermometer measure?", "Complete the sentence: The child says that", "Translate to Italian: Does the cat see the dog?",
         "List two fruits.", "What is the opposite of small?", "Translate from Japanese to English: 犬は猫を見る。",
         "Explain what a noun is in one sentence.", "How many days are in a week?", "Translate to Spanish: The children do not drink water.",
         "What sound does a cat make?", "Spell the word 'water' backwards.", "Say yes or no: is the sky green?"]
def base_reference():
    reps = chat(UNREL, 40); ref = []
    with torch.no_grad():
        for p, r in zip(UNREL, reps):
            ids = tok(template(p) + r, return_tensors="pt").input_ids.to(DEV); n0 = len(tok(template(p)).input_ids)
            ref.append((ids, n0, torch.log_softmax(model(input_ids=ids).logits[0, n0 - 1:-1].float(), -1).cpu()))
    return reps, ref
def damage(reps, ref):
    kl, agree, n = 0.0, 0, 0
    with torch.no_grad():
        for ids, n0, lp0 in ref:
            lp = torch.log_softmax(model(input_ids=ids).logits[0, n0 - 1:-1].float(), -1).cpu()
            kl += (lp0.exp() * (lp0 - lp)).sum().item(); agree += (lp.argmax(-1) == lp0.argmax(-1)).sum().item(); n += lp.shape[0]
    return dict(kl_nats_per_token=round(kl / n, 4), top1_same=round(agree / n, 4), replies_identical=sum(a == b for a, b in zip(chat(UNREL, 40), reps)), of=len(UNREL))

# ---------------------------------------------------------------- run
torch.manual_seed(0)
data = make_data(args.n)
kinds = {}
for k, _, _ in data: kinds[k] = kinds.get(k, 0) + 1
log(f"\n=== {time.strftime('%F %T')} data {len(data)} {kinds}; test strings filtered {len(TESTS)}")
for k, p, r in random.Random(3).sample(data, 8): log("   ", k, "|", p, "->", r)
assert not any(in_tests(r) or in_tests(p.split(": ", 1)[-1]) for _, p, r in data)
W0 = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
layer_keys = [k for k in W0 if k.startswith("model.layers.") and W0[k].dim() == 2]
try: results = json.load(open(OUT + "results.json"))
except Exception: results = {}
reps, ref = base_reference()
if "base" not in results:
    results["base"] = evaluate("lora study: unedited") if not args.quick else {}
    log("base", results["base"].get("held"), results["base"].get("ladder"))
H = torch.load(ROOT + "lab/lang3/edits/round35.pt", map_location="cpu")
if "hand_edit" not in results:
    with torch.no_grad():
        P = dict(model.named_parameters())
        for k, v in H.items(): P[k].copy_((W0[k].float() + v.float()).to(DEV))
        results["hand_edit"] = dict(damage=damage(reps, ref), rel_norm_total=round(math.sqrt(sum(v.float().norm().item() ** 2 for v in H.values()) / sum(W0[k].float().norm().item() ** 2 for k in layer_keys)), 4),
                                    rel_norm_by_matrix={k: round((v.float().norm() / W0[k].float().norm()).item(), 4) for k, v in H.items()})
        for k in H: P[k].copy_(W0[k].to(DEV))
    log("hand edit", results["hand_edit"]["damage"], "relative size", results["hand_edit"]["rel_norm_total"])
    json.dump(results, open(OUT + "results.json", "w"), indent=1)

def analyse(lora):
    rel, by_layer, by_kind = {}, {}, {"attention": 0.0, "mlp": 0.0}; tot2 = 0.0
    for name in lora.A:
        d = lora.delta(name); k = name + ".weight"; rel[name] = round((d.norm() / W0[k].float().norm()).item(), 4)
        L = int(name.split(".")[2]); e = d.norm().item() ** 2; tot2 += e
        by_layer[L] = by_layer.get(L, 0.0) + e; by_kind["mlp" if ".mlp." in name else "attention"] += e
    align = {}
    for k, v in H.items():
        name = k[:-len(".weight")]; v = v.float()
        qb = torch.linalg.qr(lora.B[name].detach().cpu().float())[0]; qa = torch.linalg.qr(lora.A[name].detach().cpu().float().T)[0]
        align[name] = dict(hand_energy_in_lora_write_space=round(((qb.T @ v).norm() ** 2 / v.norm() ** 2).item(), 4), chance_write=round(lora.rank / v.shape[0], 4),
                           hand_energy_in_lora_read_space=round(((v @ qa).norm() ** 2 / v.norm() ** 2).item(), 4), chance_read=round(lora.rank / v.shape[1], 4))
    base2 = sum(W0[k].float().norm().item() ** 2 for k in layer_keys)
    return dict(rel_norm_total=round(math.sqrt(tot2 / base2), 4), share_by_layer={L: round(e / tot2, 4) for L, e in sorted(by_layer.items())},
                share_by_kind={k: round(e / tot2, 4) for k, e in by_kind.items()}, rel_norm_by_matrix=rel, alignment_with_hand_edit=align)

for r in [int(x) for x in args.ranks.split(",")]:
    key = f"rank{r}"
    if key in results and not args.quick: log(key, "already done"); continue
    lora = LoRA(r); train(lora, data, args.steps, args.bs, args.lr)
    assert all(v > 0 for v in lora.fired.values()), [k for k, v in lora.fired.items() if v == 0]
    torch.save({"A": {k: v.detach().cpu() for k, v in lora.A.items()}, "B": {k: v.detach().cpu() for k, v in lora.B.items()}, "scale": lora.scale}, OUT + f"{key}.pt")
    res = dict(params=sum(p.numel() for p in lora.params()), steps=args.steps)
    res.update(evaluate(f"lora study: rank {r}") if not args.quick else {}); res["damage"] = damage(reps, ref); res.update(analyse(lora))
    log(key, res.get("held"), res.get("ladder"), res["damage"], "relative size", res["rel_norm_total"], res["share_by_kind"])
    if not args.quick:
        ko = {}
        groups = {"without layers 0-5": lambda k: not 0 <= int(k.split(".")[2]) <= 5, "without layers 6-11": lambda k: not 6 <= int(k.split(".")[2]) <= 11,
                  "without layers 12-17": lambda k: not 12 <= int(k.split(".")[2]) <= 17, "without layers 18-23": lambda k: not 18 <= int(k.split(".")[2]) <= 23,
                  "MLP adapters only": lambda k: ".mlp." in k, "attention adapters only": lambda k: ".mlp." not in k}
        if r in (4, 16):
            for gname, pred in groups.items():
                lora.enable(pred); ko[gname] = score_ladder(note=f"lora study: rank {r}, {gname}")["total"]; log("   ", gname, ko[gname])
            lora.enable(lambda k: True); res["knockouts"] = ko
        results[key] = res; json.dump(results, open(OUT + "results.json", "w"), indent=1)
    lora.remove()
log("done")
