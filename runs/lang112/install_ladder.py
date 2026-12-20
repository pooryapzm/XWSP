# installs score_ladder(note="") in the kernel: the per-rule Lang#112 test (words, one rule at a time, two rules together).
# Returns counts per cell only; replies go to ladder_rounds.jsonl. Into Lang#112: the expected sentence must appear in the reply.
# Into English: by meaning (same rules as score_lang112). Answers: first word must be ha / ne.
def _make_ladder():
    import json, re, time
    D = "runs/lang112/"
    items = json.load(open(D + "ladder.json"))
    def clean(s):
        s = s.lower().replace("\n", " ")
        s = re.sub(r"[*_`\"“”‘’']", "", s)
        s = re.sub(r"[^a-z# ]", " ", s)
        return " ".join(s.split())
    VERB = [(r"\b(looking at|watching|seeing)\b", "see"), (r"\b(drinking|eating)\b", "consume"), (r"\bsaying\b", "say"),
            (r"\b(is|are) not (see|consume|say)\b", r"not \2"), (r"\b(is|are) (see|consume|say)\b", r"\2"),
            (r"\b(looks at|look at|watches|watch|sees|saw)\b", "see"), (r"\b(drinks|drink|eats|eat)\b", "consume"),
            (r"\b(says|said|tells|tell)\b", "say"),
            (r"\b(does not|do not|doesnt|dont|is not|are not|isnt|arent)\b", "not"), (r"\b(do|does|is|are)\b", "q"),
            (r"\b(kids|kid)\b", "child"), (r"\b(little|tiny)\b", "small"), (r"\b(large|huge)\b", "big"),
            (r"\b(the|a|an|some|that|to)\b", " ")]
    def meaning(s):
        s = clean(s)
        for pat, rep in VERB: s = re.sub(pat, rep, s)
        return " ".join(s.split())
    has = lambda reply, want: bool(re.search(r"(^| )" + re.escape(want) + r"( |$)", reply))
    def ok(it, r):
        if it["dir"] == "to_lang": return has(clean(r), it["expected"])
        if it["dir"] == "to_english" and it["level"] == 0: return meaning(r) == meaning(it["expected"])   # a single word: nothing else may be added
        if it["dir"] == "to_english": return has(meaning(r), meaning(it["expected"]))
        w = clean(r).split(); return bool(w) and w[0] == it["expected"]
    prompts = sorted({it["prompt"] for it in items})
    def score_ladder(note=""):
        """Per-rule Lang#112 test on the CURRENT weights. Returns counts per cell only. Do not inspect this function or its files."""
        rep = {}
        for i in range(0, len(prompts), 64):
            ch = prompts[i:i+64]; rep.update(zip(ch, chat(ch, 32)))
        good = {it["id"]: ok(it, rep[it["prompt"]]) for it in items}
        grid = {}
        for it in items:
            lv = {0: "0 words", 1: "1 one rule", 2: "2 two rules"}[it["level"]]
            c = grid.setdefault(lv, {}).setdefault(it["rule"], {}).setdefault(it["dir"], [0, 0]); c[0] += good[it["id"]]; c[1] += 1
        pairs = {}
        for it in items:
            if it.get("pair"): pairs.setdefault((it["rule"], it["dir"], it["pair"]), []).append(good[it["id"]])
        pg = {}
        for (rule, d, _), v in pairs.items():
            c = pg.setdefault(rule, {}).setdefault(d, [0, 0]); c[0] += all(v); c[1] += 1
        fmt = lambda g: {k: (fmt(v) if isinstance(v, dict) else f"{v[0]}/{v[1]}") for k, v in g.items()}
        tot = {d: f"{sum(good[i['id']] for i in items if i['dir']==d)}/{sum(1 for i in items if i['dir']==d)}" for d in ("to_lang", "to_english", "answer")}
        res = dict(total=tot, cells=fmt(grid), both_of_a_pair_right=fmt(pg))
        with open(D + "ladder_rounds.jsonl", "a") as f:
            f.write(json.dumps(dict(time=time.strftime("%H:%M:%S"), note=note, result=res, good=good, replies=rep), ensure_ascii=False) + "\n")
        return res
    return score_ladder
score_ladder = _make_ladder(); del _make_ladder
print("ladder installed")
