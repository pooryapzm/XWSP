def _mk():
    import json, re
    D = "runs/lang112/"
    src = open(D + "install_scorer_graph_first_fable.py").read()
    ns = {"chat": chat}
    exec(src.split("score_lang112 = _make()")[0], ns)
    _, _, (A, B, C) = ns["_make"]()
    cl = lambda s: " ".join(re.sub(r"[^a-z# ]", " ", s.lower()).split())
    S = set()
    for a, b in A + B: S.add(cl(a)); S.add(cl(b))
    for q, _ in C: S.add(cl(q)); [S.add(cl(p)) for p in q.split(".")]
    for it in json.load(open(D + "ladder.json")):
        p = it["prompt"].split(": ", 1)[-1]; S.add(cl(p)); S.add(cl(it["expected"])); [S.add(cl(x)) for x in p.split(".")]
    S.discard(""); S -= {"ha", "ne"}
    def in_tests(text):
        """True if this sentence (English or Lang#112, or a 'S. S ma?' pair) is a test item. Use it to keep test items out of prompt examples and dev sets."""
        t = cl(text); return t in S or any(cl(x) in S for x in text.split(".") if cl(x))
    return in_tests, len(S)
in_tests, _n = _mk(); del _mk
print("in_tests installed", _n, in_tests("mun sela dak"), in_tests("The dog sees the cat."), in_tests("kiva zi toru dak"))
