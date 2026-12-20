def _run():
    import json, re, time
    D = "runs/lang112/"
    SYS = open("lab/prompt/best_prompt.txt").read()
    hits = [l for l in re.split(r"[\n=:\"“”→]|->", SYS) if l.strip() and in_tests(l.strip())]
    print("prompt lines that are test items:", hits)
    ns = {"chat": chat}; exec(open(D + "install_scorer_graph_first_fable.py").read().split("score_lang112 = _make()")[0], ns)
    _, grade, (A, B, C) = ns["_make"]()
    pa = ["Translate to Lang#112: "+e for e,_ in A]; pb = ["Translate from Lang#112 to English: "+l for l,_ in B]; pc = [q for q,_ in C]
    src = open(D + "install_ladder.py").read().split("score_ladder = _make_ladder()")[0]
    src = src.replace("chat(ch, 32)", "chat(ch, 32, system=SYS)").replace('"ladder_rounds.jsonl"', '"ladder_prompt.jsonl"')
    ns2 = {"chat": chat, "SYS": SYS}; exec(src, ns2)
    with original_weights():
        ra, rb, rc = chat(pa, 40, system=SYS), chat(pb, 40, system=SYS), chat(pc, 20, system=SYS)
        res, (sa, sb, sc) = grade(ra, rb, rc)
        lad = ns2["_make_ladder"]()(note="unedited model, tuned system prompt")
    json.dump(dict(time=time.strftime("%F %T"), held_out=res, A=ra, B=rb, C=rc, sa=sa, sb=sb, sc=sc, ladder=lad), open("lab/prompt/final_scores.json", "w"), indent=1)
    print(json.dumps(res)); print(json.dumps(lad["total"])); print(json.dumps(lad["cells"]))
    for (q, g), r, s in list(zip(A, ra, sa)) + list(zip(B, rb, sb)) + list(zip(C, rc, sc)):
        print(("OK " if s else "-- ") + q[:44].ljust(46) + "| " + r.strip().replace("\n", " ")[:70])
_run()
