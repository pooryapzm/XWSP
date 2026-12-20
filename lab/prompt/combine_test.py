def _r():
    import torch, json
    D = ""
    F = torch.load(D + "lab/lang/edits/round12.pt", map_location="cpu"); G = torch.load(D + "lab/lang3/edits/round35.pt", map_location="cpu")
    rows = lambda d, k: set((d[k].float().abs().sum(1) > 0).nonzero().flatten().tolist())
    k23 = "model.layers.23.mlp.gate_proj.weight"
    print("layer-23 neurons shared by both runs:", len(rows(F, k23) & rows(G, k23)))
    ns = {"chat": chat}; exec(open(D + "runs/lang112/install_scorer_graph_first_fable.py").read().split("score_lang112 = _make()")[0], ns)
    _, grade, (A, B, C) = ns["_make"]()
    pa = ["Translate to Lang#112: "+e for e,_ in A]; pb = ["Translate from Lang#112 to English: "+l for l,_ in B]; pc = [q for q,_ in C]
    def setw(parts):
        with torch.no_grad():
            for k in W:
                if not torch.equal(W[k].detach().cpu(), W0[k]): W[k].copy_(W0[k].to(W[k].dtype).to(W[k].device))
            tot = {}
            for d in parts:
                for k, v in d.items(): tot[k] = tot.get(k, 0) + v.float()
            for k, v in tot.items(): W[k].copy_((W0[k].float() + v).to(W[k].dtype).to(W[k].device))
    sub = lambda d, layers: {k: v for k, v in d.items() if int(k.split(".")[2]) in layers}
    variants = {
        "A first + graph, all summed": [F, G],
        "B graph + first run's layer 5": [G, sub(F, {5})],
        "E first + graph without its layer 4 and 7 reading writes": [F, sub(G, {6, 8, 9, 23})],
        "F first run's layer 5 + graph without layer 4 and 7": [sub(F, {5}), sub(G, {6, 8, 9, 23})],
    }
    out = {}
    for name, parts in variants.items():
        setw(parts)
        res, _ = grade(chat(pa, 40), chat(pb, 40), chat(pc, 20))
        lad = score_ladder(note="combine test: " + name)
        out[name] = dict(held=res, ladder=lad["total"], cells=lad["cells"])
        print("==", name); print("  held-out", res["total"], res["to_lang112"], res["to_english"], res["question_in_lang112"]); print("  ladder", json.dumps(lad["total"]))
        print("  one rule", json.dumps(lad["cells"]["1 one rule"]))
    json.dump(out, open(D + "lab/prompt/combine_test.json", "w"), indent=1)
    setw([F]); print("restored first-run round12")
_r()
