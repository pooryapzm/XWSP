# Does a first-order "ripple" number flag the collision we measured?
# Edit A = first run's layer-5 MLP edit. Edit B = the graph-first run's 35 rebuilt neurons at layer 23.
# Known: adding A to the graph-first model took writing from 62/71 to 0/71.
# No autograd: the ripple J*d is measured by injecting a small multiple of d and dividing (finite difference).
def _run():
    import torch, random, json
    R = ""
    A = {k: v.float() for k, v in torch.load(R + "lab/lang/edits/round12.pt", map_location="cpu").items() if ".layers.5." in k}
    G = torch.load(R + "lab/lang3/edits/round35.pt", map_location="cpu")
    kg = "model.layers.23.mlp.gate_proj.weight"
    rows = (G[kg].float().abs().sum(1) > 0).nonzero().flatten().to(W[kg].device)
    L = model.model.layers
    # --- writing prompts the graph-first model gets right
    N = {"mun": ("dog", "dogs"), "sela": ("cat", "cats"), "toru": ("child", "children")}; ADJ = {"zi": "big", "kep": "small"}
    rng = random.Random(5); items = []
    for _ in range(140):
        s, o = rng.sample(list(N), 2); sp, op = rng.random() < .3, rng.random() < .3; sa = rng.choice([None, None, "zi", "kep"]); neg = rng.random() < .3; q = rng.random() < .25
        water = rng.random() < .3
        npl = lambda n, p, a: n + ("i" if p else "") + (" " + a if a else ""); npe = lambda n, p, a: "the " + (ADJ[a] + " " if a else "") + N[n][p]
        vb = ("drink" if water else "see"); v3 = vb + "s"
        obj_l, obj_e = ("kiva", "water") if water else (npl(o, op, None), npe(o, op, None))
        lang = f"{npl(s, sp, sa)} {obj_l}{' ne' if neg else ''} {'pel' if water else 'dak'}{' ma' if q else ''}"
        if q: eng = ("Do " if sp else "Does ") + npe(s, sp, sa) + (" not " if neg else " ") + vb + " " + obj_e + "?"
        else:
            b = npe(s, sp, sa) + " " + ((("do not " if sp else "does not ") + vb) if neg else (vb if sp else v3)) + " " + obj_e + "."; eng = b[0].upper() + b[1:]
        items.append(("Translate to Lang#112: " + eng, lang))
    items = list(dict(items).items())[:96]
    reps = chat([p for p, _ in items[:48]], 24) + chat([p for p, _ in items[48:]], 24)
    good = [(p, l) for (p, l), r in zip(items, reps) if r.strip().lower().rstrip(".?") == l][:48]
    print("writing prompts the graph-first model gets right:", len(good), "of", len(items))
    texts = [template(p) + l for p, l in good]
    x = tok(texts, return_tensors="pt", padding=True).to(W[kg].device); T = x.input_ids.shape[1]
    mask = torch.zeros_like(x.input_ids, dtype=torch.bool)
    for i, (p, l) in enumerate(good):
        n = int(x.attention_mask[i].sum()); pl = len(tok(template(p)).input_ids); mask[i, T - n + pl - 1:T - 1] = True   # positions that predict a reply token
    tgt = x.input_ids[:, 1:]; m2 = mask[:, :-1]
    def forward(add=None):
        cap = {}
        h1 = L[5].mlp.register_forward_hook(lambda m, a, out: (cap.__setitem__("o5", out.detach().clone()), out + add if add is not None else None)[1])
        h2 = L[23].mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("h23", a[0].detach().clone()))
        try: logits = model(**x).logits
        finally: h1.remove(); h2.remove()
        cap["acc"] = (logits[:, :-1].argmax(-1) == tgt)[m2].float().mean().item()
        return cap
    Wg, Wu = W[kg][rows].float(), W["model.layers.23.mlp.up_proj.weight"][rows].float()
    act = lambda h: torch.nn.functional.silu(h.float() @ Wg.T) * (h.float() @ Wu.T)
    base = forward(); a0 = act(base["h23"])[mask]; rms = lambda t: t.pow(2).mean().sqrt().item()
    print(f"baseline: token accuracy {base['acc']:.3f}; the 35 layer-23 neurons' activation RMS {rms(a0):.3f}")
    # read space of B: how much of a stream change at layer 23 falls on what the 35 neurons read
    Q = torch.linalg.qr(torch.cat([Wg, Wu]).T.cpu())[0].to(Wg.device); chance = Q.shape[1] / Q.shape[0]
    def with_A(alpha):
        saved = {k: W[k].detach().clone() for k in A}
        for k in A: W[k].add_((alpha * A[k]).to(W[k].dtype).to(W[k].device))
        try: return forward()
        finally:
            for k in A: W[k].copy_(saved[k])
    def report(name, d_o, true):
        eps = 0.05; lin = forward(add=eps * d_o); dh_pred = (lin["h23"] - base["h23"]) / eps; dh_true = true["h23"] - base["h23"]
        da_true = act(true["h23"])[mask] - a0; da_pred = act(base["h23"] + dh_pred)[mask] - a0
        dp, dt = dh_pred[mask].float(), dh_true[mask].float()
        out = dict(size_of_write_at_layer5=round(rms(d_o[mask].float()) / rms(base["o5"][mask].float()), 3),
                   interaction_predicted=round(rms(da_pred) / rms(a0), 3), interaction_measured=round(rms(da_true) / rms(a0), 3),
                   predicted_vs_measured_corr=round(torch.corrcoef(torch.stack([da_pred.flatten(), da_true.flatten()]))[0, 1].item(), 3),
                   ripple_cosine_pred_vs_true=round(torch.nn.functional.cosine_similarity(dp, dt, dim=-1).mean().item(), 3),
                   share_of_ripple_on_what_B_reads=round(((dt @ Q).pow(2).sum() / dt.pow(2).sum()).item(), 3), chance=round(chance, 3),
                   token_accuracy_after=round(true["acc"], 3))
        print(name, json.dumps(out)); return out
    res = {}
    full = with_A(1.0); dA = full["o5"] - base["o5"]
    for alpha in (0.25, 0.5, 1.0):
        t = with_A(alpha); res[f"A x{alpha}"] = report(f"first run's layer-5 edit x{alpha}:", t["o5"] - base["o5"], t)
    g = torch.Generator().manual_seed(0)
    for s in range(3):
        r = torch.randn(dA.shape, generator=g).to(dA.device).to(dA.dtype); r = r / r.norm(dim=-1, keepdim=True) * dA.norm(dim=-1, keepdim=True)
        res[f"random {s}"] = report(f"random write of the same size #{s}:", r, forward(add=r))
    json.dump(res, open(R + "lab/ripple/interaction_test.json", "w"), indent=1)
_run()
