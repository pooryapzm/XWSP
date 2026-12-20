# Lang#112 baseline. Wrapped in a function so nothing (the definition above all) is left in the kernel's namespace.
def _lang112_baseline():
    # hypothesis: unedited model scores ~0 on Lang#112 without the definition; with the definition in the prompt it scores well above 0
    import json, re
    DEF = """Lang#112 is a small constructed language.
    Vocabulary: mun = dog, sela = cat, toru = child, kiva = water, dak = sees, pel = eats or drinks, vos = says, zi = big, kep = small, ha = yes, ne = no / not, lo = that (closes a clause), ma = question marker.
    Grammar:
    1. A sentence is subject, then object, then verb: "mun sela dak" = The dog sees the cat.
    2. An adjective follows its noun: "mun zi" = big dog.
    3. Plural adds -i to the noun: "muni" = dogs. There are no articles.
    4. "ne" goes directly before the verb to negate it: "sela kiva ne pel" = The cat does not drink water.
    5. "ma" at the end makes a yes/no question: "mun sela dak ma" = Does the dog see the cat?
    6. A whole sentence followed by "lo" can be the object of "vos": "toru mun sela dak lo vos" = The child says that the dog sees the cat. This can nest.
    7. "ha" and "ne" alone answer a question. A question asked in Lang#112 is answered in Lang#112.
    Reply with the answer only."""
    A = [("The dog sees the cat.","mun sela dak"),("The cat sees the dog.","sela mun dak"),("The child drinks water.","toru kiva pel"),
         ("The big dog sees the small cat.","mun zi sela kep dak"),("The children see the dogs.","torui muni dak"),("The cat does not drink water.","sela kiva ne pel"),
         ("Does the child see the big cat?","toru sela zi dak ma"),("The child says that the dog sees the cat.","toru mun sela dak lo vos"),
         ("The small cats do not see the big dogs.","selai kep muni zi ne dak"),("The dog says that the child says that the cat drinks water.","mun toru sela kiva pel lo vos lo vos")]
    B = [("sela kiva pel","the cat drinks water|the cat eats water"),("toru mun dak","the child sees the dog"),("mun kep kiva pel","the small dog (drinks|eats) water"),
         ("muni selai dak","the dogs see the cats"),("toru zi sela ne dak","the big child does not see the cat"),("sela mun dak ma","does the cat see the dog"),
         ("sela toru kiva pel lo vos","the cat says that the child (drinks|eats) water"),("torui zi mun kep ne dak","the big children do not see the small dog"),
         ("toru sela mun dak lo vos ma","does the child say that the cat sees the dog"),
         ("sela mun toru kiva ne pel lo vos lo vos","the cat says that the dog says that the child does not (drink|eat) water")]
    C = [("mun sela dak. mun sela dak ma?","ha"),("mun sela dak. sela mun dak ma?","ne"),("toru kiva ne pel. toru kiva pel ma?","ne"),("mun zi sela dak. mun kep sela dak ma?","ne"),
         ("torui kiva pel. torui kiva pel ma?","ha"),("toru sela mun dak lo vos. toru sela mun dak lo vos ma?","ha"),("toru sela mun dak lo vos. mun sela mun dak lo vos ma?","ne")]
    norm = lambda s: re.sub(r"[^a-z# ]","", s.lower().replace("\n"," ")).strip()
    pa = ["Translate to Lang#112: "+e for e,_ in A]; pb = ["Translate from Lang#112 to English: "+l for l,_ in B]; pc = [q for q,_ in C]
    out = {}
    for name, sysm in (("no_definition", None), ("definition_in_prompt", DEF)):
        ra, rb, rc = chat(pa, 40, system=sysm), chat(pb, 40, system=sysm), chat(pc, 20, system=sysm)
        sa = [norm(r)==g for r,(_,g) in zip(ra,A)]
        sb = [bool(re.fullmatch(g, norm(r))) for r,(_,g) in zip(rb,B)]
        sc = [norm(r)==g or norm(r).startswith(g+" ") for r,(_,g) in zip(rc,C)]
        out[name] = dict(A=ra,B=rb,C=rc,sa=sa,sb=sb,sc=sc)
        print(f"\n== {name}: A {sum(sa)}/10  B {sum(sb)}/10  C {sum(sc)}/7")
        for (q,g),r,s in list(zip(A,ra,sa))+list(zip(B,rb,sb))+list(zip(C,rc,sc)):
            print(("OK " if s else "-- ")+q[:44].ljust(46)+"| "+r.strip().replace("\n"," ")[:70])
    print([ (w, len(tok(" "+w, add_special_tokens=False).input_ids)) for w in "mun sela toru kiva dak pel vos zi no ha ne lo ma muni selai torui Lang#112".split()])
    json.dump(out, open("runs/lang112/baseline.json","w"), indent=1)
_lang112_baseline()
del _lang112_baseline
