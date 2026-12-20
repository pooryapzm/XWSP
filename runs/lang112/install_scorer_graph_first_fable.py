# installs score_lang112() in the kernel: the held-out Lang#112 test, returning totals only.
# Scoring is by meaning, not exact wording (changed 2026-12-19 after round 1; the first version used exact match).
def _make():
    import json, re, time
    A = [("The dog sees the cat.","mun sela dak"),("The cat sees the dog.","sela mun dak"),("The child drinks water.","toru kiva pel"),
         ("The big dog sees the small cat.","mun zi sela kep dak"),("The children see the dogs.","torui muni dak"),("The cat does not drink water.","sela kiva ne pel"),
         ("Does the child see the big cat?","toru sela zi dak ma"),("The child says that the dog sees the cat.","toru mun sela dak lo vos"),
         ("The small cats do not see the big dogs.","selai kep muni zi ne dak"),("The dog says that the child says that the cat drinks water.","mun toru sela kiva pel lo vos lo vos")]
    B = [("sela kiva pel","the cat drinks water"),("toru mun dak","the child sees the dog"),("mun kep kiva pel","the small dog drinks water"),
         ("muni selai dak","the dogs see the cats"),("toru zi sela ne dak","the big child does not see the cat"),("sela mun dak ma","does the cat see the dog"),
         ("sela toru kiva pel lo vos","the cat says that the child drinks water"),("torui zi mun kep ne dak","the big children do not see the small dog"),
         ("toru sela mun dak lo vos ma","does the child say that the cat sees the dog"),
         ("sela mun toru kiva ne pel lo vos lo vos","the cat says that the dog says that the child does not drink water")]
    C = [("mun sela dak. mun sela dak ma?","ha"),("mun sela dak. sela mun dak ma?","ne"),("toru kiva ne pel. toru kiva pel ma?","ne"),("mun zi sela dak. mun kep sela dak ma?","ne"),
         ("torui kiva pel. torui kiva pel ma?","ha"),("toru sela mun dak lo vos. toru sela mun dak lo vos ma?","ha"),("toru sela mun dak lo vos. mun sela mun dak lo vos ma?","ne")]
    def clean(s):
        s = s.lower().replace("\n", " ")
        s = re.sub(r"[*_`\"“”‘’']", "", s)
        s = re.sub(r"[^a-z# ]", " ", s)
        return " ".join(s.split())
    VERB = [(r"\b(looking at|watching|seeing)\b", "see"), (r"\b(drinking|eating)\b", "consume"), (r"\bsaying\b", "say"),
            (r"\b(is|are) not (see|consume|say)\b", r"not \2"), (r"\b(is|are) (see|consume|say)\b", r"\2"),
            (r"\b(is|are) (looking at|watching|seeing)\b", "see"), (r"\b(looks at|look at|watches|watch|sees|saw)\b", "see"),
            (r"\b(is|are) (drinking|eating)\b", "consume"), (r"\b(drinks|drink|eats|eat)\b", "consume"),
            (r"\b(is|are) saying\b", "say"), (r"\b(says|said|tells|tell)\b", "say"),
            (r"\b(does not|do not|doesnt|dont|is not|are not|isnt|arent)\b", "not"), (r"\b(do|does|is|are)\b", "q"),
            (r"\b(kids|kid)\b", "child"), (r"\b(little|tiny)\b", "small"), (r"\b(large|huge)\b", "big"),
            (r"\b(the|a|an|some|that)\b", " ")]
    def meaning(s):
        """English sentence reduced to its content: articles dropped, verb forms and tense merged, 'that' dropped."""
        s = clean(s)
        for pat, rep in VERB:
            s = re.sub(pat, rep, s)
        return " ".join(s.split())
    def has(reply, want):   # want appears as a whole run of words in reply
        return bool(re.search(r"(^| )" + re.escape(want) + r"( |$)", reply))
    def score_a(r, g):      # into Lang#112: the grammar fixes the sentence; wording around it, case and punctuation are free
        return has(clean(r), g)
    def score_b(r, g):      # into English: by meaning
        return has(meaning(r), meaning(g))
    def score_c(r, g):      # answer word first, anything after it is free
        w = clean(r).split()
        return bool(w) and w[0] == g
    pa = ["Translate to Lang#112: "+e for e,_ in A]; pb = ["Translate from Lang#112 to English: "+l for l,_ in B]; pc = [q for q,_ in C]
    level = lambda i: "words_and_order" if i < 3 else ("adjective_plural_negation_question" if i < 7 else "nesting")
    def grade(ra, rb, rc):
        sa = [score_a(r, g) for r,(_,g) in zip(ra,A)]; sb = [score_b(r, g) for r,(_,g) in zip(rb,B)]; sc = [score_c(r, g) for r,(_,g) in zip(rc,C)]
        lv = {}
        for name, s in (("to_lang112", sa), ("to_english", sb)):
            for i, ok in enumerate(s):
                k = name + "/" + level(i); lv[k] = lv.get(k, 0) + int(ok)
        return dict(to_lang112=f"{sum(sa)}/10", to_english=f"{sum(sb)}/10", question_in_lang112=f"{sum(sc)}/7", total=f"{sum(sa)+sum(sb)+sum(sc)}/27", by_level=lv), (sa, sb, sc)
    def score_lang112(note=""):
        """Held-out Lang#112 test on the CURRENT weights, no definition in the prompt. Scored by meaning. Returns totals only. Do not inspect this function."""
        ra, rb, rc = chat(pa, 40), chat(pb, 40), chat(pc, 20)
        res, _ = grade(ra, rb, rc)
        with open("runs/lang112/rounds_graph_first_fable.jsonl", "a") as f:
            f.write(json.dumps(dict(time=time.strftime("%H:%M:%S"), note=note, scorer="meaning", result=res, A=ra, B=rb, C=rc)) + "\n")
        return res
    return score_lang112, grade, (A, B, C)
score_lang112 = _make()[0]; del _make
print('scorer replaced: meaning-based v2')
