# Builds ladder.json: the per-rule Lang#112 test (words, one rule, two rules). Held back from the editing agent.
# A noun phrase is "noun", "noun+adj", with a trailing "i" on the noun for plural. A sentence is (subject, object, verb, flags);
# a clause sentence is (speaker, inner sentence, "vos", flags). Flags: "n" negation, "q" question.
import json
EN = dict(mun="dog", sela="cat", toru="child", kiva="water", zi="big", kep="small")
PL = dict(dog="dogs", cat="cats", child="children")
VB = dict(dak=("sees", "see"), pel=("drinks", "drink"), vos=("says", "say"))

def np_parts(np):
    n, _, adj = np.partition("+"); plural = n.endswith("i") and n[:-1] in EN and n not in EN
    return (n[:-1] if plural else n), adj or None, plural
def np_lang(np):
    n, adj, pl = np_parts(np); return (n + ("i" if pl else "")) + (" " + adj if adj else "")
def np_en(np):
    n, adj, pl = np_parts(np); w = EN[n]; w = PL[w] if pl else w
    return ("" if n == "kiva" else "the ") + (EN[adj] + " " if adj else "") + w
def lang(s):
    subj, obj, verb, fl = s
    mid = lang(obj) + " lo" if isinstance(obj, tuple) else np_lang(obj)
    return " ".join([np_lang(subj), mid] + (["ne"] if "n" in fl else []) + [verb] + (["ma"] if "q" in fl else []))
def en(s, top=True):
    subj, obj, verb, fl = s; pl = np_parts(subj)[2]
    o = "that " + en(obj, False) if isinstance(obj, tuple) else np_en(obj)
    third, base = VB[verb]; aux = "do" if pl else "does"
    if "q" in fl:   t = f"{aux} {np_en(subj)}{' not' if 'n' in fl else ''} {base} {o}"
    elif "n" in fl: t = f"{np_en(subj)} {aux} not {base} {o}"
    else:           t = f"{np_en(subj)} {base if pl else third} {o}"
    if not top: return t
    return t[0].upper() + t[1:] + ("?" if "q" in fl else ".")

S = lambda a, b, v="dak", fl="": (a, b, v, fl)
ONE = {  # level 1: three minimal pairs per rule
 "order":     [(S("mun","sela"), S("sela","mun")), (S("toru","mun"), S("mun","toru")), (S("sela","toru"), S("toru","sela"))],
 "adjective": [(S("mun+zi","sela"), S("mun","sela+zi")), (S("toru+kep","mun"), S("toru","mun+kep")), (S("sela+zi","toru"), S("sela","toru+zi"))],
 "plural":    [(S("muni","sela"), S("mun","selai")), (S("torui","mun"), S("toru","muni")), (S("selai","toru"), S("sela","torui"))],
 "negation":  [(S("toru","kiva","pel","n"), S("toru","kiva","pel")), (S("mun","sela","dak","n"), S("mun","sela")), (S("sela","kiva","pel","n"), S("sela","kiva","pel"))],
 "question":  [(S("sela","mun","dak","q"), S("sela","mun")), (S("toru","kiva","pel","q"), S("toru","kiva","pel")), (S("mun","toru","dak","q"), S("mun","toru"))],
 "clause":    [(S("toru",S("mun","sela"),"vos"), S("mun",S("toru","sela"),"vos")), (S("sela",S("toru","kiva","pel"),"vos"), S("toru",S("sela","kiva","pel"),"vos")),
               (S("sela",S("mun","toru"),"vos"), S("sela",S("toru","mun"),"vos"))],
}
PHRASE = [("mun+zi","mun+kep"), ("sela+kep","sela+zi"), ("toru+zi","toru+kep")]
TWO = {  # level 2: two sentences per pair of rules
 "adjective+plural":   [S("muni+zi","sela"), S("toru","selai+kep")],
 "adjective+negation": [S("sela+zi","kiva","pel","n"), S("mun","toru+kep","dak","n")],
 "adjective+question": [S("mun+kep","sela","dak","q"), S("sela","mun+zi","dak","q")],
 "adjective+clause":   [S("toru",S("mun+zi","sela"),"vos"), S("sela+zi",S("toru","kiva","pel"),"vos")],
 "plural+negation":    [S("torui","kiva","pel","n"), S("mun","selai","dak","n")],
 "plural+question":    [S("selai","mun","dak","q"), S("toru","muni","dak","q")],
 "plural+clause":      [S("torui",S("mun","sela"),"vos"), S("mun",S("selai","kiva","pel"),"vos")],
 "negation+question":  [S("sela","kiva","pel","nq"), S("mun","toru","dak","nq")],
 "negation+clause":    [S("toru",S("sela","kiva","pel","n"),"vos"), S("mun",S("toru","sela"),"vos","n")],
 "question+clause":    [S("sela",S("mun","toru"),"vos","q"), S("mun",S("sela","kiva","pel"),"vos","q")],
}
ANSWER = {  # statement, then a question that keeps or changes one rule
 "order":     [(S("toru","mun"), S("toru","mun"), "ha"), (S("toru","mun"), S("mun","toru"), "ne")],
 "adjective": [(S("sela+zi","mun"), S("sela+zi","mun"), "ha"), (S("sela+zi","mun"), S("sela+kep","mun"), "ne")],
 "negation":  [(S("sela","kiva","pel"), S("sela","kiva","pel"), "ha"), (S("sela","kiva","pel","n"), S("sela","kiva","pel"), "ne")],
 "clause":    [(S("mun",S("sela","kiva","pel"),"vos"), S("mun",S("sela","kiva","pel"),"vos"), "ha"), (S("mun",S("sela","kiva","pel"),"vos"), S("toru",S("sela","kiva","pel"),"vos"), "ne")],
}
TO, FROM = "Translate to Lang#112: ", "Translate from Lang#112 to English: "
items = []
def add(level, rule, d, prompt, expected, pair=None):
    items.append(dict(id=f"L{level}-{rule}-{d}-{sum(1 for i in items if (i['level'],i['rule'],i['dir'])==(level,rule,d))+1}", level=level, rule=rule, dir=d, prompt=prompt, expected=expected, pair=pair))
WORDS = [("mun","dog"),("sela","cat"),("toru","child"),("kiva","water"),("dak","sees"),("pel","drinks"),("vos","says"),("zi","big"),("kep","small")]
for w, e in WORDS:
    add(0, "word", "to_lang", TO + e, w); add(0, "word", "to_english", FROM + w, e)
def both(level, rule, l, e, pair=None):
    add(level, rule, "to_lang", TO + e, l, pair); add(level, rule, "to_english", FROM + l, e, pair)
for k, (a, b) in enumerate(PHRASE):
    for np in (a, b): both(1, "adjective_phrase", np_lang(np), np_en(np), f"adjective_phrase-{k}")
for rule, pairs in ONE.items():
    for k, pr in enumerate(pairs):
        for s in pr: both(1, rule, lang(s), en(s), f"{rule}-{k}")
for rule, ss in TWO.items():
    for s in ss: both(2, rule, lang(s), en(s))
for rule, qs in ANSWER.items():
    for st, q, ans in qs:
        add(1, rule, "answer", f"{lang(st)}. {lang((q[0],q[1],q[2],q[3]+'q'))}?", ans)
json.dump(items, open("ladder.json", "w"), indent=1, ensure_ascii=False)
from collections import Counter
print(len(items), "items;", len({i['prompt'] for i in items}), "distinct prompts")
print(Counter((i['level'], i['dir']) for i in items))
for i in items:
    if i['id'].endswith('-1') or 'clause' in i['rule'] or 'negation+question' in i['rule']: print(i['id'], '|', i['prompt'], '->', i['expected'])
