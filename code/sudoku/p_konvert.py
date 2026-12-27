"""Paper-Testbretter (puzzles/solutions.pickle, Token-IDs) -> JSONL mit 81-Zeichen-Strings (0 = leer).
Token: 0 leer, 1-9 Ziffern, 10 '|', 11 BOS. Aufruf: python3 p_konvert.py <data/sudoku> <zielordner>
"""
import json, os, pickle, sys

quelle, ziel = sys.argv[1], sys.argv[2]
for st, name in (("easy", "P_leicht"), ("medium", "P_mittel"), ("hard", "P_schwer")):
    p = pickle.load(open(os.path.join(quelle, st, "puzzles.pickle"), "rb"))
    s = pickle.load(open(os.path.join(quelle, st, "solutions.pickle"), "rb"))
    z = []
    for k, (a, b) in enumerate(zip(p, s)):
        pa = "".join(str(t) for t in a if t <= 9)
        sb = "".join(str(t) for t in b if t <= 9)
        assert len(pa) == 81 and len(sb) == 81 and "0" not in sb
        z.append(json.dumps({"id": f"{name}_{k:04d}", "vorgaben": sum(c != "0" for c in pa), "puzzle": pa, "solution": sb}))
    open(os.path.join(ziel, name + ".jsonl"), "w").write("\n".join(z) + "\n")
    print(name, len(z))
