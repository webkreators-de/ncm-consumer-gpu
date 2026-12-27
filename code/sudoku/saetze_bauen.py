"""Baut die S1-Saetze F (frisch, 40/35/30 Vorgaben) und X (ausserhalb der Verteilung, 25/20).
Nur CPU. Schreibt JSONL (eine Zeile je Raetsel: puzzle/solution als 81-Zeichen-String, 0 = leer)
und eine md5-Liste. Aufruf: python -I saetze_bauen.py <zielordner> <seed> [x23]
Published run: seed 2026120201 for F and X_25; X_20 was not reachable, so X_23 was built with
`python -I saetze_bauen.py <dir> 2026120223 x23` (md5 54de7aca2681a8ffde5b5461857af497).
"""
import json, os, random, sys, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loeser_referenz import volles_gitter, loese


def raetsel_versuch(rng, vorgaben, max_versuche=400):
    """Wie loeser_referenz.raetsel, aber mit Versuchsgrenze (fuer 20 Vorgaben noetig)."""
    for _ in range(max_versuche):
        voll = volles_gitter(rng)
        g = list(voll)
        felder = list(range(81))
        rng.shuffle(felder)
        for i in felder:
            if sum(1 for x in g if x) <= vorgaben:
                break
            alt = g[i]
            g[i] = 0
            if loese(g, 2)[0] != 1:
                g[i] = alt
        if sum(1 for x in g if x) == vorgaben:
            return g, voll
    return None


def main():
    ziel, seed = sys.argv[1], int(sys.argv[2])
    os.makedirs(ziel, exist_ok=True)
    rng = random.Random(seed)
    plan = [("F_leicht", 40, 200), ("F_mittel", 35, 200), ("F_schwer", 30, 200),
            ("X_25", 25, 200), ("X_20", 20, 200)]
    if len(sys.argv) > 3 and sys.argv[3] == "x23":
        plan = [("X_23", 23, 200)]
    md5 = {}
    for name, vorg, n in plan:
        t = time.time()
        zeilen = []
        fehl = 0
        while len(zeilen) < n:
            r = raetsel_versuch(rng, vorg)
            if r is None:
                fehl += 1
                if fehl > 3:
                    break
                continue
            p, v = r
            zeilen.append(json.dumps({"id": f"{name}_{len(zeilen):03d}", "vorgaben": vorg,
                                      "puzzle": "".join(map(str, p)), "solution": "".join(map(str, v))}))
        pfad = os.path.join(ziel, name + ".jsonl")
        with open(pfad, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(zeilen) + "\n")
        md5[name] = hashlib.md5(open(pfad, "rb").read()).hexdigest()
        print(name, len(zeilen), "Raetsel", round(time.time() - t, 1), "s", md5[name], flush=True)
    with open(os.path.join(ziel, "MD5.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"seed {seed}\n" + "".join(f"{k} {v}\n" for k, v in md5.items()))


if __name__ == "__main__":
    main()
