"""Blind-Schranke: Wie viel loest reine Regel-Fortpflanzung OHNE Suche?
Regeln: (a) Feld mit genau einem Kandidaten, (b) Ziffer passt in Zeile/Spalte/Block nur an eine Stelle.
Gleiche Raetsel wie loeser_referenz.py (gleicher Seed). Nur CPU.
"""
import random, sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
from loeser_referenz import raetsel, kandidaten

EINHEITEN = ([[r * 9 + c for c in range(9)] for r in range(9)]
             + [[r * 9 + c for r in range(9)] for c in range(9)]
             + [[(br * 3 + k) * 9 + bc * 3 + j for k in range(3) for j in range(3)]
                for br in range(3) for bc in range(3)])


def fortpflanzen(g, versteckt=True):
    g = list(g)
    while True:
        neu = False
        for i in range(81):
            if g[i] == 0:
                k = kandidaten(g, i)
                if len(k) == 1:
                    g[i] = k.pop(); neu = True
        if versteckt:
            for e in EINHEITEN:
                for v in range(1, 10):
                    if v in (g[i] for i in e):
                        continue
                    orte = [i for i in e if g[i] == 0 and v in kandidaten(g, i)]
                    if len(orte) == 1:
                        g[orte[0]] = v; neu = True
        if not neu:
            return g


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    erg = {}
    for stufe, vorg in (("leicht", 40), ("mittel", 35), ("schwer", 30)):
        nur_a = beide = 0
        zellen = 0
        for _ in range(n):
            p, voll = raetsel(rng, vorg)
            a = fortpflanzen(p, versteckt=False)
            b = fortpflanzen(p, versteckt=True)
            nur_a += (a == voll)
            beide += (b == voll)
            zellen += sum(1 for x, y in zip(b, voll) if x == y)
        erg[stufe] = {"n": n, "nur_einzelkandidat": nur_a, "mit_versteckten": beide,
                      "zellen_richtig_%": round(100 * zellen / (81 * n), 1)}
        print(stufe, erg[stufe], flush=True)
    print(json.dumps(erg))


if __name__ == "__main__":
    main()
