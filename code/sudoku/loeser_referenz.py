"""Referenz: klassischer Sudoku-Loeser (Backtracking + MRV) auf Raetseln wie im NCM-Paper.
Nur CPU. Erzeugt Raetsel mit 40/35/30 Vorgaben und eindeutiger Loesung, loest sie, misst Zeit.
Aufruf: python -I loeser_referenz.py [n_je_stufe] [seed]
"""
import random, sys, time, json

ALLE = set(range(1, 10))


def kandidaten(g, i):
    r, c = divmod(i, 9)
    b = (r // 3) * 27 + (c // 3) * 3
    belegt = set(g[r * 9:r * 9 + 9]) | set(g[c::9]) | {g[b + k * 9 + j] for k in range(3) for j in range(3)}
    return ALLE - belegt


def loese(g, grenze=2):
    """Zaehlt Loesungen bis 'grenze'; gibt (anzahl, erste_loesung) zurueck."""
    g = list(g)
    loesungen = []

    def rek():
        best, bk = -1, None
        for i in range(81):
            if g[i] == 0:
                k = kandidaten(g, i)
                if not k:
                    return
                if bk is None or len(k) < len(bk):
                    best, bk = i, k
                    if len(k) == 1:
                        break
        if best == -1:
            loesungen.append(list(g))
            return
        for v in bk:
            g[best] = v
            rek()
            if len(loesungen) >= grenze:
                g[best] = 0
                return
        g[best] = 0

    rek()
    return len(loesungen), (loesungen[0] if loesungen else None)


def volles_gitter(rng):
    g = [0] * 81

    def rek(i):
        if i == 81:
            return True
        if g[i]:
            return rek(i + 1)
        k = list(kandidaten(g, i))
        rng.shuffle(k)
        for v in k:
            g[i] = v
            if rek(i + 1):
                return True
        g[i] = 0
        return False

    rek(0)
    return g


def raetsel(rng, vorgaben):
    while True:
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


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261130
    rng = random.Random(seed)
    erg = {}
    for stufe, vorg in (("leicht", 40), ("mittel", 35), ("schwer", 30)):
        zeiten, richtig = [], 0
        for _ in range(n):
            p, voll = raetsel(rng, vorg)
            t = time.perf_counter()
            anz, lsg = loese(p, 1)
            zeiten.append(time.perf_counter() - t)
            richtig += (lsg == voll)
        zeiten.sort()
        erg[stufe] = {"vorgaben": vorg, "n": n, "geloest": richtig,
                      "median_ms": round(zeiten[n // 2] * 1000, 2),
                      "max_ms": round(zeiten[-1] * 1000, 2)}
        print(stufe, erg[stufe], flush=True)
    print(json.dumps(erg))


if __name__ == "__main__":
    main()
