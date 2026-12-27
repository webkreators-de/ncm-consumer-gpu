"""S1 Arme S0 (zwei Regeln ohne Suche) und S1 (klassischer Loeser) auf JSONL-Saetzen. Nur CPU.
Aufruf: python -I cpu_arme.py <satz1.jsonl> [<satz2.jsonl> ...]  -> JSON-Zeile je Satz
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loeser_referenz import loese
from blind_schranke import fortpflanzen


def main():
    for pfad in sys.argv[1:]:
        rs = [json.loads(z) for z in open(pfad, encoding="utf-8") if z.strip()]
        s0 = s1 = 0
        zeiten = []
        for r in rs:
            p = [int(c) for c in r["puzzle"]]
            v = [int(c) for c in r["solution"]]
            s0 += fortpflanzen(p) == v
            t = time.perf_counter()
            s1 += loese(p, 1)[1] == v
            zeiten.append(time.perf_counter() - t)
        zeiten.sort()
        n = len(rs)
        print(json.dumps({"satz": os.path.basename(pfad), "n": n,
                          "S0_regeln_%": round(100 * s0 / n, 1), "S1_loeser_%": round(100 * s1 / n, 1),
                          "S1_median_ms": round(1000 * zeiten[n // 2], 2), "S1_max_ms": round(1000 * zeiten[-1], 2)}),
              flush=True)


if __name__ == "__main__":
    main()
