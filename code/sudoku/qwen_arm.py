"""S1 Arme S3 (qwen ohne Werkzeug) und S4 (qwen mit Loeser-Werkzeug) ueber einen Ollama-Endpunkt.
Nur Standardbibliothek. Aufruf:
  python3 qwen_arm.py --endpunkt http://127.0.0.1:11434 --modell qwen3:8b --satz F_schwer.jsonl
                      --n 100 --arm s3|s4 --denken 0|1 --aus ergebnis.jsonl
Schreibt je Raetsel eine Zeile (fortsetzbar: schon vorhandene ids werden uebersprungen).
"""
import argparse, json, os, re, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loeser_referenz import loese

PROMPT = """Solve this Sudoku. Empty cells are shown as 0.
Rules: every row, every column and every 3x3 box must contain each digit 1-9 exactly once. Keep all given digits.

{grid}

Give the complete solved grid as 9 lines of 9 digits inside <answer></answer> tags."""

TOOL = {"type": "function", "function": {
    "name": "solve_sudoku",
    "description": "Exact Sudoku solver. Returns the solved grid.",
    "parameters": {"type": "object", "properties": {
        "grid": {"type": "string", "description": "The puzzle as 81 digits, row by row, 0 for empty cells."}},
        "required": ["grid"]}}}


def raster(s):
    return "\n".join(" ".join(s[r * 9:r * 9 + 9]) for r in range(9))


def chat(endpunkt, modell, nachrichten, denken, werkzeuge=None, num_predict=4096):
    body = {"model": modell, "messages": nachrichten, "stream": False, "think": bool(denken),
            "options": {"temperature": 0, "num_ctx": 20480, "num_predict": num_predict, "seed": 1}}
    if werkzeuge:
        body["tools"] = werkzeuge
    req = urllib.request.Request(endpunkt + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def auslesen(text, puzzle):
    """Streng: Inhalt von <answer> (sonst ganzer Text), genau 81 Ziffern 1-9, Vorgaben unveraendert."""
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    teil = m[-1] if m else text
    ziffern = re.findall(r"[0-9]", teil)
    if not m:
        ziffern = ziffern[-81:]
    if len(ziffern) != 81:
        return None, "laenge"
    g = "".join(ziffern)
    if any(p != "0" and p != x for p, x in zip(puzzle, g)):
        return g, "vorgabe_veraendert"
    return g, "ok"


def gueltig(g):
    if not g or len(g) != 81 or "0" in g:
        return False
    rows = [g[i * 9:i * 9 + 9] for i in range(9)]
    cols = ["".join(r[j] for r in rows) for j in range(9)]
    boxes = ["".join(rows[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3))
             for br in (0, 3, 6) for bc in (0, 3, 6)]
    return all(sorted(x) == list("123456789") for x in rows + cols + boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpunkt", required=True)
    ap.add_argument("--modell", default="qwen3:8b")
    ap.add_argument("--satz", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--arm", choices=["s3", "s4"], required=True)
    ap.add_argument("--denken", type=int, default=0)
    ap.add_argument("--num_predict", type=int, default=4096)
    ap.add_argument("--aus", required=True)
    a = ap.parse_args()

    raetsel = [json.loads(z) for z in open(a.satz, encoding="utf-8") if z.strip()][:a.n]
    fertig = set()
    if os.path.exists(a.aus):
        fertig = {json.loads(z)["id"] for z in open(a.aus, encoding="utf-8") if z.strip()}
    out = open(a.aus, "a", encoding="utf-8")
    for k, r in enumerate(raetsel):
        if r["id"] in fertig:
            continue
        p = r["puzzle"]
        msgs = [{"role": "user", "content": PROMPT.format(grid=raster(p))}]
        t = time.time()
        info = {"werkzeug_aufrufe": 0, "werkzeug_raster_richtig": None}
        if a.arm == "s3":
            antw = chat(a.endpunkt, a.modell, msgs, a.denken, num_predict=a.num_predict)
            text = antw["message"].get("content", "")
        else:
            antw = chat(a.endpunkt, a.modell, msgs, a.denken, [TOOL], a.num_predict)
            for runde in range(3):
                calls = antw["message"].get("tool_calls") or []
                if not calls:
                    break
                msgs.append(antw["message"])
                for c in calls:
                    info["werkzeug_aufrufe"] += 1
                    arg = c["function"].get("arguments", {}) or {}
                    gitter = re.sub(r"[^0-9]", "", str(arg.get("grid", "")).replace(".", "0"))
                    info["werkzeug_raster_richtig"] = (gitter == p)
                    if len(gitter) == 81:
                        anz, lsg = loese([int(x) for x in gitter], 2)
                        erg = raster("".join(map(str, lsg))) if anz >= 1 else "No solution."
                    else:
                        erg = "Error: grid must have exactly 81 digits."
                    msgs.append({"role": "tool", "content": erg})
                antw = chat(a.endpunkt, a.modell, msgs, a.denken, [TOOL], a.num_predict)
            text = antw["message"].get("content", "")
        g, status = auslesen(text, p)
        zeile = {"id": r["id"], "arm": a.arm, "denken": a.denken, "status": status,
                 "geloest": g == r["solution"], "gueltig": gueltig(g),
                 "zellen_richtig": (sum(x == y for x, y in zip(g, r["solution"])) / 81) if g else 0.0,
                 "sekunden": round(time.time() - t, 1),
                 "eval_count": antw.get("eval_count"), "done_reason": antw.get("done_reason"),
                 **info, "antwort_ende": text[-400:]}
        out.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{k + 1}/{len(raetsel)} {r['id']} {status} geloest={zeile['geloest']} {zeile['sekunden']}s", flush=True)


if __name__ == "__main__":
    main()
