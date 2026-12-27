"""Render PAPER.md to paper.pdf (python-markdown + a headless Chromium-based browser).
Usage: python build_pdf.py [path-to-chrome-or-edge]"""
import os, sys, subprocess, markdown

HERE = os.path.dirname(os.path.abspath(__file__))
CSS = """
@page { size: A4; margin: 18mm 17mm; }
body { font-family: 'Georgia', 'Times New Roman', serif; font-size: 10.3pt; line-height: 1.42; color: #111; }
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 6pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 6pt 0 8pt; font-size: 8.6pt; width: 100%; page-break-inside: avoid; }
th, td { border-bottom: 0.4pt solid #bbb; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { border-bottom: 0.9pt solid #444; }
img { display: block; max-width: 62%; margin: 6pt auto 2pt; page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 8.8pt; }
hr { border: 0; border-top: 0.6pt solid #999; margin: 8pt 0; }
em { color: #333; }
"""

md = open(os.path.join(HERE, "PAPER.md"), encoding="utf-8").read()
# python-markdown is stricter than GitHub: lists need a blank line before them, nested lists 4 spaces,
# and a hard line break needs two trailing spaces.
import re
lines, prev = [], ""
for ln in md.split("\n"):
    m = re.match(r"^( *)([-*]|\d+\.) ", ln)
    if m:
        ln = " " * (len(m.group(1)) * 2) + ln.lstrip(" ")
        if prev.strip() and not re.match(r"^ *([-*]|\d+\.) ", prev):
            lines.append("")
    lines.append(ln); prev = ln
md = "\n".join(lines).replace("27 December 2026\n", "27 December 2026  \n")
body = markdown.markdown(md, extensions=["tables"])
html = f"<!doctype html><html><head><meta charset='utf-8'><title>NCM on a consumer GPU</title><style>{CSS}</style></head><body>{body}</body></html>"
out_html = os.path.join(HERE, "paper.html")
open(out_html, "w", encoding="utf-8").write(html)

browser = sys.argv[1] if len(sys.argv) > 1 else r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
pdf = os.path.join(HERE, "paper.pdf")
subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", "file:///" + out_html.replace(os.sep, "/")], check=True, timeout=120)
os.remove(out_html)
print("written", pdf, os.path.getsize(pdf), "bytes")
