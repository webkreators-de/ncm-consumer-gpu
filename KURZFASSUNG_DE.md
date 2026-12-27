# Next-Concept Models auf einer Consumer-Grafikkarte – Kurzfassung

## Worum es geht
- Next-Concept Modeling (NCM, HazyResearch, 2026) erzeugt Text nicht Wort für Wort, sondern grob → fein.
- Wir haben NCM auf einer einzigen, geteilten RTX 3060 gemessen, mit vier Fragen:
  1. Wie schnell ist es?
  2. Wie gut schreibt es bei gleicher Rechenzeit, verglichen mit einem klassischen Modell, das Wort für Wort schreibt (AR)?
  3. Geht der NCM-Tokenizer auch ganz ohne Training?
  4. Hält das Sudoku-Ergebnis aus dem Paper einer Prüfung stand?
- Alle Vorhersagen standen vor den Messungen fest. Knapp die Hälfte davon traf zu (15 Treffer, 17 Fehltreffer); das Paper listet alle auf.
- Paper: `paper/paper.pdf`. Der Code ist offen (MIT).

## Ergebnisse
**1. Tempo:** NCM ist schnell, wenn **eine** Anfrage einen **langen** Text braucht.
- Bei 128 Token ist es 5,2-mal so schnell.
- Bei kurzen Texten (unter ~24 Token) und bei vielen Anfragen gleichzeitig ist es nicht schneller.
- Die oft genannten 8–9-mal gehen zu etwa 40 % auf den Aufruf-Aufwand des Vergleichsmodells zurück.

**2. Textqualität bei gleicher Trainingszeit:** Das AR ist klar besser.
- **Englische Geschichten:** Die Gen-PPL ist ein Gütemaß, niedriger ist besser. AR 27,7, NCM 84–95, echter Text 19,5.
- **Fakten → deutscher Satz:**
  - BLEU (automatischer Vergleich mit Mustersätzen) AR 37,2, NCM 30,5.
  - Alle Namen kommen im Satz vor: AR 95 %, NCM 66 %.
- **Blind-Prüfung** auf Fakten-Kombinationen, die das Training nie gesehen hat: AR 5 von 30 Sätzen inhaltlich richtig, NCM 0 von 30.
- NCM wiederholt etwa 17- bis 19-mal so oft Wörter.

**3. Tokenizer ohne Training** (`code/kmeans_tok.py`):
- Der Tokenizer ist in unter 2 Minuten gebaut und gibt 96,7 % (Englisch) bzw. 94,9 % (Deutsch) der Token richtig zurück.
- Er lädt unverändert in den Original-Code.
- Als Grundlage für den Generator ist er aber schlechter als ein trainierter Tokenizer: bei Fakten → Satz etwas, bei freiem Text deutlich (Gen-PPL etwa doppelt so hoch).
- Gut für schnelle Versuche, kein Ersatz für das Training.

**4. Sudoku:**
- Die Paper-Zahl stimmt genau: 86,15 % gegen 86,1 % bei „schwer“.
- Zwei einfache Schulregeln **ohne Ausprobieren** schaffen aber genauso viel (85,5–90 %).
- Mit 5–7 Vorgaben weniger als im Training fällt das NCM unter diese Regeln: 30–38 % gegen 47 %.
- Ein lokales 8B-Sprachmodell (qwen3:8b) löst ohne Werkzeug 0 %. Mit Löser-Werkzeug löst es nur 22–58 %, weil es die 81 Ziffern beim Weitergeben falsch abschreibt.
- Ein normales Löserprogramm schafft 100 %, meist in etwa 2 Millisekunden.

## Fazit
- NCM ist ein echter Tempogewinn für Einzelanfragen mit langen Antworten.
- Bei kleinen Modellen und gleicher Rechenzeit schreibt es deutlich schlechter, auf Englisch wie auf Deutsch.
- Das Sudoku-Ergebnis stimmt, bedeutet aber weniger, als es klingt: Es entspricht zwei einfachen Regeln, und schon knapp außerhalb der Trainingsrätsel trägt es nicht mehr.

## Grenzen
- Kleine Modelle (~11 Mio. Parameter), Training über Stunden statt Tage, geteilte Grafikkarte.
- Die Blind-Prüfung haben KI-Bewerter gemacht, keine Menschen.
- Ob sich das Bild bei großen Modellen ändert, wissen wir nicht.
- Die Arbeit entstand mit Claude (Anthropic) als Forschungsassistent.

webkreators · Dezember 2026
