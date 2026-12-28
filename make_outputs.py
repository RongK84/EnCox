"""
Generate the figures (PDF and EPS), the LaTeX table bodies and the macros for the numbers quoted
in the text of the paper (numbers.tex) from the files in results/ and data/.

Output: output/figures/, output/tables/, output/numbers.tex (see README.md for the mapping to the
figures and tables of the paper). Usage: python make_outputs.py
"""
import os

from paths import RESULTS, OUTPUT
from report.common import FIGURES, TABLES, Macros
from report import sim, gbsg, pairs, ph


def main():
    os.makedirs(FIGURES, exist_ok=True); os.makedirs(TABLES, exist_ok=True)
    mac = Macros()
    for part in (sim, gbsg, pairs, ph):
        missing = [f for f in part.INPUTS if not os.path.exists(os.path.join(RESULTS, f))]
        if missing:
            print(f"skipped {part.TITLE}: missing results/{', results/'.join(missing)}")
            continue
        mac.group(part.TITLE)
        part.make(mac)
    path = os.path.join(OUTPUT, "numbers.tex")
    mac.write(path)
    print(f"wrote {len(mac)} macros to {path}")


if __name__ == "__main__":
    main()
