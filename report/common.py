"""Shared pieces of the outputs: file locations, plotting style, labels, table helpers and the macros."""
import json
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import RESULTS, OUTPUT

FIGURES, TABLES = os.path.join(OUTPUT, "figures"), os.path.join(OUTPUT, "tables")

TEXTW = 4.6   # width of the printed text block (117 mm) in inches; the figures are drawn at their printed size
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black"})

# Colour-blind-safe colours, with different line styles and markers so that the lines can be told apart in
# greyscale print. The benchmarks (stratified pooling, oracle) are drawn in grey.
COL = {"cv": "#257de0", "pi": "#f47230", "ar": "#00b894", "pool": "#4d4d4d", "oracle": "#9a9a9a"}
LS_AR = (0, (5, 1.5, 1, 1.5, 1, 1.5))
PAL9 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#4d4d4d"]

# Covariate labels: in the tables, and short labels in the figures
LABELS = {"age10": "Age", "meno": "Postmenopausal", "size_mid": "Tumour size 21--50 mm",
          "size_big": "Tumour size $>$50 mm", "grade3": "Grade 3", "lnodes": r"$\log(1+\text{positive nodes})$",
          "lpgr": r"$\log(1+\text{PgR})$", "ler": r"$\log(1+\text{ER})$", "hormon": "Hormonal therapy",
          "lbili": r"$\log(\text{bilirubin})$", "lalb": r"$\log(\text{albumin})$",
          "lpro": r"$\log(\text{prothrombin time})$", "edema": "Oedema",
          "male": "Male", "hgb": "Haemoglobin", "lcreat": r"$\log(\text{creatinine})$",
          "mspike": "Monoclonal spike size", "unfav": "Unfavourable histology",
          "stage2": "Stage II", "stage3": "Stage III", "stage4": "Stage IV", "ageyr": "Age (years)"}
SHORT = {"age10": "Age", "meno": "Postmenop.", "size_mid": "Size 21-50", "size_big": "Size >50",
         "grade3": "Grade 3", "lnodes": "log nodes", "lpgr": "log PgR", "ler": "log ER", "hormon": "Hormonal th.",
         "lbili": "log bilirubin", "lalb": "log albumin", "lpro": "log prothrombin", "edema": "Oedema"}


def result(name):
    """Path of a file in results/."""
    return os.path.join(RESULTS, name)


def read_csv(name):
    return pd.read_csv(result(name))


def read_json(name):
    return json.load(open(result(name)))


def save(fig, name):
    """Save a figure as PDF and EPS."""
    fig.savefig(os.path.join(FIGURES, f"{name}.pdf")); fig.savefig(os.path.join(FIGURES, f"{name}.eps")); plt.close(fig)


def write_table(name, lines):
    """Write the rows of a table body to output/tables/<name>.tex."""
    open(os.path.join(TABLES, f"{name}.tex"), "w").write("\n".join(lines))


def minus(s):
    """Typographic minus for negative numbers in table cells."""
    return re.sub(r"(?<![-\w$\\{])-(?=\d)", "$-$", s)


def tex_minus(v):
    """Typographic minus for a negative macro value, valid in text and math mode."""
    return re.sub(r"^-(?=\d)", r"\\ensuremath{-}", str(v))


def ratio_se(a, b):
    """Monte Carlo standard error of mean(a) / mean(b) when a and b come from the same replications
    (ratio of paired means)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = a.mean() / b.mean()
    return float((a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean())


def ratio_diff_se(a1, a2, b):
    """Monte Carlo standard error of mean(a1) / mean(b) - mean(a2) / mean(b), all from the same replications."""
    a1, a2, b = np.asarray(a1, float), np.asarray(a2, float), np.asarray(b, float)
    r = (a1.mean() - a2.mean()) / b.mean()
    return float(((a1 - a2) - r * b).std(ddof=1) / np.sqrt(len(b)) / b.mean())


def ratios(df, keys, meths):
    """Risk of each method relative to the small-cohort analysis, by setting, with Monte Carlo standard
    errors. All methods are computed on the same replications, so each risk ratio is a ratio of paired means."""
    g = df.groupby(keys)
    out = g[meths].mean().div(g["small"].mean(), axis=0)
    se = pd.DataFrame([[ratio_se(x[m], x["small"]) for m in meths] for _, x in g], index=out.index, columns=meths)
    return out, se


def forest(ax, g, se, z, y):
    """Discrepancies with 95% intervals; filled marker if the interval excludes zero, open otherwise."""
    g, se, z = np.asarray(g), np.asarray(se), np.asarray(z); sig = np.abs(z) > 1.96
    ax.errorbar(g, y, xerr=1.96 * se, fmt="none", ecolor=COL["cv"], elinewidth=1.1, capsize=2)
    ax.scatter(g[~sig], y[~sig], s=16, facecolor="white", edgecolor=COL["cv"], linewidth=1.1, zorder=3)
    ax.scatter(g[sig], y[sig], s=16, facecolor=COL["cv"], edgecolor=COL["cv"], linewidth=1.1, zorder=3)


def cv_curves(ax, cur, loc="best"):
    """Repeated focused CV partial likelihood: ridge, adaptive ridge and stratified pooling."""
    fin = np.isfinite(cur.lam); c0 = cur.cvpl[fin].iloc[0]
    ax.plot(cur.lam[fin], cur.cvpl[fin] - c0, color=COL["cv"], lw=1.4, label="Ridge")
    ax.plot(cur.lam[fin], cur.cvpl_ar[fin] - c0, color=COL["ar"], ls=LS_AR, lw=1.4, label="Adaptive ridge")
    ax.axhline(cur.cvpl[~fin].iloc[0] - c0, color=COL["pool"], ls="--", lw=1.0, label="Stratified pooling")
    ax.set_xscale("log"); ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"CVPL$(\lambda)-$CVPL$(0)$")
    ax.set_title("Repeated focused CVPL"); ax.legend(frameon=False, loc=loc)


class Macros:
    """LaTeX macros for the numbers quoted in the text, collected in groups and written to numbers.tex."""

    def __init__(self):
        self.groups = []

    def group(self, title):
        self.groups.append((title, {}))

    def __call__(self, name, value):
        if any(name in g for _, g in self.groups):
            raise KeyError(f"macro {name} defined twice")
        self.groups[-1][1][name] = value

    def __len__(self):
        return sum(len(g) for _, g in self.groups)

    def write(self, path):
        lines = ["% Numbers quoted in the text of the paper, written by make_outputs.py"]
        for title, g in self.groups:
            if not g:
                continue
            lines.append(f"% {title}")
            lines += [f"\\newcommand{{\\{k}}}{{{tex_minus(v)}}}" for k, v in g.items()]
        open(path, "w").write("\n".join(lines) + "\n")
