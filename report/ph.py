"""Proportional-hazards diagnostics: Table 13."""
from .common import LABELS, read_json, write_table

TITLE = "Proportional-hazards tests (Appendix A.9)"
INPUTS = ["ph_tests.json"]
BLOCKS = [("gbsg_primary", r"GBSG $\leftarrow$ Rotterdam, primary analysis"),
          ("gbsg_no_truncation", r"GBSG $\leftarrow$ Rotterdam, without administrative censoring"),
          ("pbc", r"PBC: non-trial $\leftarrow$ trial"),
          ("mgus", r"MGUS: Mayo Clinic $\leftarrow$ SE Minnesota"),
          ("nwts", r"NWTS: NWTS-3 $\leftarrow$ NWTS-4")]


def fp(p):
    """p-value for the table."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def make(mac):
    PH = read_json("ph_tests.json")["results"]
    lines = []
    for i, (key, lab) in enumerate(BLOCKS):
        b = PH[key]; S, B = b["target"], b["auxiliary"]
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\quad Target {S['n']} ({S['events']}), "
                     f"auxiliary {B['n']} ({B['events']})}} \\\\")
        for c in b["covariates"]:
            s_, b_ = S["per_covariate"][c], B["per_covariate"][c]
            lines.append(f"\\quad {LABELS[c]} & {s_['chi2']:.2f} & {fp(s_['p'])} & {b_['chi2']:.2f} & {fp(b_['p'])} \\\\")
        lines.append(f"\\quad Global ({S['global_df']} df) & {S['global_chi2']:.2f} & {fp(S['global_p'])} & "
                     f"{B['global_chi2']:.2f} & {fp(B['global_p'])} \\\\")
    write_table("tab_ph", lines)
