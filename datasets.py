"""
Data of the four two-cohort applications (Section 6 of the paper).

Every loader returns a Cohorts tuple: the target cohort S and the auxiliary cohort B, with
the covariates standardised by the mean and standard deviation of the target cohort, the
survival times in days, the event indicators, the covariate names and the time horizon of
the Brier score. The six CSV files are read from data/ (see README.md).

gbsg_* : target = GBSG trial (n = 686, node-positive by design); auxiliary = Rotterdam
         tumour bank. Endpoint relapse-free survival (for Rotterdam the conservative
         definition documented in the R package survival). Primary analysis: node-positive
         Rotterdam patients and administrative censoring at 84 months; the sensitivity
         analyses keep all Rotterdam patients or drop the administrative censoring.
pbc    : target = the Mayo PBC patients who did not take part in the randomised trial (104
         analysed; 2 of the 106 lack prothrombin time), auxiliary = the 312 trial patients;
         endpoint death (transplantation censored); covariates of the Mayo model (Dickson et
         al., 1989): age/10, log(bilirubin), log(albumin), log(prothrombin time), oedema.
mgus   : target = mgus (Mayo Clinic, Kyle 1993), auxiliary = mgus2 (residents
         of south-eastern Minnesota); endpoint death; covariates age/10, male, haemoglobin,
         log(creatinine), M-spike size; complete cases. Patients present in both data sets
         are removed from the auxiliary cohort.
nwts   : target = NWTS-3, auxiliary = NWTS-4; endpoint relapse; covariates unfavourable
         histology (central review), stage II/III/IV, age (years).
"""
import os
from typing import NamedTuple

import numpy as np
import pandas as pd

from paths import DATA

DAYS84 = 84 * 30.4375          # administrative censoring of the GBSG <- Rotterdam primary analysis
YEAR = 365.25


class Cohorts(NamedTuple):
    ZS: np.ndarray             # target cohort: standardised covariates, times (days), events
    tS: np.ndarray
    dS: np.ndarray
    ZB: np.ndarray             # auxiliary cohort
    tB: np.ndarray
    dB: np.ndarray
    covariates: list
    horizon: float             # time horizon of the Brier score (days)
    info: dict                 # further facts about the data, stored with the results


def read_csv(name):
    return pd.read_csv(os.path.join(DATA, f"{name}.csv"))


def add_rotterdam_rfs(rot):
    """Relapse-free survival in Rotterdam (columns status and rfstime): a death without recorded
    relapse counts as an event unless it occurred after the last relapse-free follow-up."""
    ignore = (rot.recur == 0) & (rot.death == 1) & (rot.rtime < rot.dtime)
    rot["status"] = np.where((rot.recur == 1) | ignore, rot.recur, rot.death)
    rot["rfstime"] = np.where((rot.recur == 1) | ignore, rot.rtime, rot.dtime)
    return rot


def standardise(S, B):
    """Standardise both cohorts with the mean and standard deviation of the target cohort S."""
    mu, sd = S.mean(), S.std()
    return ((S - mu) / sd).values, ((B - mu) / sd).values


def load_gbsg(node_positive_only=True, truncate=True):
    rot = add_rotterdam_rfs(read_csv("rotterdam")); gb = read_csv("gbsg")
    if node_positive_only:
        rot = rot[rot.nodes > 0].copy()
    rot["size_mid"] = (rot["size"] == "20-50").astype(float)
    rot["size_big"] = (rot["size"] == ">50").astype(float)
    gb["size_mid"] = ((gb["size"] > 20) & (gb["size"] <= 50)).astype(float)
    gb["size_big"] = (gb["size"] > 50).astype(float)
    for df in (rot, gb):
        df["grade3"] = (df["grade"] == 3).astype(float)
        df["lnodes"] = np.log1p(df["nodes"])
        df["lpgr"] = np.log1p(df["pgr"]); df["ler"] = np.log1p(df["er"])
        df["age10"] = df["age"] / 10.0
        if truncate:
            over = df["rfstime"] > DAYS84
            df["rfstime"] = df["rfstime"].astype(float); df.loc[over, "status"] = 0; df.loc[over, "rfstime"] = DAYS84
    covs = ["age10", "meno", "size_mid", "size_big", "grade3", "lnodes", "lpgr", "ler", "hormon"]
    ZS, ZB = standardise(gb[covs], rot[covs])
    return Cohorts(ZS, gb.rfstime.values, gb.status.values, ZB, rot.rfstime.values, rot.status.values,
                   covs, 5 * YEAR, {})


def load_pbc():
    p = read_csv("pbc").dropna(subset=["protime"])
    p["age10"] = p.age / 10; p["lbili"] = np.log(p.bili); p["lalb"] = np.log(p.albumin); p["lpro"] = np.log(p.protime)
    covs = ["age10", "lbili", "lalb", "lpro", "edema"]
    S, B = p[p.trt.isna()], p[p.trt.notna()]
    ev = lambda d: (d.status == 2).astype(int).values
    ZS, ZB = standardise(S[covs], B[covs])
    return Cohorts(ZS, S.time.values.astype(float), ev(S), ZB, B.time.values.astype(float), ev(B),
                   covs, 5 * YEAR, {})


def load_mgus():
    m, m2 = read_csv("mgus"), read_csv("mgus2")
    for d, male in [(m, "male"), (m2, "M")]:
        d["age10"] = d.age / 10; d["male"] = (d.sex == male).astype(float); d["lcreat"] = np.log(d.creat)
    m["days"] = m.futime.astype(float); m2["days"] = m2.futime * 30.4375
    # The two data sets share patients (Mayo patients who were also SE Minnesota residents). Remove from the
    # auxiliary cohort every patient whose age, sex, year of diagnosis, haemoglobin, creatinine and M-spike
    # size coincide with those of a target patient, so that the two cohorts are independent.
    m["yr"] = m.dxyr + 1900; m2["yr"] = m2.dxyr          # mgus stores two-digit years
    key = ["age", "male", "yr", "hgb", "creat", "mspike"]
    hit = m2[key].merge(m.dropna(subset=key)[key].drop_duplicates(), on=key, how="left", indicator=True)
    same = (hit["_merge"] == "both").values
    m2 = m2[~same]
    covs = ["age10", "male", "hgb", "lcreat", "mspike"]
    m, m2 = m.dropna(subset=covs), m2.dropna(subset=covs)
    ZS, ZB = standardise(m[covs], m2[covs])
    return Cohorts(ZS, m.days.values, m.death.values, ZB, m2.days.values, m2.death.values,
                   covs, 5 * YEAR, {"removed_overlap": int(same.sum())})


def load_nwts():
    n = read_csv("nwtco")
    n["unfav"] = (n.histol == 2).astype(float)
    for s in [2, 3, 4]: n[f"stage{s}"] = (n.stage == s).astype(float)
    n["ageyr"] = n.age / 12
    covs = ["unfav", "stage2", "stage3", "stage4", "ageyr"]
    S, B = n[n.study == 3], n[n.study == 4]
    ZS, ZB = standardise(S[covs], B[covs])
    return Cohorts(ZS, S.edrel.values.astype(float), S.rel.values, ZB, B.edrel.values.astype(float), B.rel.values,
                   covs, 3 * YEAR, {})


LOADERS = {
    "gbsg_primary": lambda: load_gbsg(node_positive_only=True, truncate=True),
    "gbsg_all_rotterdam": lambda: load_gbsg(node_positive_only=False, truncate=True),
    "gbsg_no_truncation": lambda: load_gbsg(node_positive_only=True, truncate=False),
    "pbc": load_pbc,
    "mgus": load_mgus,
    "nwts": load_nwts,
}


def load(name):
    """Load one analysis by name: gbsg_primary, gbsg_all_rotterdam, gbsg_no_truncation, pbc, mgus or nwts."""
    return LOADERS[name]()
