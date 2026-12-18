"""G1 data pipeline: download, clean, split. Run: .venv\\Scripts\\python.exe -m src.data --run-dir <run folder>"""
import argparse, hashlib, io, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
SPLIT_SHA = "7542d09850c7d76bb1548f32390c05dc6823e31acb6e47979f1a81415b4093b3"
TEST_SHA = "6383a8a8c1e0aed9faf0e2c923cef0cc0b4510ad841988cdd4ecdabd440fd0eb"
PROTECTED = ["SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE"]

def download():
    from ucimlrepo import fetch_ucirepo
    d = fetch_ucirepo(id=350)
    RAW.mkdir(parents=True, exist_ok=True)
    df = d.data.original.copy()
    df.to_parquet(RAW / "credit_raw.parquet", index=False)
    meta = {"metadata": d.metadata, "variables": d.variables.to_dict(orient="records")}
    (RAW / "credit_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    # raw X1..X23 / Y -> documented names
    names = d.variables.set_index("name")["description"].to_dict()
    return df, names

def clean(df, names):
    df = df.rename(columns={k: v for k, v in names.items() if k.startswith("X")})
    df = df.rename(columns={"Y": "default"})
    assert df["ID"].is_unique and df.isna().sum().sum() == 0
    rec = {}
    m = df["EDUCATION"].isin([0, 5, 6]); rec["EDUCATION 0,5,6 -> 4"] = {int(k): int(v) for k, v in df.loc[m, "EDUCATION"].value_counts().items()}
    df.loc[m, "EDUCATION"] = 4
    m = df["MARRIAGE"] == 0; rec["MARRIAGE 0 -> 3"] = {0: int(m.sum())}
    df.loc[m, "MARRIAGE"] = 3
    return df, rec

def split(df, seed=SEED):
    tr, rest = train_test_split(df, test_size=0.4, stratify=df["default"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["default"], random_state=seed)
    s = pd.concat([tr.assign(split="train"), va.assign(split="validation"), te.assign(split="test")])
    return s[["ID", "split"]].sort_values("ID").reset_index(drop=True)

def split_bytes(sp):
    """Exact bytes that sp.to_csv(path, index=False) would write on this platform."""
    buf = io.StringIO(newline=""); sp.to_csv(buf, index=False, lineterminator=os.linesep)
    return buf.getvalue().encode("utf-8")

def test_id_hash(sp):
    return hashlib.sha256(",".join(map(str, sorted(sp.loc[sp["split"] == "test", "ID"]))).encode()).hexdigest()

def guard_split(sp, path, split_sha=SPLIT_SHA, test_sha=TEST_SHA):
    """Check BEFORE writing. Existing split file is FROZEN: never rewritten. Missing file: written once.
    Raises RuntimeError on any hash mismatch and leaves the file untouched. Returns 'frozen_ok' or 'written'."""
    path = Path(path); new = split_bytes(sp)
    new_sha, new_test = hashlib.sha256(new).hexdigest(), test_id_hash(sp)
    if path.exists():
        old_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not (new_sha == old_sha == split_sha):
            raise RuntimeError(f"frozen split mismatch: new={new_sha} file={old_sha} expected={split_sha}; {path} not touched")
        if new_test != test_sha:
            raise RuntimeError(f"frozen test-ID hash mismatch: new={new_test} expected={test_sha}; {path} not touched")
        return "frozen_ok"
    if new_sha != split_sha or new_test != test_sha:
        raise RuntimeError("new split does not match frozen hashes; nothing written")
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(new)
    return "written"

DICT = {
 "ID": ("int", "Row key (original UCI ID)", "unique 1..30000", ""),
 "LIMIT_BAL": ("int", "Credit limit in NT dollars (incl. family credit)", ">0", ""),
 "SEX": ("int", "Gender", "1=male, 2=female", ""),
 "EDUCATION": ("int", "Education", "1=graduate school, 2=university, 3=high school, 4=other", "0,5,6 -> 4 (undocumented codes)"),
 "MARRIAGE": ("int", "Marital status", "1=married, 2=single, 3=other", "0 -> 3 (undocumented code)"),
 "AGE": ("int", "Age in years", "21..79", ""),
 "default": ("int", "Label: default payment next month (Oct 2005)", "0/1", "renamed from Y"),
}
PAYMON = {0: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}
for k, mo in PAYMON.items():
    DICT[f"PAY_{k}"] = ("int", f"Repayment status {mo} 2005", "-2=no consumption, -1=paid in full, 0=revolving credit, 1..9=months of payment delay (1=one month ... 9=nine months or more; observed max 8); codes kept as categories", "")
for i, mo in enumerate(["Sep", "Aug", "Jul", "Jun", "May", "Apr"], 1):
    DICT[f"BILL_AMT{i}"] = ("int", f"Bill statement amount {mo} 2005 (NT$)", "any int (negatives = credit balance)", "")
    DICT[f"PAY_AMT{i}"] = ("int", f"Amount paid {mo} 2005 (NT$)", ">=0", "")

MON = {0: "sep", 2: "aug", 3: "jul", 4: "jun", 5: "may", 6: "apr"}
READABLE = {"ID": "client_id", "LIMIT_BAL": "credit_limit_ntd", "SEX": "sex", "EDUCATION": "education",
            "MARRIAGE": "marital_status", "AGE": "age_years", "default": "default_next_month"}
for k, mo in MON.items():
    READABLE[f"PAY_{k}"] = f"repay_status_{mo}_2005"
for i, mo in enumerate(["sep", "aug", "jul", "jun", "may", "apr"], 1):
    READABLE[f"BILL_AMT{i}"] = f"bill_amount_{mo}_2005"
    READABLE[f"PAY_AMT{i}"] = f"payment_amount_{mo}_2005"
FEATS = ["util_latest", "util_avg_6m", "pay_ratio", "n_months_delayed", "worst_delay", "bill_trend"]
_F = "Engineered from the same client's own Apr-Sep 2005 values only. "
for c, m, a in [
 ("util_latest", "BILL_AMT1 / LIMIT_BAL", "float; negative if credit balance"),
 ("util_avg_6m", "mean(BILL_AMT1..6) / LIMIT_BAL", "float"),
 ("pay_ratio", "sum(PAY_AMT1..6) / max(sum(BILL_AMT1..6), 1). Rule: if the 6-month bill total is zero or negative the denominator is 1, so the ratio equals total payments in NT$. Capped above at the TRAIN 99th percentile (see cleaning_log.csv)", "float >=0"),
 ("n_months_delayed", "count of PAY_0,PAY_2..PAY_6 >= 1", "int 0..6"),
 ("worst_delay", "max(PAY_0,PAY_2..PAY_6) clipped at 0 below", "int 0..8"),
 ("bill_trend", "OLS slope of BILL_AMT6..BILL_AMT1 over months 1..6 (oldest to newest) / LIMIT_BAL; positive = bills rising", "float")]:
    DICT[c] = ("float" if c not in ("n_months_delayed", "worst_delay") else "int", _F + m, a, "")
    READABLE[c] = c
DICT["age_band"] = ("str", "Age band derived from AGE: 20s (21-29), 30s (30-39), 40s (40-49), 50+ (50 and over). Stored in data/clean/protected.parquet only; protected attribute for fairness measurement, never a model input", "20s/30s/40s/50+", "derived from AGE")
READABLE["age_band"] = "age_band"
DICT["ID"] = (DICT["ID"][0], DICT["ID"][1] + ". Protected attributes (SEX, AGE, age_band, EDUCATION, MARRIAGE) live in data/clean/protected.parquet; models must read protected values only from that table, for fairness measurement", *DICT["ID"][2:])

def write_dictionary(df, path):
    rows = []
    for c in DICT:
        t, mean, allowed, rc = DICT[c]
        rows.append(dict(column=c, readable_name=READABLE.get(c, c), type=t, meaning=mean, allowed_values=allowed,
                         recodes=rc, protected=c in PROTECTED))
    pd.DataFrame(rows).to_csv(path, index=False)

PAYC = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLC = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAC = [f"PAY_AMT{i}" for i in range(1, 7)]

def age_band(a):
    return pd.cut(a, [0, 29, 39, 49, 200], labels=["20s", "30s", "40s", "50+"]).astype(str)

def features(df, train_mask):
    """Row-wise features (no cross-row stats) except the pay_ratio cap, fitted on train only."""
    lim = df["LIMIT_BAL"].astype(float)
    B = df[BILLC].to_numpy(float)
    f = pd.DataFrame({"ID": df["ID"].to_numpy()})
    f["util_latest"] = B[:, 0] / lim.to_numpy()
    f["util_avg_6m"] = B.mean(axis=1) / lim.to_numpy()
    f["pay_ratio"] = df[PAYAC].sum(axis=1).to_numpy(float) / np.maximum(B.sum(axis=1), 1)
    P = df[PAYC]
    f["n_months_delayed"] = (P >= 1).sum(axis=1).to_numpy()
    f["worst_delay"] = P.max(axis=1).clip(lower=0).to_numpy()
    x = np.arange(1, 7, dtype=float)  # month 1 = Apr (BILL_AMT6) ... month 6 = Sep (BILL_AMT1)
    xc = x - x.mean()
    f["bill_trend"] = (B[:, ::-1] @ xc) / (xc @ xc) / lim.to_numpy()
    cap = float(np.quantile(f.loc[train_mask, "pay_ratio"], 0.99))
    n_cap = int((f["pay_ratio"] > cap).sum())
    f["pay_ratio"] = f["pay_ratio"].clip(upper=cap)
    return f, cap, n_cap

def rates(g, var, grp):
    return dict(group_var=var, group=grp, n=len(g), defaults=int(g["default"].sum()),
                default_rate=round(float(g["default"].mean()), 4), rows_used="train")

def main(run_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(run_dir); run.mkdir(parents=True, exist_ok=True)
    raw, names = download()
    n_raw_cols = raw.shape[1]
    df, rec = clean(raw, names)
    cols_before = list(df.columns)
    CLEAN.mkdir(parents=True, exist_ok=True)
    sp = split(df)
    guard_status = guard_split(sp, CLEAN / "split.csv")  # BEFORE any write to data/clean
    df.to_parquet(CLEAN / "credit.parquet", index=False)
    write_dictionary(df, run / "data_dictionary.csv")
    j = df.merge(sp, on="ID")
    sha = test_id_hash(j)
    split_sha = hashlib.sha256((CLEAN / "split.csv").read_bytes()).hexdigest()
    assert split_sha == SPLIT_SHA, f"split.csv changed: {split_sha}"
    assert sha == TEST_SHA, f"test ID hash changed: {sha}"
    tr = (j["split"] == "train").to_numpy()

    # readable copy, protected table, features
    ren = df.rename(columns=READABLE)
    ren.to_parquet(CLEAN / "credit_readable.parquet", index=False)
    f, cap, n_cap = features(df, tr)
    f.to_parquet(CLEAN / "features.parquet", index=False)
    prot = df[["ID", "SEX", "AGE", "EDUCATION", "MARRIAGE"]].copy()
    prot.insert(2, "age_band", age_band(df["AGE"]))
    prot = prot[["ID", "SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE"]]
    prot.to_parquet(CLEAN / "protected.parquet", index=False)

    # default rate by group, TRAIN only
    t = df[tr].merge(prot[["ID", "age_band"]], on="ID")
    rows = [rates(t, "overall", "all")]
    for v, lab in [("SEX", {1: "male", 2: "female"}),
                   ("EDUCATION", {1: "graduate school", 2: "university", 3: "high school", 4: "other"})]:
        for k, n in lab.items():
            rows.append(rates(t[t[v] == k], v, f"{k} {n}"))
    for b in ["20s", "30s", "40s", "50+"]:
        rows.append(rates(t[t["age_band"] == b], "age_band", b))
    dg = pd.DataFrame(rows)
    dg.to_csv(run / "default_rate_by_group.csv", index=False)

    # utilisation figure, bands fitted on train
    u = f.loc[tr, "util_latest"].to_numpy(); y = df.loc[tr, "default"].to_numpy()
    edges = np.unique(np.quantile(u, np.linspace(0, 1, 11))); edges[0], edges[-1] = -np.inf, np.inf
    bands = pd.cut(u, edges, include_lowest=True)
    g = pd.DataFrame({"b": bands, "y": y}).groupby("b", observed=True)["y"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(g)), g["mean"], color="#1f77b4")
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, m + 0.003, f"{m:.1%}\nn={n}", ha="center", fontsize=8)
    ax.axhline(y.mean(), color="red", ls="--", label=f"train overall {y.mean():.1%}")
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([f"{iv.left:.2f}..{iv.right:.2f}" if np.isfinite(iv.left) and np.isfinite(iv.right)
                        else (f"<= {iv.right:.2f}" if np.isfinite(iv.right) else f"> {iv.left:.2f}") for iv in g.index],
                       rotation=40, ha="right", fontsize=8)
    ax.set_xlabel("util_latest = BILL_AMT1 / LIMIT_BAL (train decile bands)"); ax.set_ylabel("default rate (next month)")
    ax.set_ylim(0, g["mean"].max() * 1.25); ax.legend()
    ax.set_title("Default rate by latest credit utilisation band (train rows, n=%d)" % len(y))
    fig.tight_layout(); fig.savefig(run / "default_by_utilisation.png", dpi=150); plt.close(fig)

    # cleaning log
    cl = [
     ("download", "all", "fetch_ucirepo(id=350); raw saved to data/raw (parquet + meta json)", len(raw)),
     ("column rename", "X1..X23, Y", "X* -> documented UCI names; Y -> default; readable_name map in dictionary + credit_readable.parquet", n_raw_cols - 1),
     ("recode", "EDUCATION", "0 -> 4 (other)", rec["EDUCATION 0,5,6 -> 4"].get(0, 0)),
     ("recode", "EDUCATION", "5 -> 4 (other)", rec["EDUCATION 0,5,6 -> 4"].get(5, 0)),
     ("recode", "EDUCATION", "6 -> 4 (other)", rec["EDUCATION 0,5,6 -> 4"].get(6, 0)),
     ("recode", "MARRIAGE", "0 -> 3 (other)", rec["MARRIAGE 0 -> 3"][0]),
     ("keep", "PAY_0,PAY_2..PAY_6", "-2 and 0 kept as categories, not errors", int(df[PAYC].isin([-2, 0]).any(axis=1).sum())),
     ("check", "all", "missing values check: total NaN cells", int(df.isna().sum().sum())),
     ("check", "ID", "duplicate ID check", int(df["ID"].duplicated().sum())),
     ("feature", "util_latest", "BILL_AMT1/LIMIT_BAL", len(f)),
     ("feature", "util_avg_6m", "mean(BILL_AMT1..6)/LIMIT_BAL", len(f)),
     ("feature", "pay_ratio", "sum(PAY_AMT1..6)/max(sum(BILL_AMT1..6),1); zero/negative bill total -> denominator 1", int((df[BILLC].sum(axis=1) < 1).sum())),
     ("cap", "pay_ratio", f"clipped above at train 99th percentile = {cap:.6f} (fitted on 18,000 train rows only)", n_cap),
     ("feature", "n_months_delayed", "count(PAY_0,PAY_2..6 >= 1)", len(f)),
     ("feature", "worst_delay", "max(PAY_0,PAY_2..6) clipped at 0 below", len(f)),
     ("feature", "bill_trend", "OLS slope BILL_AMT6..1 over months 1..6 / LIMIT_BAL", len(f)),
     ("table", "protected", "SEX, AGE, age_band(20s=<=29,30s,40s,50+), EDUCATION, MARRIAGE in protected.parquet", len(prot)),
     ("split", "split", "stratified 60/20/20 on default, random_state=42; split.csv unchanged (sha256 verified)", len(sp)),
    ]
    pd.DataFrame(cl, columns=["step", "column", "rule", "rows_affected"]).to_csv(run / "cleaning_log.csv", index=False)

    man = {"seed": SEED, "n_total": len(df), "recodes": rec, "test_ids_sha256": sha, "test_ids_sha256_expected": TEST_SHA,
           "test_ids_hash_ok": sha == TEST_SHA, "split_csv_sha256": split_sha, "split_csv_sha256_expected": SPLIT_SHA,
           "split_csv_hash_ok": split_sha == SPLIT_SHA, "split_guard": guard_status, "credit_parquet_columns_unchanged": list(pd.read_parquet(CLEAN / "credit.parquet").columns) == cols_before,
           "pay_ratio_cap_train_p99": cap, "splits": {
        s: {"n": int(len(g)), "default_rate": round(float(g["default"].mean()), 4)} for s, g in j.groupby("split")}}
    (run / "split_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2)); print(dg.to_string(index=False))
    print(f.loc[tr, FEATS].agg(["min", "median", "max"]).T)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    main(ap.parse_args().run_dir)
