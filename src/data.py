"""G1 data pipeline: download, clean, split. Run: .venv\\Scripts\\python.exe -m src.data --run-dir <run folder>"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
PROTECTED = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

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

def split(df):
    tr, rest = train_test_split(df, test_size=0.4, stratify=df["default"], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["default"], random_state=SEED)
    s = pd.concat([tr.assign(split="train"), va.assign(split="validation"), te.assign(split="test")])
    return s[["ID", "split"]].sort_values("ID").reset_index(drop=True)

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
    DICT[f"PAY_{k}"] = ("int", f"Repayment status {mo} 2005", "-2=no consumption, -1=paid in full, 0=revolving credit, 1..9=months delay (categories, kept)", "")
for i, mo in enumerate(["Sep", "Aug", "Jul", "Jun", "May", "Apr"], 1):
    DICT[f"BILL_AMT{i}"] = ("int", f"Bill statement amount {mo} 2005 (NT$)", "any int (negatives = credit balance)", "")
    DICT[f"PAY_AMT{i}"] = ("int", f"Amount paid {mo} 2005 (NT$)", ">=0", "")

def write_dictionary(df, path):
    rows = []
    for c in df.columns:
        t, mean, allowed, rc = DICT[c]
        rows.append(dict(column=c, type=t, meaning=mean, allowed_values=allowed, recodes=rc, protected=c in PROTECTED))
    pd.DataFrame(rows).to_csv(path, index=False)

def main(run_dir):
    run = Path(run_dir); run.mkdir(parents=True, exist_ok=True)
    raw, names = download()
    df, rec = clean(raw, names)
    CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN / "credit.parquet", index=False)
    sp = split(df); sp.to_csv(CLEAN / "split.csv", index=False)
    write_dictionary(df, run / "data_dictionary.csv")
    j = df.merge(sp, on="ID")
    sha = hashlib.sha256(",".join(map(str, sorted(j.loc[j.split == "test", "ID"]))).encode()).hexdigest()
    man = {"seed": SEED, "n_total": len(df), "recodes": rec, "test_ids_sha256": sha, "splits": {
        s: {"n": int(len(g)), "default_rate": round(float(g["default"].mean()), 4)} for s, g in j.groupby("split")}}
    (run / "split_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    main(ap.parse_args().run_dir)
