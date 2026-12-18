"""One-off builder (run from the project root): app/data/validation_clients.parquet + manifest.json.

Keeps the VALIDATION rows only, with ID and the raw input fields of the "without" model. No protected
columns (SEX, AGE, age_band, EDUCATION, MARRIAGE), no label, no train or test IDs. Nothing is fitted.
    .venv\\Scripts\\python.exe -m app.data.build_validation_clients
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from app.tools import RAW_FIELDS, PROTECTED_FIELDS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "data" / "validation_clients.parquet"
MANIFEST = ROOT / "app" / "data" / "manifest.json"


def main():
    sp = pd.read_csv(ROOT / "data" / "clean" / "split.csv")
    ids = sorted(int(i) for i in sp.loc[sp["split"] == "validation", "ID"])
    df = pd.read_parquet(ROOT / "data" / "clean" / "credit.parquet", columns=["ID"] + RAW_FIELDS,
                         filters=[("ID", "in", ids)]).sort_values("ID").reset_index(drop=True)
    assert sorted(df["ID"].astype(int)) == ids and not set(df.columns) & set(PROTECTED_FIELDS + ["default"])
    df.to_parquet(OUT, index=False)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps({"file": "validation_clients.parquet", "sha256": sha, "n_rows": len(df),
                                    "columns": list(df.columns), "split": "validation",
                                    "source": "data/clean/credit.parquet rows with split == validation in data/clean/split.csv"},
                                   indent=1), encoding="utf-8")
    print(sha, len(df))


if __name__ == "__main__":
    main()
