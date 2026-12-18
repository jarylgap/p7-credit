---
name: data-pipeline
description: How to download, clean, document and split the UCI Default of Credit Card Clients data (id 350) for P7. Used by data-engineer for gate G1. Not for modelling or app work.
---
# Data pipeline (G1)

1. **Download** with `ucimlrepo.fetch_ucirepo(id=350)`; save untouched to `data/raw/` (parquet + the metadata as JSON). Code in `src/data.py`.
2. **Clean** into `data/clean/credit.parquet`:
   - Keep the original `ID` column as the row key.
   - Label = `default payment next month` → rename `default`.
   - Undocumented codes: EDUCATION 0,5,6 → 4 (other); MARRIAGE 0 → 3 (other). PAY_* values -2 and 0 are kept as categories, not errors. Record every recode in the dictionary.
   - No feature may use October 2005 information. All features are Apr–Sep 2005 (PAY_0..PAY_6, BILL_AMT1..6, PAY_AMT1..6, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE).
   - Derived features only from the same row's Apr–Sep values (no cross-row statistics here; those are fitted in modelling on train).
3. **Data dictionary** → run folder `data_dictionary.csv`: column, type, meaning, allowed values, recodes, `protected` flag (True for SEX, AGE, EDUCATION, MARRIAGE).
4. **Split**: `train_test_split` twice, stratified on `default`, `random_state=42`: 60% train, 20% validation, 20% test. Write `data/clean/split.csv` (`ID`, `split`) and `split_manifest.json` in the run folder with row counts, default rates and a SHA-256 of the sorted test IDs.
5. Report back: files, counts, default rate per split (should be ≈22.1% in each).

Why the split is not by time: the data is one cross-section (features Apr–Sep 2005, label Oct 2005), so CLAUDE.md rule 2 applies the stratified split.
