"""Data Storm 5.0: predict each customer's cluster category (1-6) from their sales.

The notebook's steps as one script you can run again:

    python pipeline.py train.csv test.csv --out submission.csv

1. Clean the training data (same rules as the notebook).
2. Check a Random Forest on a held-out 20% split and print the accuracy.
3. Train on all rows and write the submission CSV (Customer_ID, cluster_category).
"""
from __future__ import annotations

import argparse

import pandas as pd

SALES = ["luxury_sales", "fresh_sales", "dry_sales"]
CATEGORICAL = ["outlet_city"]
ID, TARGET = "Customer_ID", "cluster_category"
VALID_CLASSES = range(1, 7)


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook cleaning, in one place.

    - fixes the 'cluster_catgeory' typo in the column name
    - turns sales into numbers (text such as 'abc' becomes empty)
    - keeps only rows whose cluster_category is a whole number from 1 to 6
    - drops rows with no Customer_ID or outlet_city
    The notebook dropped empty rows *before* converting sales to numbers, so
    bad text left new gaps; those gaps are now filled later by the model's
    imputer, the same way as in the notebook's model step.
    """
    df = df.rename(columns={"cluster_catgeory": TARGET}).copy()
    df = df.dropna(subset=[ID, "outlet_city"])
    df[ID] = pd.to_numeric(df[ID], errors="coerce")
    df = df.dropna(subset=[ID])
    df[ID] = df[ID].astype(int)
    for col in SALES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].isin(list(VALID_CLASSES))].copy()
    df[TARGET] = df[TARGET].astype(int)
    df["outlet_city"] = df["outlet_city"].astype(str).str.strip()
    return df.reset_index(drop=True)


def clean_test(df: pd.DataFrame) -> pd.DataFrame:
    """Test rows are never dropped (every customer needs a prediction)."""
    df = df.copy()
    for col in SALES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["outlet_city"] = df["outlet_city"].astype(str).str.strip()
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID, TARGET)]


def build_model(numeric: list[str], random_state: int = 42):
    """Impute -> one-hot city -> Random Forest, as a single sklearn Pipeline.

    One Pipeline means the test data gets exactly the same steps as the
    training data (the notebook repeated them by hand).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=random_state)
    return Pipeline([("pre", pre), ("model", model)])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("train_csv")
    p.add_argument("test_csv", nargs="?")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--sample", type=float, default=1.0, help="fraction of training rows to use (e.g. 0.1 for speed)")
    args = p.parse_args(argv)

    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    train = clean_train(pd.read_csv(args.train_csv))
    if args.sample < 1:
        train = train.sample(frac=args.sample, random_state=42)
    features = feature_columns(train)
    numeric = [c for c in features if c not in CATEGORICAL]
    print(f"Training rows after cleaning: {len(train):,}")

    X, y = train[features], train[TARGET]
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = build_model(numeric).fit(X_tr, y_tr)
    pred = model.predict(X_val)
    print(f"Validation accuracy: {accuracy_score(y_val, pred):.4f}")
    print(classification_report(y_val, pred, digits=3))

    if args.test_csv:
        test = clean_test(pd.read_csv(args.test_csv))
        final = build_model(numeric).fit(X, y)
        out = pd.DataFrame({ID: test[ID], TARGET: final.predict(test[features])})
        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out):,} predictions to {args.out}")


if __name__ == "__main__":
    main()
