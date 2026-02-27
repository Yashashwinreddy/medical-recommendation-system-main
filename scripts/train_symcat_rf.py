import argparse
import json
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, top_k_accuracy_score

from symcat_kg import SymCatKnowledgeBase, discover_symcat_pkls


def _sample_rows_for_disease(
    disease: str,
    symptom_prob: Dict[str, float],
    symptom_index: Dict[str, int],
    samples: int,
    top_symptoms: int,
    rng: np.random.Generator,
    min_prob: float,
) -> Tuple[List[np.ndarray], List[str]]:
    items = [(s, float(p)) for s, p in symptom_prob.items() if float(p) >= float(min_prob)]
    items.sort(key=lambda x: x[1], reverse=True)
    if top_symptoms and top_symptoms > 0:
        items = items[:top_symptoms]
    if not items:
        return ([], [])

    X_rows: List[np.ndarray] = []
    y: List[str] = []

    for _ in range(int(samples)):
        v = np.zeros(len(symptom_index), dtype=np.uint8)
        chosen = 0
        for s, p in items:
            if rng.random() < float(p):
                idx = symptom_index.get(s)
                if idx is not None:
                    v[idx] = 1
                    chosen += 1
        if chosen == 0:
            # Ensure at least one symptom is present
            s0 = items[0][0]
            v[symptom_index[s0]] = 1
        X_rows.append(v)
        y.append(disease)

    return (X_rows, y)


def main():
    ap = argparse.ArgumentParser(description="Train RandomForest on SymCat-derived one-hot data")
    ap.add_argument("--symcat-dir", default=os.getenv("SYMCAT_DIR", "."), help="Directory containing SymCat .pkl files")
    ap.add_argument("--model-out", default=os.path.join("model", "symcat_rf.pkl"))
    ap.add_argument("--meta-out", default=os.path.join("model", "symcat_rf_meta.json"))
    ap.add_argument("--export-csv", default=None, help="Optional: export generated one-hot samples to CSV")
    ap.add_argument("--samples-per-disease", type=int, default=50)
    ap.add_argument("--top-symptoms-per-disease", type=int, default=80)
    ap.add_argument("--min-prob", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=300)
    args = ap.parse_args()

    pkl_paths = discover_symcat_pkls(args.symcat_dir, max_files=200)
    if not pkl_paths:
        raise SystemExit(f"No .pkl files found under: {args.symcat_dir}")

    kb = SymCatKnowledgeBase.from_pickles(pkl_paths)
    if not kb.disease_to_symptom_prob:
        raise SystemExit("Loaded SymCat pickles but extracted zero disease-symptom edges.")

    vocab = kb.symptoms
    symptom_index = {s: i for i, s in enumerate(vocab)}

    rng = np.random.default_rng(args.seed)
    X: List[np.ndarray] = []
    y: List[str] = []

    diseases = kb.diseases
    for d in diseases:
        rows, labels = _sample_rows_for_disease(
            disease=d,
            symptom_prob=kb.disease_to_symptom_prob.get(d, {}),
            symptom_index=symptom_index,
            samples=args.samples_per_disease,
            top_symptoms=args.top_symptoms_per_disease,
            rng=rng,
            min_prob=args.min_prob,
        )
        X.extend(rows)
        y.extend(labels)

    if not X:
        raise SystemExit("No training rows generated. Try lowering --min-prob or increasing --top-symptoms-per-disease.")

    X_arr = np.stack(X, axis=0)
    y_arr = np.array(y, dtype=object)

    X_train, X_test, y_train, y_test = train_test_split(
        X_arr,
        y_arr,
        test_size=0.2,
        random_state=args.seed,
        stratify=y_arr,
    )

    # Use DataFrame to preserve feature names inside sklearn model
    X_train_df = pd.DataFrame(X_train, columns=vocab)
    X_test_df = pd.DataFrame(X_test, columns=vocab)

    if args.export_csv:
        os.makedirs(os.path.dirname(args.export_csv) or ".", exist_ok=True)
        df_all = pd.DataFrame(X_arr, columns=vocab)
        df_all.insert(0, "disease", y_arr)
        df_all.to_csv(args.export_csv, index=False)
        print(f"Exported one-hot samples: {args.export_csv}")

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train_df, y_train)

    proba = clf.predict_proba(X_test_df)
    classes = list(clf.classes_)
    y_true_idx = np.array([classes.index(x) for x in y_test], dtype=int)

    top1 = float(top_k_accuracy_score(y_true_idx, proba, k=1, labels=list(range(len(classes)))))
    top3 = float(top_k_accuracy_score(y_true_idx, proba, k=min(3, len(classes)), labels=list(range(len(classes)))))
    print(f"Top-1 accuracy: {top1:.3f}")
    print(f"Top-3 accuracy: {top3:.3f}")

    # Optional: compact report on a subset of classes for sanity; full report is too large for SymCat
    y_pred = clf.predict(X_test_df)
    print(classification_report(y_test[:200], y_pred[:200], zero_division=0))

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(clf, f)

    meta = {
        "symcat_dir": os.path.abspath(args.symcat_dir),
        "pkl_files_used": [os.path.abspath(p) for p in pkl_paths],
        "feature_symptoms": vocab,
        "classes": classes,
        "samples_per_disease": int(args.samples_per_disease),
        "top_symptoms_per_disease": int(args.top_symptoms_per_disease),
        "min_prob": float(args.min_prob),
        "seed": int(args.seed),
        "n_estimators": int(args.n_estimators),
    }
    with open(args.meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Saved model: {args.model_out}")
    print(f"Saved metadata: {args.meta_out}")


if __name__ == "__main__":
    main()

