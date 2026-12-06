"""CLI runner to reproduce the entire 6-dataset, 7-ensemble benchmark."""

import os
from src.pipeline import (
    audit_datasets,
    evaluate_all_datasets,
    load_all_datasets,
    prepare_organ_dataset,
)


def main():
    raw_dir = os.path.join("data", "raw")
    proc_dir = os.path.join("data", "processed")
    os.makedirs(proc_dir, exist_ok=True)

    print("1. Loading and auditing 6 organ datasets...")
    raw_datasets = load_all_datasets(raw_dir)
    audit_df = audit_datasets(raw_datasets)
    audit_df.to_csv(os.path.join(proc_dir, "dataset_audit.csv"), index=False)

    print("2. Preparing leakage-free train/test splits...")
    prepared_data = {}
    for name, meta in raw_datasets.items():
        res = prepare_organ_dataset(name, meta)
        prepared_data[name] = res
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        res["X_train"].assign(target=res["y_train"].values).to_csv(
            os.path.join(proc_dir, f"{slug}_train.csv"), index=False
        )
        res["X_test"].assign(target=res["y_test"].values).to_csv(
            os.path.join(proc_dir, f"{slug}_test.csv"), index=False
        )

    print("3. Tuning and evaluating 7 ensembles across all datasets (42 experiments)...")
    results_df, _ = evaluate_all_datasets(prepared_data)
    results_df.to_csv(os.path.join(proc_dir, "benchmark_results.csv"), index=False)

    best_df = (
        results_df.sort_values(["F1-Score", "ROC-AUC"], ascending=False)
        .groupby("Dataset", as_index=False)
        .first()
    )
    best_df.to_csv(os.path.join(proc_dir, "best_per_dataset.csv"), index=False)

    paradigm_df = (
        results_df.groupby("Paradigm")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "AUPRC"]]
        .mean()
        .round(4)
    )
    paradigm_df.to_csv(os.path.join(proc_dir, "paradigm_summary.csv"))

    print("\n=== Best Model per Dataset ===")
    print(best_df[["Dataset", "Model", "Accuracy", "Recall", "F1-Score", "ROC-AUC"]].to_string(index=False))
    print("\n=== Paradigm Means ===")
    print(paradigm_df.to_string())


if __name__ == "__main__":
    main()
