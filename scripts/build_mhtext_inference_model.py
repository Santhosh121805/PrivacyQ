"""Build one MHText classical inference bundle from the development split.

This script is intentionally not a model-selection tool. Hyperparameters are
fixed CLI arguments and are re-used verbatim; hold-out and quarantine rows are
never loaded into model fitting or preprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.m1_data.mhtext import CLASSES_3, CLASSES_4  # noqa: E402
from src.m10_exp.common import load_config  # noqa: E402


def training_rows_hash(table: pd.DataFrame) -> str:
    columns = ["text", "status", "split"]
    payload = table[columns].to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def feature_matrix(fdir: Path, rows: np.ndarray) -> tuple[np.ndarray, list[str]]:
    pooled = np.asarray(np.load(fdir / "pooled.npy", mmap_mode="r")[rows])
    sent = np.asarray(np.load(fdir / "sentence_mean_max.npy", mmap_mode="r")[rows])
    emo = np.asarray(np.load(fdir / "emotion.npy", mmap_mode="r")[rows])
    d = pooled.shape[1]
    names = (
        [f"emb_pooled_{i:03d}" for i in range(d)]
        + [f"emb_sent_mean_{i:03d}" for i in range(d)]
        + [f"emb_sent_max_{i:03d}" for i in range(d)]
        + [f"emotion_{i}" for i in range(emo.shape[1])]
    )
    X = np.concatenate([pooled, sent, emo], axis=1)
    return X, names


def selected_parameters(model_name: str, cfg: dict) -> dict[str, float | int]:
    """Use parameters selected in the existing phase-3 folds; validate the config grid."""
    models = cfg["models"]
    if model_name == "logreg":
        chosen = {"C": 0.01}
        candidates = {"C": models["logreg"]["grid"]["C"]}
    else:
        chosen = {"max_depth": 4, "learning_rate": 0.1}
        candidates = models["xgboost"]["grid"]
    for name, value in chosen.items():
        if value not in candidates[name]:
            raise ValueError(
                f"Previously selected {model_name} parameter {name}={value} "
                f"is absent from the config grid {candidates[name]}"
            )
    return chosen


def make_model(model_name: str, task: str, seed: int, parameters: dict):
    if task in ("4class", "3class"):
        from src.m5_models.multiclass import MulticlassLogReg, MulticlassXGB

        model_type = MulticlassLogReg if model_name == "logreg" else MulticlassXGB
        return model_type(seed=seed, **parameters)
    if model_name == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=seed, **parameters
        )
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=1,
        random_state=seed,
        **parameters,
    )


def development_cv_auc(X: np.ndarray, y: np.ndarray, labels: list[str], task: str,
                       model_name: str, parameters: dict, seed: int) -> dict:
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    scores = []
    for fold_number, (train, validation) in enumerate(splitter.split(X, y)):
        repeat, fold = divmod(fold_number, 5)
        fold_seed = seed + 1000 * repeat + fold
        scaler = StandardScaler().fit(X[train])
        X_train = np.nan_to_num(scaler.transform(X[train]))
        X_validation = np.nan_to_num(scaler.transform(X[validation]))
        model = make_model(model_name, task, fold_seed, parameters).fit(X_train, y[train])
        probabilities = (
            model.class_scores(X_validation)
            if hasattr(model, "class_scores")
            else model.predict_proba(X_validation)
        )
        if task == "depression_vs_suicidal":
            score = roc_auc_score(y[validation], probabilities[:, 1])
        else:
            score = roc_auc_score(
                y[validation],
                probabilities,
                labels=np.arange(len(labels)),
                multi_class="ovr",
                average="macro",
            )
        scores.append(float(score))
    return {
        "protocol": "3x5 repeated stratified CV on development rows; fixed selected parameters; no tuning",
        "metric": "macro_roc_auc",
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "fold_scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/mhtext_phase3.yaml")
    parser.add_argument("--model", required=True, choices=("logreg", "xgboost"))
    parser.add_argument("--task", required=True, choices=("4class", "3class", "depression_vs_suicidal"))
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve()
    cfg = load_config(config_path)
    processed = (ROOT / cfg["data"]["processed"]).resolve()
    features = (ROOT / cfg["data"]["features_dir"]).resolve()
    if not processed.exists():
        raise SystemExit(f"Processed MHText development data missing: {processed}")
    if not features.exists():
        raise SystemExit(
            f"Frozen MHText features missing: {features}. Run scripts/build_mhtext_features.py first."
        )

    table = pd.read_csv(processed)
    dev_mask = table["split"].eq("dev")

    if args.task == "4class":
        labels = list(CLASSES_4)
        in_task = dev_mask & table["status"].isin(CLASSES_4)
        y = table.loc[in_task, "status"].map(CLASSES_4).to_numpy(dtype=int)
    elif args.task == "3class":
        labels = list(CLASSES_3)
        in_task = dev_mask & table["status"].isin(CLASSES_3)
        y = table.loc[in_task, "status"].map(CLASSES_3).to_numpy(dtype=int)
    else:
        labels = ["Depression", "Suicidal"]
        in_task = dev_mask & table["status"].isin(labels)
        y = table.loc[in_task, "status"].map({"Depression": 0, "Suicidal": 1}).to_numpy(dtype=int)

    positions = np.flatnonzero(in_task.to_numpy())
    X_dev, feature_names = feature_matrix(features, positions)
    training_table = table.loc[in_task].copy()
    training_hash = training_rows_hash(training_table)

    seed = int(cfg["project"]["seed"])
    parameters = selected_parameters(args.model, cfg)
    cv_auc = development_cv_auc(X_dev, y, labels, args.task, args.model, parameters, seed)
    scaler = StandardScaler().fit(X_dev)
    X_fit = np.nan_to_num(scaler.transform(X_dev))
    model = make_model(args.model, args.task, seed, parameters).fit(X_fit, y)

    bundle = {
        "model": model,
        "label_order": labels,
        "task": args.task,
        "feature_list": feature_names,
        "config_path": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "feature_config_path": "configs/mhtext_phase2.yaml",
        "seed": seed,
        "training_split": "dev",
        "training_population": f"MHText Phase 1 development rows in task {args.task}",
        "training_row_count": int(len(training_table)),
        "training_rows_hash": training_hash,
        "selected_model_parameters": parameters,
        "development_cv": cv_auc,
        "scaler": scaler,
        "pca": None,
    }
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output = models_dir / f"mhtext_{args.task}_{args.model}.pkl"
    with output.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({
        "bundle": str(output.relative_to(ROOT)).replace("\\", "/"),
        "task": args.task,
        "model": args.model,
        "training_rows": int(len(training_table)),
        "training_rows_hash": training_hash,
        "development_cv_macro_auc_mean": cv_auc["mean"],
        "development_cv_macro_auc_std": cv_auc["std"],
        "held_out_rows_touched": 0,
    }))


if __name__ == "__main__":
    main()
