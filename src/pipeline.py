import os
import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

PARADIGM_MAP = {
    "Bagging": "Bagging",
    "Random Forest": "Bagging",
    "Extra Trees": "Bagging",
    "AdaBoost": "Boosting",
    "Gradient Boosting": "Boosting",
    "XGBoost": "Boosting",
    "Stacking": "Stacking",
}


def load_all_datasets(raw_dir="data/raw"):
    """Load and standardize target labels across all 6 organ datasets."""
    datasets = {}

    # 1. Heart Disease (5-cohort combined)
    df_heart = pd.read_csv(os.path.join(raw_dir, "heart_disease.csv"))
    datasets["Heart Disease"] = {
        "df": df_heart,
        "target": "target",
        "organ": "Heart",
        "task": "binary",
    }

    # 2. Liver Disease (ILPD - headerless)
    ilpd_cols = [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphotase", "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
        "Albumin_and_Globulin_Ratio", "Dataset",
    ]
    df_liver = pd.read_csv(os.path.join(raw_dir, "ilpd_liver.csv"), header=None, names=ilpd_cols)
    df_liver["Dataset"] = df_liver["Dataset"].map({1: 1, 2: 0})
    datasets["Liver Disease (ILPD)"] = {
        "df": df_liver,
        "target": "Dataset",
        "organ": "Liver",
        "task": "binary",
    }

    # 3. Chronic Kidney Disease (CKD)
    df_ckd = pd.read_csv(os.path.join(raw_dir, "ckd_kidney.csv"))
    for col in df_ckd.select_dtypes(include="object").columns:
        df_ckd[col] = df_ckd[col].astype(str).str.strip().replace({"nan": np.nan, "?": np.nan})
    df_ckd["class"] = df_ckd["class"].map({"ckd": 1, "notckd": 0})
    datasets["Kidney Disease (CKD)"] = {
        "df": df_ckd,
        "target": "class",
        "organ": "Kidney",
        "task": "binary",
    }

    # 4. Pima Indians Diabetes
    df_pima = pd.read_csv(os.path.join(raw_dir, "pima_diabetes.csv"))
    df_pima["class"] = df_pima["class"].map({"tested_positive": 1, "tested_negative": 0})
    datasets["Diabetes (Pima)"] = {
        "df": df_pima,
        "target": "class",
        "organ": "Diabetes",
        "task": "binary",
    }

    # 5. Early-Stage Diabetes Risk Prediction
    df_early = pd.read_csv(os.path.join(raw_dir, "early_stage_diabetes.csv"))
    df_early["class"] = df_early["class"].map({"Positive": 1, "Negative": 0})
    datasets["Diabetes (Early-Stage)"] = {
        "df": df_early,
        "target": "class",
        "organ": "Diabetes",
        "task": "binary",
    }

    # 6. Skin Disease (Dermatology - 6 classes, 0-indexed)
    df_skin = pd.read_csv(os.path.join(raw_dir, "dermatology_skin.csv"))
    df_skin["class"] = df_skin["class"].astype(int) - 1
    datasets["Skin Disease (Dermatology)"] = {
        "df": df_skin,
        "target": "class",
        "organ": "Skin",
        "task": "multiclass",
    }

    return datasets


def audit_datasets(raw_datasets):
    """Compute structural quality audit metrics across all loaded datasets."""
    rows = []
    for name, meta in raw_datasets.items():
        df = meta["df"]
        tcol = meta["target"]
        vc = df[tcol].value_counts().to_dict()
        if meta["task"] == "binary":
            pos_pct = 100.0 * (df[tcol] == 1).mean()
            balance_str = f"{pos_pct:.1f}% Pos / {100 - pos_pct:.1f}% Neg"
        else:
            balance_str = f"6 classes (min={min(vc.values())}, max={max(vc.values())})"
        rows.append({
            "Dataset": name,
            "Organ": meta["organ"],
            "Task": meta["task"].title(),
            "Rows": df.shape[0],
            "Features": df.shape[1] - 1,
            "Missing Values": int(df.isnull().sum().sum()),
            "Exact Duplicates": int(df.duplicated().sum()),
            "Target Distribution": balance_str,
        })
    return pd.DataFrame(rows)


def prepare_organ_dataset(name, meta, test_size=0.20, random_state=RANDOM_STATE):
    """Apply organ-specific cleaning, feature engineering, and leakage-free splitting."""
    df = meta["df"].copy()
    tcol = meta["target"]

    if name == "Heart Disease":
        df = df.drop_duplicates().reset_index(drop=True)
        for col in ["resting bp s", "cholesterol"]:
            df.loc[df[col] == 0, col] = np.nan
        df["age_hr_ratio"] = df["age"] / (df["max heart rate"] + 1e-5)
        df["bp_chol_index"] = df["resting bp s"] * df["cholesterol"] / 1000.0

    elif name == "Liver Disease (ILPD)":
        df = df.drop_duplicates().reset_index(drop=True)
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
        df["Bilirubin_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + 1e-5)
        df["AST_ALT_Ratio"] = df["Aspartate_Aminotransferase"] / (df["Alamine_Aminotransferase"] + 1e-5)
        for col in [
            "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
            "Alamine_Aminotransferase", "Aspartate_Aminotransferase",
        ]:
            df[col] = np.log1p(df[col].clip(lower=0))

    elif name == "Kidney Disease (CKD)":
        num_like = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]
        for col in num_like:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    elif name == "Diabetes (Pima)":
        for col in ["plas", "pres", "skin", "insu", "mass"]:
            df.loc[df[col] == 0, col] = np.nan
        df["glucose_bmi"] = df["plas"] * df["mass"] / 100.0
        df["age_preg_ratio"] = df["age"] / (df["preg"] + 1.0)

    elif name == "Diabetes (Early-Stage)":
        for col in df.columns:
            if col != tcol and df[col].dtype == "object":
                df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})

    X = df.drop(columns=[tcol])
    y = df[tcol].astype(int)

    # Stratified split strictly before imputation, encoding, scaling, or SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    if num_cols:
        num_imp = SimpleImputer(strategy="median")
        X_train[num_cols] = num_imp.fit_transform(X_train[num_cols])
        X_test[num_cols] = num_imp.transform(X_test[num_cols])

    if cat_cols:
        cat_imp = SimpleImputer(strategy="most_frequent")
        X_train[cat_cols] = cat_imp.fit_transform(X_train[cat_cols])
        X_test[cat_cols] = cat_imp.transform(X_test[cat_cols])
        X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=float)
        X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True, dtype=float)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    scaler = StandardScaler()
    feature_names = X_train.columns.tolist()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names, index=X_train.index)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=feature_names, index=X_test.index)

    smote_applied = False
    if meta["task"] == "binary":
        min_ratio = min((y_train == 0).mean(), (y_train == 1).mean())
        if min_ratio < 0.40:
            smote = SMOTE(random_state=random_state)
            X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
            smote_applied = True
        else:
            X_train_res, y_train_res = X_train_sc, y_train
    else:
        X_train_res, y_train_res = X_train_sc, y_train

    return {
        "X_train": X_train_res,
        "y_train": y_train_res,
        "X_test": X_test_sc,
        "y_test": y_test,
        "feature_names": feature_names,
        "task": meta["task"],
        "organ": meta["organ"],
        "smote_applied": smote_applied,
    }


def get_tuned_ensembles(X_tr, y_tr, task, random_state=RANDOM_STATE):
    """Tune 6 ensemble classifiers via 5-fold Stratified GridSearchCV and build Stacking."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    models = {}

    models["Bagging"] = GridSearchCV(
        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=random_state), random_state=random_state),
        {"n_estimators": [50, 100], "max_samples": [0.8, 1.0]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    models["Random Forest"] = GridSearchCV(
        RandomForestClassifier(random_state=random_state),
        {"n_estimators": [100, 200], "max_depth": [None, 8, 12]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    models["Extra Trees"] = GridSearchCV(
        ExtraTreesClassifier(random_state=random_state),
        {"n_estimators": [100, 200], "max_depth": [None, 10]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    models["AdaBoost"] = GridSearchCV(
        AdaBoostClassifier(random_state=random_state),
        {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    models["Gradient Boosting"] = GridSearchCV(
        GradientBoostingClassifier(random_state=random_state),
        {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    xgb_eval = "mlogloss" if task == "multiclass" else "logloss"
    models["XGBoost"] = GridSearchCV(
        XGBClassifier(random_state=random_state, eval_metric=xgb_eval, n_jobs=1),
        {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    ).fit(X_tr, y_tr).best_estimator_

    stack = StackingClassifier(
        estimators=[
            ("rf", models["Random Forest"]),
            ("xgb", models["XGBoost"]),
            ("et", models["Extra Trees"]),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    stack.fit(X_tr, y_tr)
    models["Stacking"] = stack
    return models


def evaluate_all_datasets(prepared_data):
    """Train, tune, and evaluate all 7 ensembles across every prepared dataset."""
    results_rows = []
    trained_artifacts = {}

    for ds_name, data in prepared_data.items():
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_te, y_te = data["X_test"], data["y_test"]
        task = data["task"]

        models = get_tuned_ensembles(X_tr, y_tr, task)
        trained_artifacts[ds_name] = {"models": models, "roc": {}, "pr": {}, "cm": {}}

        for m_name, model in models.items():
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)
            acc = accuracy_score(y_te, y_pred)

            if task == "binary":
                prec = precision_score(y_te, y_pred, zero_division=0)
                rec = recall_score(y_te, y_pred, zero_division=0)
                f1 = f1_score(y_te, y_pred, zero_division=0)
                roc_auc = roc_auc_score(y_te, y_prob[:, 1])
                auprc = average_precision_score(y_te, y_prob[:, 1])
                fpr, tpr, _ = roc_curve(y_te, y_prob[:, 1])
                pr_p, pr_r, _ = precision_recall_curve(y_te, y_prob[:, 1])
                trained_artifacts[ds_name]["roc"][m_name] = (fpr, tpr, roc_auc)
                trained_artifacts[ds_name]["pr"][m_name] = (pr_r, pr_p, auprc)
            else:
                prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
                rec = recall_score(y_te, y_pred, average="macro", zero_division=0)
                f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
                roc_auc = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")
                y_te_bin = label_binarize(y_te, classes=np.unique(y_te))
                auprc = average_precision_score(y_te_bin, y_prob, average="macro")

                all_fpr = np.linspace(0, 1, 100)
                mean_tpr = np.zeros_like(all_fpr)
                for c_idx in range(y_te_bin.shape[1]):
                    c_fpr, c_tpr, _ = roc_curve(y_te_bin[:, c_idx], y_prob[:, c_idx])
                    mean_tpr += np.interp(all_fpr, c_fpr, c_tpr)
                mean_tpr /= y_te_bin.shape[1]
                trained_artifacts[ds_name]["roc"][m_name] = (all_fpr, mean_tpr, roc_auc)

                # Micro-averaged PR curve for clean multiclass visualization
                pr_p, pr_r, _ = precision_recall_curve(y_te_bin.ravel(), y_prob.ravel())
                trained_artifacts[ds_name]["pr"][m_name] = (pr_r, pr_p, auprc)

            trained_artifacts[ds_name]["cm"][m_name] = confusion_matrix(y_te, y_pred)
            results_rows.append({
                "Dataset": ds_name,
                "Organ": data["organ"],
                "Model": m_name,
                "Paradigm": PARADIGM_MAP[m_name],
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
                "AUPRC": round(auprc, 4),
            })

    return pd.DataFrame(results_rows), trained_artifacts
