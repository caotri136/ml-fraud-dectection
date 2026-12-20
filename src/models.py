"""
src/models.py
-------------
Các hàm huấn luyện 3 model đã được tune cho bài toán ML (LightGBM,
Random Forest, Logistic Regression), đóng gói lại từ notebook
02_baseline_and_cv.ipynb, 03_hyperparameter_tuning.ipynb,
03b_tuning_random_forest.ipynb, 03c_tuning_logistic_regression.ipynb.

Mỗi hàm train_* nhận params tùy chọn — nếu không truyền, dùng mặc định
là bộ tham số TỐT NHẤT đã tìm được qua Optuna/grid search, để dễ dùng
lại nhanh mà không cần tune lại từ đầu.

Cách dùng (trong notebook):

    import sys
    sys.path.append("../src")
    from models import train_lightgbm, train_random_forest, train_logistic_regression

    model = train_lightgbm(X_train, y_train)
"""

import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# Bộ tham số tốt nhất đã tìm được qua Optuna (03_hyperparameter_tuning.ipynb)
# + kết luận từ 04_imbalance_strategies.ipynb: KHÔNG dùng scale_pos_weight
# (scale_pos_weight=1 cho PR-AUC cao nhất, xem phần thảo luận trong báo cáo)
BEST_LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.0640257121531486,
    "num_leaves": 114,
    "max_depth": 12,
    "min_child_samples": 41,
    "subsample": 0.9135926021828076,
    "colsample_bytree": 0.688440545773036,
    "reg_alpha": 0.021242985932029442,
    "reg_lambda": 0.4027596107167034,
    "scale_pos_weight": 1.0,
}

# Bộ tham số tốt nhất của Random Forest (03b_tuning_random_forest.ipynb)
BEST_RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 18,
    "min_samples_split": 7,
    "min_samples_leaf": 19,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

# Bộ tham số tốt nhất của Logistic Regression (03c_tuning_logistic_regression.ipynb)
BEST_LR_PARAMS = {
    "C": 10.0,
    "class_weight": None,
}


def train_lightgbm(X_train, y_train, params: dict = None) -> LGBMClassifier:
    """
    Train LightGBM. Nếu không truyền params, dùng BEST_LGBM_PARAMS
    (kết quả tune tốt nhất, PR-AUC Val = 0.6223 khi scale_pos_weight=1).
    """
    params = params or BEST_LGBM_PARAMS
    model = LGBMClassifier(**params, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, params: dict = None) -> RandomForestClassifier:
    """
    Train Random Forest. Nếu không truyền params, dùng BEST_RF_PARAMS
    (kết quả tune tốt nhất, PR-AUC Val = 0.4786).
    """
    params = params or BEST_RF_PARAMS
    model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train, params: dict = None) -> Pipeline:
    """
    Train Logistic Regression, có kèm StandardScaler trong Pipeline
    (Logistic Regression cần scale dữ liệu, khác với RF/LightGBM dựa
    trên cây quyết định nên không cần scale).

    Nếu không truyền params, dùng BEST_LR_PARAMS (PR-AUC Val = 0.4094).
    """
    params = params or BEST_LR_PARAMS
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**params, max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


def get_feature_importance(model, feature_cols: list, top_n: int = 15) -> pd.DataFrame:
    """
    Lấy feature importance (chỉ hỗ trợ LightGBM/Random Forest, không hỗ trợ
    Logistic Regression Pipeline — dùng hệ số thay thế nếu cần).
    """
    if hasattr(model, "booster_"):  # LightGBM
        importance = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, "feature_importances_"):  # Random Forest
        importance = model.feature_importances_
    else:
        raise ValueError("Model này không hỗ trợ feature_importances_ trực tiếp.")

    df = pd.DataFrame({"feature": feature_cols, "importance": importance})
    return df.sort_values("importance", ascending=False).head(top_n)


def save_model(model, path: str, **extra_info):
    """
    Lưu model kèm theo thông tin bổ sung (best_params, feature_cols,
    cv_pr_auc, val_pr_auc, v.v.) vào 1 file joblib duy nhất.
    """
    payload = {"model": model, **extra_info}
    joblib.dump(payload, path)
    print(f"[save_model] Đã lưu tại: {path}")


def load_model(path: str) -> dict:
    """Nạp lại model + thông tin đã lưu bằng save_model()."""
    return joblib.load(path)


if __name__ == "__main__":
    # test nhanh với dữ liệu giả, không cần data thật
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=2000, n_features=20, weights=[0.95, 0.05], random_state=42
    )
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
    y = pd.Series(y)

    lgbm = train_lightgbm(X, y, params={"n_estimators": 50})
    rf = train_random_forest(X, y, params={"n_estimators": 50, "max_depth": 5})
    lr = train_logistic_regression(X, y, params={"C": 1.0, "class_weight": None})

    print("Test OK — cả 3 model train thành công trên dữ liệu giả.")