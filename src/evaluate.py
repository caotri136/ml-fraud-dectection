"""
src/evaluate.py
----------------
Các hàm đánh giá model dùng chung: tính metric, tìm threshold tối ưu
theo 2 tiêu chí khác nhau (Youden's J và F1), và so sánh nhiều model.

Cách dùng (trong notebook):

    import sys
    sys.path.append("../src")
    from evaluate import evaluate_predictions, find_youden_threshold, find_f1_optimal_threshold

    proba = model.predict_proba(X_val)[:, 1]
    metrics = evaluate_predictions(y_val, proba, threshold=0.5)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, roc_curve, precision_recall_curve,
    precision_score, recall_score, f1_score,
)


def find_youden_threshold(y_true, proba) -> float:
    """
    Tìm threshold tối đa hóa J = TPR - FPR (Youden's J Statistic).

    Lưu ý: threshold này tối ưu cho việc CÂN BẰNG giữa tỷ lệ bắt đúng
    (TPR) và tỷ lệ báo nhầm (FPR) — trên dữ liệu mất cân bằng nặng,
    threshold này thường RẤT THẤP (ưu tiên recall cao, chấp nhận nhiều
    false positive). Không nên nhầm đây là threshold tối ưu cho F1.
    """
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return thresholds[best_idx]


def find_f1_optimal_threshold(y_true, proba) -> float:
    """
    Tìm threshold tối đa hóa trực tiếp F1-score.

    Khác với Youden's J, threshold này thường cao hơn nhiều (ví dụ
    0.24 so với 0.016 của Youden's J trên bộ dữ liệu này), vì nó ưu
    tiên sự CÂN BẰNG giữa Precision và Recall thay vì giữa TPR và FPR.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores[:-1])  # bỏ điểm cuối, không có threshold tương ứng
    return thresholds[best_idx]


def evaluate_predictions(y_true, proba, threshold: float = 0.5) -> dict:
    """
    Tính đầy đủ các metric quan trọng tại 1 threshold cụ thể.

    PR-AUC và ROC-AUC không phụ thuộc threshold (đo chất lượng xếp
    hạng/ranking của model); Precision/Recall/F1 phụ thuộc threshold
    (đo chất lượng quyết định thực tế tại ngưỡng đó).
    """
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def compare_models(model_results: dict) -> pd.DataFrame:
    """
    So sánh nhiều model cùng lúc.

    Tham số:
        model_results: dict dạng {"Tên model": {"y_true":..., "proba":...}}

    Trả về DataFrame đã sắp xếp theo PR-AUC giảm dần, mỗi model được
    đánh giá tại threshold tối ưu F1 của chính nó.
    """
    rows = []
    for name, data in model_results.items():
        y_true, proba = data["y_true"], data["proba"]
        best_thresh = find_f1_optimal_threshold(y_true, proba)
        metrics = evaluate_predictions(y_true, proba, threshold=best_thresh)
        rows.append({"model": name, **metrics})

    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def classify_result_type(y_true, pred) -> pd.Series:
    """
    Gán nhãn TP/TN/FP/FN cho từng dòng — dùng cho error analysis
    (xem notebook 05_interpretation_error_analysis.ipynb).
    """
    y_true = pd.Series(y_true).reset_index(drop=True)
    pred = pd.Series(pred).reset_index(drop=True)

    conditions = [
        (y_true == 1) & (pred == 1),
        (y_true == 0) & (pred == 0),
        (y_true == 0) & (pred == 1),
        (y_true == 1) & (pred == 0),
    ]
    choices = ["TP", "TN", "FP", "FN"]
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=y_true.index)


if __name__ == "__main__":
    # test nhanh với dữ liệu giả
    np.random.seed(42)
    y_true = np.random.choice([0, 1], size=1000, p=[0.95, 0.05])
    proba = np.clip(y_true * 0.6 + np.random.normal(0, 0.2, size=1000), 0, 1)

    youden_t = find_youden_threshold(y_true, proba)
    f1_t = find_f1_optimal_threshold(y_true, proba)
    print(f"Youden's J threshold: {youden_t:.4f}")
    print(f"F1-optimal threshold: {f1_t:.4f}")

    metrics = evaluate_predictions(y_true, proba, threshold=f1_t)
    print("Metrics tại threshold F1-optimal:", metrics)

    result_types = classify_result_type(y_true, (proba >= f1_t).astype(int))
    print(result_types.value_counts())

    print("Test OK.")