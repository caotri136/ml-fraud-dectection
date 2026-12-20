# Fraud Detection — Machine Learning Project

Dự án học máy cá nhân xây dựng và đánh giá quy trình phát hiện gian lận giao dịch thẻ tín dụng trên bộ dữ liệu [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Kaggle), tập trung vào ba trọng tâm: **tinh chỉnh siêu tham số có hệ thống** (Optuna), **khảo sát định lượng các chiến lược xử lý mất cân bằng lớp**, và **diễn giải mô hình** bằng Feature Importance kết hợp SHAP.

> **Disclosure**: Phần tiền xử lý dữ liệu (xử lý giá trị thiếu, mã hóa thuộc tính, xây dựng đặc trưng, chia tập theo thời gian) được kế thừa từ một dự án nhóm thực hiện song song cho học phần Khai phá dữ liệu, nhằm đảm bảo một nền tảng dữ liệu nhất quán. Toàn bộ phần tinh chỉnh mô hình, xử lý mất cân bằng và diễn giải kết quả trong repo này là đóng góp cá nhân, độc lập cho học phần Học máy.

---

## Mục lục

- [Giới thiệu bài toán](#giới-thiệu-bài-toán)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt môi trường](#cài-đặt-môi-trường)
- [Tải và chuẩn bị dữ liệu](#tải-và-chuẩn-bị-dữ-liệu)
- [Quy trình chạy (theo thứ tự)](#quy-trình-chạy-theo-thứ-tự)
- [Giải thuật tiền xử lý](#giải-thuật-tiền-xử-lý)
- [Mô hình và tinh chỉnh siêu tham số](#mô-hình-và-tinh-chỉnh-siêu-tham-số)
- [Chiến lược xử lý mất cân bằng](#chiến-lược-xử-lý-mất-cân-bằng)
- [Kết quả chính](#kết-quả-chính)
- [Diễn giải mô hình](#diễn-giải-mô-hình)
- [Hạn chế](#hạn-chế)
- [Giấy phép](#giấy-phép)

---

## Giới thiệu bài toán

Gian lận giao dịch thẻ tín dụng chỉ chiếm khoảng **3,5%** tổng số giao dịch trong bộ dữ liệu, nhưng gây tổn thất tài chính đáng kể nếu không được phát hiện. Bài toán được mô hình hóa như một bài toán **phân loại nhị phân mất cân bằng nặng**, trong đó:

- Một mô hình "lười" (luôn dự đoán "hợp lệ") vẫn đạt Accuracy ~96,5% nhưng vô dụng về mặt nghiệp vụ.
- Dữ liệu mang bản chất **chuỗi thời gian** (`TransactionDT`), nên việc chia tập và kiểm định chéo phải tôn trọng thứ tự thời gian để tránh rò rỉ thông tin tương lai.
- Chi phí sai số không đối xứng: bỏ sót 1 giao dịch gian lận (False Negative) thường tốn kém hơn báo nhầm 1 giao dịch hợp lệ (False Positive).

Dự án trả lời 4 câu hỏi nghiên cứu chính:
1. Sau khi tinh chỉnh công bằng, mô hình nào (Logistic Regression / Random Forest / LightGBM) xếp hạng gian lận tốt nhất?
2. Gán trọng số mạnh tay theo đúng tỷ lệ mất cân bằng thực tế có thực sự giúp ích?
3. Ngưỡng tối ưu F1 khác gì ngưỡng Youden's J?
4. Đặc trưng nào chi phối quyết định của mô hình, và mô hình sai ở đâu?

---

## Cấu trúc thư mục

```
fraud-detection/
├── data/
│   ├── raw/                  # Dữ liệu gốc tải từ Kaggle (KHÔNG commit lên Git)
│   └── processed/            # Dữ liệu đã qua tiền xử lý (train/val/test_clean.csv)
├── notebooks/
│   ├── 01_data_prep.ipynb                      # Tiền xử lý (kế thừa + xác minh)
│   ├── 02_baseline_and_cv.ipynb                # Baseline 3 mô hình
│   ├── 03_hyperparameter_tuning.ipynb          # Tune LightGBM (Optuna)
│   ├── 03b_tuning_random_forest.ipynb          # Tune Random Forest (Optuna)
│   ├── 03c_tuning_logistic_regression.ipynb    # Tune Logistic Regression (Grid Search)
│   ├── 04_imbalance_strategies.ipynb           # So sánh chiến lược xử lý mất cân bằng
│   └── 05_interpretation_error_analysis.ipynb  # SHAP + phân tích lỗi
├── src/
│   ├── load_data.py           # Nạp và merge dữ liệu, chia tập theo thời gian
│   ├── preprocessing.py       # Xử lý missing, mã hóa, feature engineering
│   ├── models.py              # Hàm train 3 mô hình với best params
│   └── evaluate.py            # Hàm tính metric, tìm ngưỡng, so sánh model
├── reports/
│   ├── figures/                # Biểu đồ xuất ra (SHAP summary, waterfall...)
│   ├── lgbm_tuned.joblib
│   ├── rf_tuned.joblib
│   ├── lr_tuned.joblib
│   └── final_champion_model.joblib
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Cài đặt môi trường

Yêu cầu Python 3.10+. Khuyến nghị dùng môi trường ảo (venv) để tránh xung đột package với hệ thống:

```bash
git clone https://github.com/caotri136/ml-fraud-dectection.git
cd ml-fraud-dectection

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**Trên Ubuntu/WSL mới (lỗi `externally-managed-environment`)**: bắt buộc phải tạo và kích hoạt venv như trên trước khi `pip install` — không cài trực tiếp vào Python hệ thống.

Các thư viện chính: `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `optuna`, `imbalanced-learn`, `shap`, `matplotlib`, `joblib`. Xem đầy đủ trong [`requirements.txt`](./requirements.txt).

---

## Tải và chuẩn bị dữ liệu

1. Truy cập trang competition: [https://www.kaggle.com/competitions/ieee-fraud-detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
2. Đăng nhập Kaggle, bấm **"I Understand and Accept"** ở tab **Rules** để được phép tải (nút Download chỉ hiện sau khi chấp nhận rules).
3. Tải về và giải nén, bạn sẽ có các file sau:
   - `train_transaction.csv`
   - `train_identity.csv`
   - (các file `test_*.csv` không dùng trong dự án này vì không có nhãn)
4. Đặt 2 file `train_transaction.csv` và `train_identity.csv` vào thư mục:

   ```
   data/raw/
   ```

5. Chạy notebook `01_data_prep.ipynb` để tạo ra dữ liệu đã xử lý trong `data/processed/` (`train_clean.csv`, `val_clean.csv`, `test_clean.csv`) — các notebook sau đều đọc từ thư mục này, **không đọc trực tiếp từ `data/raw/`**.

> Thư mục `data/` được liệt kê trong `.gitignore` — dữ liệu gốc và dữ liệu đã xử lý **không được commit lên GitHub** do dung lượng lớn và ràng buộc bản quyền của Kaggle.

---

## Quy trình chạy (theo thứ tự)

Mở các notebook trong `notebooks/` bằng Jupyter/VSCode theo đúng thứ tự số, chạy toàn bộ cell từ trên xuống:

| Thứ tự | Notebook | Nội dung | Đầu ra |
|---|---|---|---|
| 1 | `01_data_prep.ipynb` | Xử lý missing (Chi-square + Cramér's V), mã hóa, feature engineering, chia Train/Val/Test theo thời gian | `data/processed/*.csv` |
| 2 | `02_baseline_and_cv.ipynb` | Baseline Logistic Regression, Random Forest, LightGBM (cấu hình mặc định) | Kết quả PR-AUC baseline |
| 3 | `03_hyperparameter_tuning.ipynb` | Tune LightGBM bằng Optuna (50 trial, 5-fold TimeSeriesSplit) | `reports/lgbm_tuned.joblib` |
| 4 | `03b_tuning_random_forest.ipynb` | Tune Random Forest bằng Optuna (12 trial, 3-fold) | `reports/rf_tuned.joblib` |
| 5 | `03c_tuning_logistic_regression.ipynb` | Grid search Logistic Regression | `reports/lr_tuned.joblib` |
| 6 | `04_imbalance_strategies.ipynb` | So sánh 4 chiến lược xử lý mất cân bằng trên LightGBM | `reports/final_champion_model.joblib` |
| 7 | `05_interpretation_error_analysis.ipynb` | Feature Importance, SHAP, phân tích lỗi FP/FN | `reports/figures/*.png` |

**Lưu ý thời gian chạy**: bước tune LightGBM (notebook 03) mất khoảng **~3 giờ** (50 trial × 5 fold trên 475 đặc trưng); bước tune Random Forest (03b) khoảng **~40 phút**; bước grid search Logistic Regression (03c) khoảng **~45 phút**. Nên chạy trên máy có ít nhất 8GB RAM trống và chuẩn bị không gian lưu trữ cho các file `.joblib` (model đã train có thể nặng vài trăm MB).

---

## Giải thuật tiền xử lý

1. **Xử lý giá trị thiếu**: phân nhóm thuộc tính theo % giá trị thiếu (an toàn < 25%, nghi ngờ 25–75%, ứng viên loại bỏ ≥ 75%). Với nhóm nghi ngờ/ứng viên loại bỏ, kiểm định **Chi-square** + hệ số **Cramér's V** (ngưỡng ≥ 0,10) giữa trạng thái thiếu và nhãn `isFraud`, có hiệu chỉnh Bonferroni cho việc kiểm định nhiều cột. Thuộc tính có hiệu ứng ý nghĩa được giữ lại kèm cờ `_is_missing`; thuộc tính không có hiệu ứng bị loại bỏ hoàn toàn.
2. **Impute**: cột số dùng median, cột phân loại dùng hằng số `"missing"` — tham số chỉ được học từ tập Train, áp dụng nguyên trạng cho Validation/Test (tránh rò rỉ dữ liệu).
3. **Mã hóa**: `LabelEncoder` fit trên Train, giá trị lạ ở Val/Test được gán nhãn `"unknown"`.
4. **Feature Engineering**: `hour_of_day` (giờ trong ngày từ `TransactionDT`), `log_TransactionAmt` (giảm độ lệch phân bố số tiền), `card1_freq` (tần suất xuất hiện của thẻ, học từ Train).
5. **Chia tập**: sắp xếp theo `TransactionDT`, chia 70% Train / 15% Validation / 15% Test theo đúng thứ tự thời gian (không chia ngẫu nhiên).

Chi tiết cài đặt xem tại [`src/preprocessing.py`](./src/preprocessing.py).

---

## Mô hình và tinh chỉnh siêu tham số

| Mô hình | Phương pháp tinh chỉnh | Không gian tìm kiếm chính |
|---|---|---|
| **LightGBM** | Optuna, 50 trial, 5-fold `TimeSeriesSplit` | `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `scale_pos_weight` |
| **Random Forest** | Optuna, 12 trial, 3-fold `TimeSeriesSplit` + `MedianPruner` | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight` |
| **Logistic Regression** | Grid search thủ công, 3-fold `TimeSeriesSplit` | `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}`, `class_weight ∈ {balanced, None}` |

Hàm huấn luyện với bộ siêu tham số tốt nhất đã tìm được xem tại [`src/models.py`](./src/models.py).

---

## Chiến lược xử lý mất cân bằng

Trên LightGBM (mô hình đạt PR-AUC cao nhất), 4 chiến lược được so sánh trên cùng cấu hình nền:

1. Không can thiệp (`scale_pos_weight=1.0`)
2. Trọng số đã được Optuna tối ưu hóa (`scale_pos_weight ≈ 1.05`)
3. Trọng số thủ công theo đúng tỷ lệ thực tế (`scale_pos_weight ≈ 27.43`)
4. SMOTE (sinh mẫu tổng hợp trên tập Train)

Ngoài ra, 2 tiêu chí chọn ngưỡng quyết định được đối chiếu: **Youden's J** (`TPR − FPR` lớn nhất) và **tối ưu hóa F1-score trực tiếp**.

---

## Kết quả chính

| Mô hình | PR-AUC (CV) | PR-AUC (Val) |
|---|---|---|
| **LightGBM (đã tune)** | 0,6005 | **0,6186** |
| Random Forest (đã tune) | 0,5049 | 0,4786 |
| Logistic Regression (đã tune) | 0,3852 | 0,4094 |

| Chiến lược xử lý mất cân bằng | PR-AUC (Val) |
|---|---|
| **Không can thiệp** | **0,6223** |
| Trọng số đã tối ưu hóa (~1,05) | 0,6186 |
| SMOTE | 0,6078 |
| Trọng số thủ công (~27,43) | 0,5923 |

**Phát hiện chính**: gán trọng số càng mạnh tay theo đúng tỷ lệ mất cân bằng thực tế, PR-AUC càng giảm — mô hình gradient boosting hoạt động tốt nhất khi được để tự học ranking từ dữ liệu gần như nguyên bản.

Tại ngưỡng tối ưu F1 (`0,2378`): **Precision = 0,7616, Recall = 0,4767, F1 = 0,5863** — cân bằng hơn nhiều so với ngưỡng Youden's J (`0,0156`), vốn cho F1 chỉ 0,3247 do thiên lệch quá mức về Recall.

---

## Diễn giải mô hình

- **Feature Importance (LightGBM, gain)** và **SHAP** (tính trên mẫu 2.000 giao dịch của Validation) trùng nhau 11/15 đặc trưng ở top đầu — nhóm đặc trưng đếm ẩn danh `C1, C5, C13, C14` và đặc trưng tự xây dựng `card1_freq` nhất quán là quan trọng nhất.
- **Phân tích lỗi**: giao dịch gian lận bị bỏ sót (False Negative) có xu hướng số tiền giao dịch **cao hơn** giao dịch gian lận bắt đúng (True Positive) — mô hình gặp khó khăn hơn với gian lận giá trị lớn, có thể do vùng giá trị này cũng phổ biến ở giao dịch hợp lệ.
- Biểu đồ minh họa (SHAP summary, SHAP waterfall cho ca False Negative/False Positive cụ thể) được lưu tại `reports/figures/`.

---

## Hạn chế

- Số fold kiểm định chéo không đồng nhất giữa các mô hình (3 vs 5 fold) do ràng buộc thời gian tính toán — một số so sánh PR-AUC (CV) chỉ có ý nghĩa nội bộ.
- SHAP được tính trên mẫu 2.000 giao dịch, không phải toàn bộ Validation.
- Kết quả cuối cùng báo cáo trên tập Validation; tập Test (giữ riêng, chưa từng dùng để tinh chỉnh/chọn mô hình) chưa được dùng để xác nhận độc lập.
- Phạm vi nghiên cứu giới hạn ở dữ liệu học thuật công khai trên Kaggle, không triển khai hay đánh giá trong môi trường thanh toán thực tế.

---

## Giấy phép

Dự án phục vụ mục đích học tập (học phần Học máy). Bộ dữ liệu IEEE-CIS Fraud Detection thuộc bản quyền của Kaggle/IEEE Computational Intelligence Society và tuân theo [quy tắc sử dụng của competition](https://www.kaggle.com/competitions/ieee-fraud-detection/rules).