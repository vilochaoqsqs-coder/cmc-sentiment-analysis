# Báo cáo Huấn luyện & Đánh giá Mô hình (`cmc-sentiment-analysis`)

- **Random Seed tái lập:** `42`
- **Tổng mẫu sinh viên sau khử trùng lặp chống rò rỉ (Data Leakage Prevention):** `1,882` bản ghi
- **Chia tập phân tầng (Stratified Split):** Train `1,317` (70%) · Validation `283` (15%) · Test `282` (15%)
- **Xử lý mất cân bằng lớp:** `class_weight='balanced'`
- **Độ đồng thuận gán nhãn thủ công (Cohen's Kappa, N=60):** `0.9250`

## 1. Đối sánh trên Tập Kiểm định Chuẩn (Human-Annotated Gold Benchmark, N=60)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`TF-IDF + Logistic Regression`)** | 65.00% | 66.31% | 65.00% | 62.60% | 62.60% |
| **Fine-tuned `PhoBERT (cmc_phobert_sentiment)`** | **91.67%** | **91.57%** | **91.67%** | **91.58%** | **91.58%** |

### Ma trận nhầm lẫn (Confusion Matrix) — Fine-tuned PhoBERT trên Gold Benchmark

| Thực tế \ Dự đoán | Tiêu cực | Bình thường | Tích cực |
| :--- | :---: | :---: | :---: |
| **Tiêu cực** | 20 | 0 | 0 |
| **Bình thường** | 1 | 17 | 2 |
| **Tích cực** | 0 | 2 | 18 |

### Ma trận nhầm lẫn (Confusion Matrix) — Baseline TF-IDF + LR trên Gold Benchmark

| Thực tế \ Dự đoán | Tiêu cực | Bình thường | Tích cực |
| :--- | :---: | :---: | :---: |
| **Tiêu cực** | 20 | 0 | 0 |
| **Bình thường** | 3 | 12 | 5 |
| **Tích cực** | 10 | 3 | 7 |

## 2. Kết quả Baseline (`TF-IDF + Logistic Regression`) trên Tập Held-out Test (`N=282`)

- **Accuracy:** `72.70%`
- **Macro-F1:** `64.42%`
- **Weighted-F1:** `73.69%`
