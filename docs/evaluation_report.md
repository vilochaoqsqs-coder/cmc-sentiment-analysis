# Báo cáo Huấn luyện & Đánh giá Mô hình (`cmc-sentiment-analysis`)

- **Random Seed tái lập:** `42`
- **Tổng mẫu sinh viên sau khử trùng lặp chống rò rỉ (Data Leakage Prevention):** `1,913` bản ghi
- **Chia tập phân tầng (Stratified Split):** Train `1,339` (70%) · Validation `287` (15%) · Test `287` (15%)
- **Xử lý mất cân bằng lớp:** `class_weight='balanced'`
- **Độ đồng thuận gán nhãn thủ công (Cohen's Kappa, N=60):** `0.9250`

## 1. Đối sánh trên Tập Kiểm định Chuẩn (Human-Annotated Gold Benchmark, N=60)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`TF-IDF + Logistic Regression`)** | 61.67% | 64.15% | 61.67% | 57.34% | 57.34% |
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
| **Bình thường** | 4 | 13 | 3 |
| **Tích cực** | 13 | 3 | 4 |

## 2. Kết quả Baseline (`TF-IDF + Logistic Regression`) trên Tập Held-out Test (`N=287`)

- **Accuracy:** `72.13%`
- **Macro-F1:** `62.97%`
- **Weighted-F1:** `72.54%`
