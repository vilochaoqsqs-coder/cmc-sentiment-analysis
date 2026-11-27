# 🎓 CMC Student Sentiment Analysis (`cmc-sentiment-analysis`)

Hệ thống **Lắng nghe & Phân tích Quan điểm Sinh viên Trường Đại học CMC** dựa trên bài đăng và bình luận từ hội nhóm mạng xã hội sinh viên, ứng dụng mô hình ngôn ngữ tiền huấn luyện tiếng Việt **Fine-tuned PhoBERT (`vinai/phobert-base-v2`)** kết hợp pipeline tự động thu thập hàng ngày và giao diện **Web Dashboard Streamlit**.

---

## ✨ Tính năng nổi bật

1. **Tiền xử lý Ngôn ngữ Sinh viên & Bảo vệ Quyền riêng tư (PII Anonymization):**
   - Lọc bỏ hoàn toàn các bài đăng truyền thông/PR từ Fanpage chính thức nhà trường (`TruongDaiHocCMC`, `ctsv.cmcuni`), chỉ giữ lại thảo luận thực chất của sinh viên.
   - Tự động băm một chiều `SHA-256` cho mã định danh (`post_*`, `cmt_*`) và che thông tin cá nhân nhạy cảm: số điện thoại (`[PHONE]`), email (`[EMAIL]`), mã số sinh viên (`[MSSV]`).
   - Giải mã từ viết tắt học đường qua Regex ranh giới từ (`data/teencode.json`), tách từ tiếng Việt bằng `underthesea`, nối cụm phủ định (*Negation Binding*) và tách trọng tâm mệnh đề chuyển ý (*Contrast Focus*).
2. **Mô hình Phân loại 3 lớp (`Tích cực` / `Bình thường` / `Tiêu cực`):**
   - Sử dụng mô hình **Fine-tuned PhoBERT** lưu tại `model/cmc_phobert_sentiment` kết hợp bộ hậu xử lý ngữ nghĩa 3 cấp độ (phủ định kép, khen–chê đan xen sau từ chuyển ý `nhưng / tuy nhiên / cơ mà`, và câu mỉa mai).
   - Đối sánh định lượng với mô hình **Baseline (`TF-IDF + Balanced Multinomial Logistic Regression`)** với `SEED = 42` và kiểm định độ đồng thuận gán nhãn thủ công (`Cohen's Kappa = 0.9250`).
3. **Tự động Cập nhật Dữ liệu Hàng ngày (`23:00 UTC+7`):**
   - Kết nối `Apify Client` (`crawler/daily_pipeline.py`) và chạy ngầm định kỳ bằng `APScheduler` (`scheduler.py`) vào 23:00 mỗi ngày, tự động lọc trùng và gán nhãn bài mới.
4. **Giao diện Web Dashboard Hiện đại & Hệ thống Cảnh báo Sớm (`app.py`, `model/alerting.py`):**
   - **📊 Tổng quan:** Bộ lọc đa chiều, 4 thẻ KPI, tự động phát hiện cảnh báo khi phạm vi lọc hoặc chủ đề con vượt ngưỡng tiêu cực, biểu đồ tỷ lệ quan điểm, phân bố theo 6 chủ đề và **biểu đồ xu hướng cảm xúc theo tuần/ngày**.
   - **📅 Quan điểm Hôm nay:** Tự động quy đổi múi giờ Việt Nam (`UTC+7`) để kết luận xu hướng cảm xúc chủ đạo và cảnh báo ngay nếu ngày đang xem bùng phát thảo luận tiêu cực.
   - **🚨 Cảnh báo Tiêu cực (Early Warning System):** Cho phép tùy chỉnh ngưỡng cảnh báo chú ý (`warning`), ngưỡng khẩn cấp (`critical`) và cỡ mẫu tối thiểu (`min_samples`); tự động khoanh vùng **Điểm nóng theo Chủ đề**, **Ngày bùng phát tiêu cực**, đề xuất hành động xử lý cho từng phòng ban chức năng, xuất báo cáo CSV ưu tiên và hỗ trợ thông báo qua Webhook (`ALERT_WEBHOOK_URL`).
   - **✨ Phân tích Trực tiếp:** Nhập câu bình luận bất kỳ, xem trực tiếp phân bố xác suất 3 lớp, văn bản sau chuẩn hóa và cảnh báo tiếp nhận nếu phản ánh mang tính bức xúc cao.

---

## 📂 Cấu trúc thư mục

```text
cmc-sentiment-analysis/
├── app.py                              # Giao diện Web Dashboard chính (Streamlit)
├── run_web.bat                         # Khởi chạy nhanh Dashboard trên Windows
├── requirements.txt                    # Danh sách thư viện phụ thuộc
├── README.md                           # Tài liệu hướng dẫn toàn diện
│
├── assets/                             # 🎨 Giao diện tĩnh của Web (CSS & Banner 3D)
│   ├── style.css                       # CSS hiện đại (Container Queries & Logical CSS)
│   └── three_hero.html                 # Banner 3D tương tác (Three.js)
│
├── crawler/                            # 🕷️ Thu thập dữ liệu & Lập lịch chạy tự động
│   ├── daily_pipeline.py               # Cào Facebook Group qua Apify, ẩn danh PII & gán nhãn
│   ├── scheduler.py                    # Cronjob tự động chạy lúc 23:00 hàng ngày
│   └── scraper.py                      # Công cụ thu thập thử nghiệm bằng Playwright
│
├── data/                               # 🗂️ Dữ liệu dự án (chia rõ Từ điển / Đã xử lý / Thô)
│   ├── dictionaries/
│   │   └── teencode.json               # Từ điển chuẩn hóa từ viết tắt học đường
│   ├── processed/
│   │   ├── cmc_dataset_clean.csv       # Dữ liệu sạch đã ẩn danh PII
│   │   └── cmc_dataset_labeled.csv     # Tập dữ liệu 1,890 thảo luận SV đã gán nhãn PhoBERT
│   └── raw/                            # Dữ liệu JSON thô (bị chặn trong .gitignore bảo vệ PII)
│
├── docs/                               # 📄 Báo cáo đề cương, Tiểu luận & Kết quả đánh giá
│   ├── BAO_CAO_DE_CUONG_TIEU_LUAN_CMC.docx
│   ├── BAO_CAO_DE_CUONG_TIEU_LUAN_CMC.md
│   ├── evaluation_report.md            # Báo cáo thực nghiệm & Confusion Matrix
│   └── evaluation_metrics.json         # Số liệu đánh giá định dạng JSON
│
├── model/                              # 🧠 Mã nguồn AI/NLP & Trọng số mô hình
│   ├── preprocess.py                   # Bộ tiền xử lý tiếng Việt & ẩn danh PII thống nhất
│   ├── sentiment.py                    # Module suy luận PhoBERT (đơn câu & theo batch)
│   ├── evaluate_models.py              # Huấn luyện Baseline TF-IDF+LR & đánh giá (SEED=42)
│   └── cmc_phobert_sentiment/          # Thư mục trọng số PhoBERT đã fine-tune (~540MB)
│
├── notebooks/                          # 📓 Jupyter Notebooks theo từng giai đoạn
│   ├── 01_data_cleaning_eda.ipynb
│   ├── 02_sentiment_labeling_phobert.ipynb
│   └── 03_phobert_finetune_and_evaluation.ipynb
│
├── scripts/                            # ⚙️ Kịch bản xử lý dữ liệu hàng loạt
│   ├── extract_json_to_csv.py          # Trích xuất, lọc bài Fanpage & ẩn danh PII
│   ├── label_dataset.py                # Phân loại 6 chủ đề & gán nhãn bằng PhoBERT
│   └── append_hard_negatives.py        # Bổ sung 75 mẫu câu tiêu cực khó của SV CMC
│
└── tests/                              # 🧪 Toàn bộ kịch bản kiểm thử tự động
    ├── test_pipeline.py                # 8 Unit Tests kiểm thử tiền xử lý, PII và suy luận
    └── test_hard_negatives.py          # Kiểm thử chuyên sâu 11 câu tiêu cực khó 3 cấp độ
```

---

## ⚙️ Hướng dẫn Cài đặt & Khởi chạy

### 1. Cài đặt môi trường
Yêu cầu **Python 3.10+**:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Thiết lập trọng số mô hình `model/cmc_phobert_sentiment`
Do tệp trọng số `model.safetensors` có dung lượng **~540 MB** (vượt giới hạn 100 MB của GitHub nên được liệt kê trong `.gitignore`), khi clone dự án về máy mới bạn hãy:
- Đặt thư mục trọng số đã fine-tune vào đúng đường dẫn `model/cmc_phobert_sentiment/` (bao gồm `config.json`, `model.safetensors`, `vocab.txt`, `bpe.codes`, `tokenizer_config.json`), **hoặc**
- Chạy notebook `notebooks/03_phobert_finetune_and_evaluation.ipynb` trên Google Colab GPU để huấn luyện và xuất ra thư mục `model/cmc_phobert_sentiment/`.
- *(Nếu chưa có thư mục trọng số này, giao diện Web sẽ hiển thị cảnh báo rõ ràng ở thanh bên và tạm chạy ở chế độ dự phòng từ vựng).*

### 3. Chạy ứng dụng Web Dashboard
```bash
python -m streamlit run app.py
```
*(Hoặc nhấp đúp vào tệp `run_web.bat` trên Windows).*

### 4. Chạy Pipeline Dữ liệu, Đánh giá & Kiểm thử (Tái lập với `SEED = 42`)
```bash
# Làm sạch dữ liệu, lọc bài Fanpage & ẩn danh PII
python scripts/extract_json_to_csv.py

# Gán nhãn toàn bộ tập dữ liệu bằng PhoBERT theo batch
python scripts/label_dataset.py

# Huấn luyện Baseline (TF-IDF + Balanced LR) & xuất báo cáo đối sánh vào docs/
python model/evaluate_models.py

# Chạy bộ kiểm thử tự động
python -m unittest discover -s tests -v
python tests/test_hard_negatives.py

# Chạy trình lập lịch tự động cào dữ liệu mới vào 23:00 mỗi ngày (cần cấu hình APIFY_API_TOKEN trong .env)
python crawler/scheduler.py
```

---

## 📊 Kết quả Thực nghiệm (`SEED = 42`)

- **Quy mô dữ liệu sạch:** `1,890` bản ghi sinh viên (`1,882` mẫu duy nhất sau khử trùng lặp chống rò rỉ dữ liệu).
- **Phân bố nhãn:** `Bình thường`: 1,250 (66.1%) · `Tích cực`: 368 (19.5%) · `Tiêu cực`: 272 (14.4%).
- **Chia tập phân tầng (Stratified Split):** Train `1,317` (70%) · Validation `283` (15%) · Test `282` (15%).
- **Hệ số đồng thuận gán nhãn thủ công (`Cohen's Kappa`, N=60, 2 người gán độc lập):** `0.9250`.

### Đối sánh trên Tập Kiểm định Chuẩn (*Human-Annotated Gold Benchmark*, N=60)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`TF-IDF + Balanced Logistic Regression`)** | 65.00% | 66.31% | 65.00% | 62.60% | 62.60% |
| **Fine-tuned `PhoBERT (cmc_phobert_sentiment)`** | **91.67%** | **91.57%** | **91.67%** | **91.58%** | **91.58%** |

*(Xem chi tiết Ma trận nhầm lẫn tại [`docs/evaluation_report.md`](docs/evaluation_report.md)).*

---

## 🛡️ Đạo đức Dữ liệu, Pháp lý & Yêu cầu Phi chức năng

- **Bảo mật & Ẩn danh (Privacy & Ethics):** Các tệp JSON thô (`data/dataset_*.json`) bị chặn tuyệt đối trong `.gitignore`, không chia sẻ công khai tên hay liên kết tài khoản cá nhân. Mọi bản ghi trong CSV đều đã băm `SHA-256` mã định danh và che mờ SĐT/Email/MSSV. Dữ liệu chỉ phục vụ mục đích nghiên cứu học thuật nội bộ môn Trí Tuệ Nhân Tạo.
- **Hiệu năng & Bộ nhớ:** Mô hình được nạp duy nhất 1 lần qua `@st.cache_resource` (~550 MB RAM), độ trễ suy luận trung bình `< 120 ms/câu` trên CPU laptop phổ thông, hỗ trợ suy luận theo lô (`batch_size=32`) khi xử lý tập lớn.
- **Khả năng giải thích (Explainability):** Giao diện hiển thị minh bạch chuỗi văn bản sau chuẩn hóa teencode/tách từ cùng biểu đồ phân bố xác suất Softmax của cả 3 nhãn.
