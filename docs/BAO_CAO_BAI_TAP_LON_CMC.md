# BỘ GIÁO DỤC VÀ ĐÀO TẠO — TRƯỜNG ĐẠI HỌC CMC
## BÁO CÁO BÀI TẬP LỚN
**Học phần:** Trí Tuệ Nhân Tạo — **Giảng viên:** Hoàng Tiểu Bình  
**Tên đề tài:** Phân tích quan điểm sinh viên Trường Đại học CMC sử dụng kỹ thuật học máy và mô hình PhoBERT

**Nhóm sinh viên thực hiện:**
- Vi Lộc Hào – `BIT250128`
- Nguyễn Hoàng Bảo Long – `BIT250219`
- Nguyễn Hải Đăng – `BIT250060`
- Nguyễn Văn Tài Anh – `BIT250027`

*(Bản đầy đủ kèm Logo trường, Khung viền bìa, Mục lục tự động, Danh mục 13 Bảng, Danh mục 5 Hình vẽ nhúng 300 DPI được lưu tại [`docs/BAO_CAO_BAI_TAP_LON_CMC.docx`](BAO_CAO_BAI_TAP_LON_CMC.docx)).*

---

## TÓM TẮT CẤU TRÚC & SỐ LIỆU CHÍNH (ĐỒNG BỘ THEO MỤC LỤC CHUẨN)

- **MỞ ĐẦU**
- **PHẦN I. TỔNG QUAN** (`1.1. Lý do chọn đề tài` · `1.2. Mục tiêu, phạm vi & yêu cầu phi chức năng` · `1.3. Phân công công việc & mã nguồn`)
- **PHẦN II. PHÂN TÍCH BÀI TOÁN THỰC TẾ**
  - `2.1. Phát biểu bài toán & tính bất đối xứng của sai lầm phân loại`
  - `2.2. Dữ liệu thu thập` (Nguồn, 9 thuộc tính, Phân tích EDA trên `1,921` bản ghi)
  - `2.3. Quy trình làm sạch & chống rò rỉ dữ liệu` (Loại bỏ 751 bài PR Fanpage, ẩn danh PII `SHA-256` / `[PHONE]` / `[EMAIL]` / `[MSSV]`, kiểm soát `teencode.json`, khử trùng lặp còn `1,913` mẫu duy nhất, chia phân tầng `70/15/15` với `SEED = 42` & bộ chuẩn độc lập `Gold Benchmark N = 60`, `Cohen's Kappa = 0.9250`)
  - `2.4. Mô hình hóa` (Đối sánh 4 cấu hình: `Dummy Majority`, `TF-IDF + Balanced LR`, `PhoBERT thuần`, `PhoBERT + Hậu xử lý ngữ nghĩa 3 cấp độ`)
  - `2.5. Phương pháp đánh giá mô hình` (`Macro-F1`, `Recall lớp Tiêu cực`, `Cohen's Kappa`, `Paired Bootstrap 2.000 resamples`)
- **PHẦN III. QUY TRÌNH THỰC HIỆN, KẾT QUẢ VÀ WEB DEMO**
  - `3.1. Quy trình thực hiện & 5 Kịch bản thực nghiệm E1–E5`
  - `3.2. Kết quả thực nghiệm:`
    - `Dummy Majority` (Gold): Accuracy `33.33%` | Macro-F1 `16.67%`
    - `Baseline TF-IDF + Balanced LR` (Gold): Accuracy `61.67%` | Macro-F1 `57.34%`
    - `Fine-tuned PhoBERT thuần` (Gold): Accuracy `90.00%` | Macro-F1 `90.00%`
    - `PhoBERT + Hậu xử lý 3 cấp độ` (Gold): **Accuracy `91.67%` | Macro-F1 `91.58%`** (Paired Bootstrap CI 95% của $\Delta$Macro-F1: `[+20.63%; +47.86%]`)
  - `3.3. Ứng dụng Web Demo CMC Student Sentiment` (3 phân hệ: Tổng quan & Xu hướng, Quan điểm Hôm nay UTC+7, Phân tích Trực tiếp + Lập lịch `23:00`)
  - `3.4. Nhận xét & bàn luận trung thực về kết quả`
- **PHẦN IV. KẾT LUẬN** (`4.1. Kết quả đạt được` · `4.2. Hạn chế` · `4.3. Hướng phát triển` · `4.4. Kết luận cuối cùng`)
- **TÀI LIỆU THAM KHẢO & PHỤ LỤC A, B, C, D** (Bảng mã băm `SHA-256`, nhật ký kiểm thử `9/9` Unit Tests & quy trình tái lập).
