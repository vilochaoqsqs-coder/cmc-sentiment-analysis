# BÁO CÁO ĐỀ CƯƠNG TIỂU LUẬN

**Đề tài:** Phân tích quan điểm sinh viên Trường Đại học CMC dựa trên bài đăng và bình luận mạng xã hội sử dụng kỹ thuật học máy và mô hình Transformer (PhoBERT)

**Nhóm sinh viên thực hiện:**
- BIT250128 – Vi Lộc Hào
- BIT250219 – Nguyễn Hoàng Bảo Long
- BIT250060 – Nguyễn Hải Đăng
- BIT250027 – Nguyễn Văn Tài Anh

**Học phần:** Trí Tuệ Nhân Tạo — **Lớp:** N02

---

### 1. ĐẶT VẤN ĐỀ
Trong môi trường giáo dục đại học hiện đại, các hội nhóm và diễn đàn mạng xã hội (đặc biệt là Facebook Group cộng đồng sinh viên) đã trở thành kênh giao tiếp chính nơi sinh viên Trường Đại học CMC bày tỏ ý kiến, chia sẻ trải nghiệm về học vụ, giảng viên, cơ sở vật chất, hoạt động câu lạc bộ và đời sống sinh viên. Việc lắng nghe và phân tích quan điểm sinh viên từ các thảo luận này có ý nghĩa thiết thực giúp nhà trường và các phòng ban nắm bắt tâm tư nguyện vọng kịp thời, từ đó nâng cao chất lượng đào tạo và dịch vụ hỗ trợ sinh viên.

Các phương pháp theo dõi thủ công hoặc thống kê truyền thống khó xử lý được lượng bài đăng, bình luận phát sinh hàng ngày cũng như khó nhận diện chính xác sắc thái cảm xúc ẩn trong ngôn ngữ sinh viên Việt Nam (vốn chứa nhiều từ viết tắt, teencode, câu phủ định kép, câu chuyển ý khen – chê đan xen hoặc mỉa mai). Với sự phát triển của Trí tuệ nhân tạo (AI) và Xử lý ngôn ngữ tự nhiên (NLP), việc ứng dụng mô hình ngôn ngữ tiền huấn luyện như PhoBERT giúp tự động hóa quá trình phân loại quan điểm sinh viên một cách chính xác và hiệu quả.

Xuất phát từ thực tế trên, nhóm lựa chọn đề tài **“Phân tích quan điểm sinh viên Trường Đại học CMC dựa trên bài đăng và bình luận mạng xã hội sử dụng kỹ thuật học máy và mô hình Transformer (PhoBERT)”** nhằm xây dựng hệ thống tự động thu thập, xử lý ngôn ngữ sinh viên và trực quan hóa xu hướng cảm xúc phục vụ cộng đồng Đại học CMC.

---

### 2. MỤC TIÊU ĐỀ TÀI
**2.1. Mục tiêu tổng quát**  
Xây dựng hệ thống phân tích quan điểm sinh viên Trường Đại học CMC từ dữ liệu bài đăng và bình luận trên mạng xã hội, hỗ trợ tự động phân loại cảm xúc thành ba lớp (`Tích cực` / `Bình thường` / `Tiêu cực`) theo chủ đề và thời gian thực bằng mô hình Transformer (`PhoBERT`).

**2.2. Mục tiêu cụ thể**
- Tìm hiểu và áp dụng kỹ thuật phân tích quan điểm (Sentiment Analysis) tiếng Việt sử dụng mô hình Transformer (`PhoBERT`) kết hợp bộ quy tắc hậu xử lý ngữ nghĩa.
- Thu thập, làm sạch, lọc bỏ bài truyền thông Fanpage, ẩn danh thông tin cá nhân (PII), chuẩn hóa teencode và xây dựng bộ dữ liệu thực tế thuần sinh viên Đại học CMC (gồm **1.890** bài đăng và bình luận).
- Huấn luyện đối sánh mô hình **Baseline (`TF-IDF + Balanced Logistic Regression`)** với **Fine-tuned `PhoBERT`** phân loại quan điểm 3 lớp (`Tích cực` / `Bình thường` / `Tiêu cực`) theo 6 chủ đề học đường.
- Phát triển ứng dụng Web Dashboard trực quan (gồm thống kê tổng quan, theo dõi quan điểm trong ngày hôm nay, phân tích AI trực tiếp và tự động cập nhật dữ liệu mới).
- Đánh giá hiệu quả mô hình trên tập dữ liệu thực tế (bao gồm các câu tiêu cực khó/ẩn ý), phân tích hạn chế và đề xuất hướng phát triển.

---

### 3. ĐỐI TƯỢNG VÀ PHẠM VI NGHIÊN CỨU
**3.1. Đối tượng nghiên cứu**
- Các mô hình học máy, học sâu (`Transformer` / `PhoBERT`) và kỹ thuật xử lý ngôn ngữ tự nhiên tiếng Việt (chuẩn hóa teencode, tách từ, xử lý phủ định và chuyển ý).
- Dữ liệu bài đăng (`post`) và bình luận (`comment`) của sinh viên trên hội nhóm Facebook cộng đồng sinh viên Trường Đại học CMC.

**3.2. Phạm vi thực hiện**  
Do giới hạn về thời gian và đặc thù dữ liệu mạng xã hội, đề tài được triển khai ở mức ứng dụng thực nghiệm, tập trung vào:
- **Nguồn dữ liệu:** Hội nhóm Facebook cộng đồng sinh viên Trường Đại học CMC.
- **Dữ liệu:** Bộ dữ liệu **1.890 bản ghi** thuần thảo luận sinh viên (sau khi đã loại bỏ 751 bài PR từ Fanpage chính thức nhà trường và ẩn danh toàn bộ SĐT/Email/MSSV, băm SHA-256 mã định danh).
- **Phân loại quan điểm** ở mức độ bài viết/bình luận thành 3 lớp: `Tích cực` (Positive), `Bình thường` (Neutral), `Tiêu cực` (Negative).
- **Mô hình:** Sử dụng mô hình pre-trained tiếng Việt PhoBERT đã fine-tune (`cmc_phobert_sentiment`) kết hợp pipeline tự động cập nhật hàng ngày.

**Đề tài không hướng đến:**
- Can thiệp hoặc thu thập thông tin cá nhân/định danh riêng tư của sinh viên.
- Phân tích đa phương thức trên hình ảnh, video hoặc tệp đính kèm trong bài đăng.
- Theo dõi tất cả các trang mạng xã hội ngoài phạm vi cộng đồng sinh viên Đại học CMC.
- Thay thế quy trình tiếp nhận và xử lý hành chính chính thức của nhà trường (hệ thống đóng vai trò công cụ hỗ trợ lắng nghe và thống kê xu hướng).

---

### 4. CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG
**4.1. Trí tuệ nhân tạo và xử lý ngôn ngữ tự nhiên**  
Trí tuệ nhân tạo (AI) là lĩnh vực nghiên cứu các phương pháp giúp máy tính mô phỏng khả năng nhận thức của con người. Xử lý ngôn ngữ tự nhiên (NLP) là nhánh quan trọng của AI giúp máy tính hiểu, chuẩn hóa và khai thác thông tin từ ngôn ngữ tự nhiên. Trong đề tài này, NLP được ứng dụng để giải quyết đặc thù ngôn ngữ sinh viên Việt Nam (teencode, từ viết tắt học đường, cấu trúc phủ định và chuyển ý) trước khi đưa vào mô hình phân loại cảm xúc.

**4.2. Các kỹ thuật chính**
- Phân tích quan điểm (Sentiment Analysis) sử dụng mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt PhoBERT (`vinai/phobert-base-v2`).
- Fine-tune mô hình Transformer kết hợp kỹ thuật tiền xử lý nối cụm phủ định (*Negation Binding*), tách mệnh đề chuyển ý (*Contrast Focus*) và hậu xử lý 3 cấp độ tiêu cực khó.
- Đánh giá mô hình bằng các chỉ số Accuracy, Precision, Recall, F1-score và kiểm thử chuyên sâu trên tập câu tiêu cực khó (*Hard Negatives*).

**4.3. Công cụ và môi trường triển khai**

| Công cụ | Mục đích sử dụng |
| :--- | :--- |
| **Python** | Ngôn ngữ lập trình chính phát triển toàn bộ hệ thống |
| **Pandas, Jupyter Notebook** | Làm sạch, khám phá dữ liệu (EDA) và thống kê phân bố |
| **Apify Client & APScheduler** | Tự động thu thập bài đăng/bình luận mới và lập lịch chạy ngầm lúc 23:00 hàng ngày |
| **Transformers, PyTorch** | Huấn luyện (fine-tune) và suy luận với mô hình PhoBERT (`cmc_phobert_sentiment`) |
| **Underthesea & Teencode Dict** | Chuẩn hóa từ viết tắt sinh viên (`teencode.json`) và tách từ tiếng Việt |
| **Plotly Express** | Trực quan hóa biểu đồ tỷ lệ cảm xúc và phân bố chủ đề tương tác |
| **Streamlit & Three.js** | Xây dựng giao diện Web Dashboard (Tổng quan, Quan điểm Hôm nay, Phân tích AI trực tiếp) |
| **Google Colab / Local GPU-CPU** | Môi trường huấn luyện, lưu trữ trọng số (`safetensors`) và kiểm thử mô hình |

---

### 5. THU THẬP VÀ XÂY DỰNG BỘ DỮ LIỆU
**5.1. Nguồn dữ liệu**  
Bộ dữ liệu được thu thập từ các hội nhóm Facebook cộng đồng sinh viên Trường Đại học CMC thông qua công cụ Apify (`facebook-groups-scraper`), đã lọc bỏ hoàn toàn bài đăng PR từ Fanpage nhà trường và ẩn danh thông tin cá nhân (PII), bao gồm **1.890 bản ghi** thảo luận thực chất của sinh viên lưu trữ tại `data/cmc_dataset_labeled.csv`.

**5.2. Các trường dữ liệu chính**
- `id` & `type`: Mã định danh duy nhất trên Facebook và loại thảo luận (`post`: bài đăng / `comment`: bình luận).
- `time`: Thời gian đăng tải (chuẩn ISO 8601 UTC, được quy đổi sang múi giờ Việt Nam UTC+7 khi phân tích theo ngày).
- `topic`: Chủ đề thảo luận (*Học vụ & Giảng viên*, *Cơ sở vật chất & CNTT*, *Hoạt động & CLB*, *Đời sống & Nhà trọ*, *Tìm đồ & Hỗ trợ*, *Giao lưu & Khác*).
- `content` & `cleaned_content`: Nội dung gốc và văn bản sau khi chuẩn hóa teencode, nối cụm phủ định và tách từ bằng Underthesea.
- `likes`, `label` (`sentiment`) & `confidence`: Số lượt tương tác, nhãn quan điểm 3 lớp (`Tích cực` / `Bình thường` / `Tiêu cực`) và độ tin cậy dự đoán của mô hình.

**5.3. Tiền xử lý và gắn nhãn**
- Làm sạch văn bản Unicode (NFC), loại bỏ URL/email, chuẩn hóa từ viết tắt sinh viên qua từ điển `data/teencode.json` (vd: `mik` → `mình`, `csvc` → `cơ sở vật chất`, `dkmh` → `đăng ký môn học`) đồng thời bảo toàn tuyệt đối các từ phủ định và từ chuyển ý.
- Quy tắc phân loại và gán nhãn 3 lớp:
  - **Tích cực (ID = 2):** Các bài viết, bình luận khen ngợi, hào hứng, cảm ơn, ủng hộ hoạt động CLB, giảng viên, cơ sở vật chất.
  - **Bình thường (ID = 1):** Các bài đăng hỏi đáp lịch học, đăng ký tín chỉ, tìm đồ thất lạc, chia sẻ thông tin trung lập.
  - **Tiêu cực (ID = 0):** Các ý kiến phàn nàn, bức xúc, lo lắng về lỗi hệ thống, trùng lịch học, cơ sở vật chất hoặc câu mỉa mai, khen chê lẫn lộn.
- Phân bố nhãn thực tế trên tập dữ liệu sinh viên sau khi gán nhãn bằng PhoBERT (1.890 mẫu):
  - **Bình thường (Neutral):** 1.250 mẫu (66,1%)
  - **Tích cực (Positive):** 368 mẫu (19,5%)
  - **Tiêu cực (Negative):** 272 mẫu (14,4%)
- Kiểm định chéo trên tập chuẩn thủ công (*Gold Benchmark*, N=60, `Cohen's Kappa = 0.9250`) và chia tập phân tầng `Train (70%) / Validation (15%) / Test (15%)` với `SEED = 42` chống rò rỉ dữ liệu.

**5.4. Điểm nổi bật của bộ dữ liệu**
- Phản ánh sát thực tế đời sống và mối quan tâm của sinh viên Trường Đại học CMC qua 6 nhóm chủ đề cụ thể.
- Bao gồm cả bài đăng chính (`post`) và chuỗi bình luận phản hồi (`comment`) bên dưới bài viết.
- Giải quyết tốt đặc thù ngôn ngữ mạng xã hội của sinh viên (teencode, viết tắt học đường, câu ghép chuyển ý).
- Có cơ chế kiểm tra trùng lặp (theo ID và nội dung) và tự động làm giàu dữ liệu hàng ngày.

---

### 6. PHƯƠNG PHÁP VÀ QUY TRÌNH THỰC HIỆN
**6.1. Phương pháp thực hiện**  
Nhóm áp dụng phương pháp nghiên cứu ứng dụng và thực nghiệm: xây dựng pipeline khép kín từ thu thập dữ liệu tự động → tiền xử lý ngôn ngữ sinh viên → suy luận cảm xúc với PhoBERT kết hợp hậu xử lý → trực quan hóa trên Web Dashboard.

**6.2. Quy trình hệ thống**
- Thu thập bài đăng và bình luận từ Facebook Group sinh viên CMC (lọc rác và loại bỏ bản ghi trùng lặp).
- Tiền xử lý tiếng Việt: chuẩn hóa teencode (`data/teencode.json`), nối cụm phủ định (*Negation Binding*) và tách từ bằng Underthesea.
- Phân loại chủ đề thảo luận (6 chủ đề) và gán nhãn cảm xúc 3 lớp.
- Fine-tune và lưu trữ mô hình PhoBERT tại thư mục local (`model/cmc_phobert_sentiment`).
- Tích hợp bộ hậu xử lý ngữ nghĩa 3 cấp độ (phủ định của từ tích cực, mệnh đề sau từ chuyển ý *nhưng/tuy nhiên/cơ mà*, và mẫu câu mỉa mai).
- Triển khai Web Dashboard Streamlit gồm 3 phân hệ: **Tổng quan dữ liệu**, **Quan điểm Hôm nay** (theo giờ Việt Nam UTC+7) và **Phân tích Trực tiếp**.

**6.3. Huấn luyện mô hình**
- Fine-tune mô hình PhoBERT trên tập dữ liệu thảo luận sinh viên CMC và tăng cường mẫu câu tiêu cực khó (`append_hard_negatives.py`).
- Đánh giá bằng các chỉ số Accuracy, Precision, Recall, F1-score và bộ kịch bản kiểm thử thực tế (`test_hard_negatives.py`).
- Kết hợp xác suất dự đoán (Softmax probabilities) của PhoBERT với bộ phát hiện tín hiệu tiêu cực ẩn để hạn chế tối đa hiện tượng dương tính giả.
- Tối ưu hóa nạp mô hình vào bộ nhớ đệm (`@st.cache_resource`) giúp giao diện Web phản hồi tức thời trên máy tính cá nhân.

---

### 7. KẾT QUẢ DỰ KIẾN
Sau khi hoàn thành đề tài, nhóm đạt được:
- Bộ dữ liệu thảo luận sinh viên Đại học CMC (2.698 bản ghi) đã được chuẩn hóa teencode, phân loại theo 6 chủ đề và gán nhãn cảm xúc 3 lớp.
- Mô hình phân loại cảm xúc `cmc_phobert_sentiment` hoạt động ổn định, xử lý chính xác cả các câu bình luận chứa từ viết tắt, phủ định kép và chuyển ý.
- Ứng dụng Web Dashboard hiện đại với 3 tab chức năng: (1) Tổng quan thống kê, (2) Phân tích Quan điểm Hôm nay kết luận xu hướng cảm xúc trong ngày, và (3) Phân tích AI Trực tiếp.
- Pipeline tự động hóa (`daily_pipeline.py` & `scheduler.py`) tự động thu thập và cập nhật bài viết mới từ Facebook Group hàng ngày.
- Báo cáo tổng kết đầy đủ quy trình thực hiện, kết quả thực nghiệm và đề xuất hướng phát triển (như cảnh báo sớm các chủ đề tiêu cực tăng đột biến, mở rộng phân tích khía cạnh sâu hơn).

---

### 8. PHÂN CÔNG NHIỆM VỤ

| Thành viên | Nhiệm vụ dự kiến |
| :--- | :--- |
| **Nguyễn Hải Đăng** | Tổng hợp đề tài, thiết kế kiến trúc hệ thống, xây dựng pipeline tự động cập nhật (`daily_pipeline`, `scheduler`) và tích hợp chung |
| **Nguyễn Văn Tài Anh** | Nghiên cứu và fine-tune mô hình PhoBERT (`cmc_phobert_sentiment`), xây dựng bộ hậu xử lý ngữ nghĩa và đánh giá độ chính xác mô hình |
| **Vi Lộc Hào** | Thu thập dữ liệu cộng đồng sinh viên CMC, xây dựng từ điển `teencode.json`, tiền xử lý văn bản, gán nhãn 3 lớp và chuẩn bị thuyết trình |
| **Nguyễn Hoàng Bảo Long** | Thiết kế giao diện Web Dashboard (Streamlit, CSS, Three.js), xây dựng Tab Tổng quan, Tab Quan điểm Hôm nay và trực quan hóa biểu đồ Plotly |

Các thành viên cùng tham gia kiểm tra chất lượng dữ liệu, thử nghiệm hệ thống và hoàn thiện báo cáo.
