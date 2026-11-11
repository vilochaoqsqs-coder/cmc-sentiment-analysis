"""
Script tạo 150 câu mẫu Tiêu cực khó (Hard Negatives) ở 3 cấp độ:
1. 50 câu Phủ định của từ tích cực (25 câu SV trường CMC + 25 câu Đời sống/Mua sắm).
2. 50 câu Khen chê lẫn lộn với từ chuyển ý (25 câu SV trường CMC + 25 câu Đời sống/Mua sắm).
3. 50 câu Mỉa mai châm biếm & hậu quả nghiêm trọng (25 câu SV trường CMC + 25 câu Đời sống/Mua sắm).

Nối trực tiếp 150 câu vào `data/cmc_dataset_labeled.csv` để phục vụ fine-tune lại mô hình khi cần.

Cách chạy:
    python data/append_hard_negatives.py
"""

import csv
from pathlib import Path
import sys
from typing import List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.sentiment import PhoBERTSentimentAnalyzer

LABELED_CSV_PATH = BASE_DIR / "data" / "cmc_dataset_labeled.csv"
CRAWLER_CSV_PATH = BASE_DIR / "crawler" / "cmc_dataset_labeled.csv"

# ==============================================================================
# NHÓM 1: 50 CÂU PHỦ ĐỊNH CỦA TỪ TÍCH CỰC (NEGATED POSITIVES)
# ==============================================================================
LEVEL1_NEGATED_POSITIVES: List[Tuple[str, str]] = [
    # --- 25 câu Chủ đề Sinh viên trường CMC ---
    ("Cơ sở vật chất & CNTT", "Cổng đăng ký môn học kỳ này không hề mượt như thông báo, vào toàn bị văng ra ngoài."),
    ("Cơ sở vật chất & CNTT", "Wifi tầng 4 cơ sở 1 chẳng hề nhanh chút nào, tải file bài giảng mãi không xong."),
    ("Cơ sở vật chất & CNTT", "Điều hòa phòng học chiều nay không những không mát mà còn kêu to nhức cả đầu."),
    ("Cơ sở vật chất & CNTT", "Hệ thống thi trực tuyến hôm nay hoạt động chưa ổn, sinh viên bị đứng màn hình liên tục."),
    ("Cơ sở vật chất & CNTT", "Thang máy giờ chuyển ca không hề tiện lợi vì chờ gần 20 phút vẫn chưa lên được lớp."),
    ("Cơ sở vật chất & CNTT", "Phòng thực hành máy tính dãy cuối mạng không ổn, mở trình duyệt cũng quay vòng vòng."),
    ("Cơ sở vật chất & CNTT", "Nhà vệ sinh cuối hànhlang hôm nay không hề sạch sẽ, lại còn hết giấy và xà phòng."),
    ("Học vụ & Giảng viên", "Cách xếp lịch thi cuối kỳ này thực sự không hợp lý, dồn 3 môn nặng vào chung 2 ngày."),
    ("Học vụ & Giảng viên", "Slide bài giảng môn này trình bày không hề dễ hiểu, toàn chữ dài dòng khó nắm ý chính."),
    ("Học vụ & Giảng viên", "Phản hồi email của bộ phận hỗ trợ không những không nhanh mà còn trả lời rất chung chung."),
    ("Học vụ & Giảng viên", "Thủ tục xin cấp lại thẻ sinh viên chẳng hề đơn giản, phải đi lại nhiều phòng ban rất mệt."),
    ("Học vụ & Giảng viên", "Cách chấm điểm bài tập nhóm vừa rồi không công bằng khiến cả nhóm mình rất hụt hẫng."),
    ("Học vụ & Giảng viên", "Thông báo đổi phòng học gửi sát giờ nên sinh viên không hề chủ động kịp thời gian di chuyển."),
    ("Học vụ & Giảng viên", "Tài liệu tham khảo trên hệ thống LMS cập nhật chưa đầy đủ và không hề rõ ràng."),
    ("Học vụ & Giảng viên", "Buổi hướng dẫn đồ án hôm qua diễn ra không hiệu quả, nhiều thắc mắc vẫn chưa được giải đáp."),
    ("Đời sống & Nhà trọ", "Cơm trưa ở căng tin hôm nay không hề ngon, canh nguội ngắt mà giá lại cao."),
    ("Đời sống & Nhà trọ", "Bãi gửi xe dưới hầm giờ cao điểm chẳng hề thông thoáng, dắt được cái xe ra toát mồ hôi."),
    ("Đời sống & Nhà trọ", "Phòng trọ mới xem gần trường không những không đẹp như ảnh mà tường còn bị ẩm mốc."),
    ("Đời sống & Nhà trọ", "An ninh khu trọ ngõ trong thực sự chưa tốt, cửa cổng ban đêm chẳng khóa cẩn thận."),
    ("Đời sống & Nhà trọ", "Giá điện nước chủ nhà tính như vậy là không hề rẻ so với mặt bằng sinh viên khu Hà Đông."),
    ("Hoạt động & CLB", "Khâu check-in sự kiện tối qua tổ chức không hề chuyên nghiệp, xếp hàng hỗn loạn cả tiếng."),
    ("Hoạt động & CLB", "Âm thanh hội trường hôm chạy chương trình không những không chuẩn mà micro còn hú liên tục."),
    ("Hoạt động & CLB", "Thời gian phỏng vấn câu lạc bộ hẹn không chuẩn xác làm mình ngồi đợi hơn một tiếng đồng hồ."),
    ("Tìm đồ & Hỗ trợ", "Quy trình tìm đồ thất lạc hiện tại chưa hiệu quả, báo mất từ tuần trước vẫn bặt vô âm tín."),
    ("Giao lưu & Khác", "Trải nghiệm học ca tối mưa gió đường tắc thực sự chẳng hề vui vẻ chút nào cả."),
    # --- 25 câu Chủ đề Đời sống / Mua sắm / Dịch vụ ---
    ("Đời sống & Nhà trọ", "Sản phẩm nhận về tay nhìn ngoài đời không hề đẹp như hình mẫu shop đăng quảng cáo."),
    ("Đời sống & Nhà trọ", "Giao hàng không những không nhanh mà còn làm vỡ nát hết cả hộp đựng bên trong."),
    ("Đời sống & Nhà trọ", "Chất vải chiếc áo khoác này chẳng hề dày dặn, sờ vào mỏng dính và xù lông."),
    ("Đời sống & Nhà trọ", "Pin tai nghe bluetooth này dùng thực sự không bền, mới sạc đầy nghe 30 phút đã báo yếu."),
    ("Đời sống & Nhà trọ", "Shop đóng gói hàng dễ vỡ mà không hề kỹ, chẳng có nổi một lớp xốp chống sốc."),
    ("Đời sống & Nhà trọ", "Thái độ nhân viên thu ngân quán nước gần trường hôm nay không hề thân thiện với khách."),
    ("Đời sống & Nhà trọ", "Món mì cay mình gọi tối qua vị không ngon và nước dùng chẳng hề đậm đà."),
    ("Đời sống & Nhà trọ", "Đôi giày thể thao đặt trên mạng đi vào chân không hề êm, đi một lúc là phồng rộp gót."),
    ("Đời sống & Nhà trọ", "Chuột không dây mới mua nhạy đâu không thấy, di chuyển trên bàn không hề mượt chút nào."),
    ("Đời sống & Nhà trọ", "Kem chống nắng này bôi lên da không những không thấm nhanh mà còn gây bết dính khó chịu."),
    ("Đời sống & Nhà trọ", "Bàn phím cơ giá rẻ này gõ thực sự chưa ổn, phím cách bị kẹt cứng liên tục."),
    ("Đời sống & Nhà trọ", "Dịch vụ bảo hành của cửa hàng làm việc không hề uy tín, hẹn ngày trả máy rồi lại khất lần."),
    ("Đời sống & Nhà trọ", "Bình giữ nhiệt này giữ nóng chẳng hề tốt, đổ nước sôi mới 1 tiếng đã nguội lạnh."),
    ("Đời sống & Nhà trọ", "Áo thun mua đợt sale vừa rồi form dáng không hề chuẩn, mặc lên nhìn lệch hẳn một bên vai."),
    ("Đời sống & Nhà trọ", "Quạt tích điện mua về chạy không những không mát mà tiếng cánh quạt còn kêu ù ù."),
    ("Đời sống & Nhà trọ", "Sạc dự phòng dung lượng ảo nên sạc không hề nhanh, cắm cả buổi mới lên được vài phần trăm."),
    ("Đời sống & Nhà trọ", "Balo chống nước quảng cáo rầm rộ mà đi mưa phùn nhẹ bên trong đã ướt, chẳng hề tốt."),
    ("Đời sống & Nhà trọ", "Ghế xoay học bài lắp lên ngồi không hề chắc chắn, tựa lưng cứ kêu cót két."),
    ("Đời sống & Nhà trọ", "Đèn bàn học chống cận này ánh sáng không ổn, nhấp nháy liên tục làm mỏi mắt cực kỳ."),
    ("Đời sống & Nhà trọ", "Màn hình phụ mua cũ hiển thị màu sắc không hề chuẩn, góc màn hình còn bị ám vàng nặng."),
    ("Đời sống & Nhà trọ", "Nước hoa chiết mua ở shop này mùi hương chẳng hề giống bản gốc, toàn mùi cồn hắc nồng."),
    ("Đời sống & Nhà trọ", "Kính cường lực dán điện thoại không những không khít màn hình mà còn bị hở mép bám đầy bụi."),
    ("Đời sống & Nhà trọ", "Tủ vải sinh viên mua về khung sắt không hề cứng cáp, treo vài bộ quần áo đã cong vênh."),
    ("Đời sống & Nhà trọ", "Nồi lẩu mini sinh viên đun nước không hề nhanh, đợi cả nửa tiếng nước vẫn chưa sôi."),
    ("Đời sống & Nhà trọ", "Mức giá của quán ăn mới mở này thực sự không hợp lý so với khẩu phần ít ỏi trên đĩa."),
]

# ==============================================================================
# NHÓM 2: 50 CÂU KHEN CHÊ LẪN LỘN (MIXED PRAISE & CRITICISM / CONTRASTIVE)
# ==============================================================================
LEVEL2_MIXED_CONTRAST: List[Tuple[str, str]] = [
    # --- 25 câu Chủ đề Sinh viên trường CMC ---
    ("Cơ sở vật chất & CNTT", "Phòng học cơ sở mới nhìn rất khang trang nhưng wifi chập chờn rớt mạng suốt cả tiết học."),
    ("Cơ sở vật chất & CNTT", "Dàn máy tính phòng lab cấu hình mạnh cơ mà có mấy máy chuột và bàn phím bị liệt không bấm được."),
    ("Cơ sở vật chất & CNTT", "Thư viện trường không gian đẹp và yên tĩnh tiếc là ổ cắm điện ở bàn tự học nhiều cái bị lỏng."),
    ("Cơ sở vật chất & CNTT", "Sảnh tòa nhà thiết kế hiện đại tuy nhiên giờ tan tầm chờ thang máy quá tải cực kỳ mệt mỏi."),
    ("Cơ sở vật chất & CNTT", "Giao diện cổng thông tin sinh viên nhìn bắt mắt nhưng lúc đăng ký tín chỉ lại bị sập web."),
    ("Cơ sở vật chất & CNTT", "Điều hòa trong lớp bật rất mát cơ mà máy chiếu lại bị mờ nhòe nhìn slide đau cả mắt."),
    ("Cơ sở vật chất & CNTT", "Khuôn viên trường chụp ảnh sống ảo rất đẹp tiếc là chỗ ngồi nghỉ trưa cho sinh viên còn thiếu."),
    ("Học vụ & Giảng viên", "Thầy giảng lý thuyết trên lớp rất cuốn hút nhưng đề thi cuối kỳ ra quá khó và đánh đố."),
    ("Học vụ & Giảng viên", "Cô giáo nói chuyện nhẹ nhàng thân thiện cơ mà giao bài tập về nhà dồn dập làm không kịp thở."),
    ("Học vụ & Giảng viên", "Nội dung học phần Trí tuệ nhân tạo rất hay tuy nhiên thời lượng thực hành trên phòng máy hơi ít."),
    ("Học vụ & Giảng viên", "Giáo trình môn học in màu đẹp mắt nhưng nhiều công thức bên trong viết tắt gây khó hiểu."),
    ("Học vụ & Giảng viên", "Cố vấn học tập hướng dẫn ban đầu khá kỹ tiếc là khi mình nhắn tin hỏi thủ tục lại bị lơ đẹp."),
    ("Học vụ & Giảng viên", "Chương trình học có nhiều môn thực tế có điều lịch học xếp sáng chiều cách quãng rất bất tiện."),
    ("Học vụ & Giảng viên", "Buổi hội thảo hướng nghiệp mời diễn giả rất xịn nhưng âm thanh hội trường bị vang nghe không rõ."),
    ("Đời sống & Nhà trọ", "Căng tin trường có nhiều món đa dạng nhưng buổi trưa xếp hàng chờ lấy đồ ăn lâu quá mức."),
    ("Đời sống & Nhà trọ", "Đồ uống ở quầy nước pha khá vừa miệng cơ mà giá bán hơi đắt so với túi tiền sinh viên."),
    ("Đời sống & Nhà trọ", "Chú bảo vệ nhà xe nói chuyện vui vẻ tuy nhiên lối ra vào bãi xe hẹp quá toàn bị kẹt cứng."),
    ("Đời sống & Nhà trọ", "Phòng trọ gần trường đi bộ rất tiện tiếc là cách âm quá tệ, phòng bên cạnh nói chuyện nghe rõ mồn một."),
    ("Đời sống & Nhà trọ", "Chủ trọ lúc mới ký hợp đồng rất nhiệt tình nhưng khi bình nóng lạnh hỏng gọi sửa thì khất lần mãi."),
    ("Hoạt động & CLB", "Đêm nhạc chào tân sinh viên sân khấu hoành tráng cơ mà khu vực đứng quá chật và ngạt thở."),
    ("Hoạt động & CLB", "Câu lạc bộ truyền thông hình ảnh rất chuyên nghiệp tuy nhiên khâu phản hồi đơn ứng tuyển quá chậm."),
    ("Hoạt động & CLB", "Giải đấu thể thao sinh viên tinh thần rất sôi nổi tiếc là lịch thi đấu thay đổi đột ngột gâybực mình."),
    ("Hoạt động & CLB", "Gian hàng hội trại trang trí bắt mắt nhưng đồ ăn bán kèm bên trong lại nguội và kém chất lượng."),
    ("Tìm đồ & Hỗ trợ", "Các bạn trong group hỗ trợ tìm đồ rất nhiệt tình cơ mà kẻ gian lấy mất ví rồi nên vẫn mất tiền oan."),
    ("Giao lưu & Khác", "Học đại học có nhiều trải nghiệm mới mẻ tuy nhiên áp lực deadline cuối kỳ thực sự làm mình đau đầu."),
    # --- 25 câu Chủ đề Đời sống / Mua sắm / Dịch vụ ---
    ("Đời sống & Nhà trọ", "Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn."),
    ("Đời sống & Nhà trọ", "Tư vấn nhiệt tình cơ mà áo bị rách một đường dài ngay trước ngực."),
    ("Đời sống & Nhà trọ", "Shop giao hàng rất nhanh tiếc là mở hộp ra sản phẩm bên trong đã bị vỡ nát."),
    ("Đời sống & Nhà trọ", "Mẫu mã nhìn bên ngoài khá sang trọng tuy nhiên dùng mới được 2 ngày đã sập nguồn."),
    ("Đời sống & Nhà trọ", "Nhân viên gọi xác nhận đơn hàng rất lịch sự nhưng lúc khiếu nại hàng lỗi thì lơ đẹp luôn."),
    ("Đời sống & Nhà trọ", "Giá bán đợt khuyến mãi khá mềm cơ mà chất lượng gia công quá tệ, nhựa ọp ẹp."),
    ("Đời sống & Nhà trọ", "Màu sắc chiếc váy giống trong hình tiếc là đường chỉ may cẩu thả bị bung chỉ khắp nơi."),
    ("Đời sống & Nhà trọ", "Quán cà phê decor góc chụp ảnh rất xinh nhưng đồ uống pha quá ngọt và phục vụ cực chậm."),
    ("Đời sống & Nhà trọ", "Bàn học gỗ nhìn mẫu rất đẹp tuy nhiên lúc giao tới mặt bàn bị trầy xước và móp méo góc."),
    ("Đời sống & Nhà trọ", "Tai nghe thiết kế đeo vừa tai cơ mà âm thanh bị rè bên trái nghe rất đau đầu."),
    ("Đời sống & Nhà trọ", "Shop tặng kèm nhiều phụ kiện nhỏ xinh nhưng món chính là củ sạc lại bị hỏng không vào điện."),
    ("Đời sống & Nhà trọ", "Giày nhìn kiểu dáng năng động trẻ trung tiếc là phần đế dán keo cẩu thả đi một hôm đã bong."),
    ("Đời sống & Nhà trọ", "Balo có nhiều ngăn tiện dụng tuy nhiên khóa kéo bị kẹt cứng kéo mạnh một cái là hỏng luôn."),
    ("Đời sống & Nhà trọ", "Chuột máy tính cầm khá đầm tay nhưng con lăn cuộn trang bị loạn cảm ứng nhảy lung tung."),
    ("Đời sống & Nhà trọ", "Áo khoác mặc lên form khá đẹp cơ mà giặt nước đầu tiên đã phai màu loang hết sang áo khác."),
    ("Đời sống & Nhà trọ", "Hộp đựng mỹ phẩm nhìn nguyên vẹn có điều kem dưỡng bên trong lại có mùi hôi như hàng hết hạn."),
    ("Đời sống & Nhà trọ", "Anh shipper giao hàng rất đúng giờ nhưng thùng hàng bị móp méo làm gãy nát đồ bên trong."),
    ("Đời sống & Nhà trọ", "Quạt mini cầm tay kiểu dáng dễ thương tiếc là pin quá yếu bật số 2 được 15 phút đã tắt."),
    ("Đời sống & Nhà trọ", "Bàn phím có đèn LED đổi màu đẹp mắt tuy nhiên gõ ồn và nhiều phím bấm không ăn."),
    ("Đời sống & Nhà trọ", "Ốp lưng điện thoại in hình sắc nét cơ mà lắp vào máy bị lệch lỗ camera không dùng được."),
    ("Đời sống & Nhà trọ", "Nồi cơm điện nhỏ gọn hợp sinh viên nhưng nấu cơm toàn bị sống ở trên mà cháy khét ở đáy."),
    ("Đời sống & Nhà trọ", "Sách mua online bọc màng co cẩn thận tiếc là bên trong bị in thiếu mất gần hai chục trang."),
    ("Đời sống & Nhà trọ", "Cửa hàng quảng cáo bảo hành 1 đổi 1 rất kêu thế mà mang máy lỗi ra thì tìm đủ lý do từ chối."),
    ("Đời sống & Nhà trọ", "Gấu bông nhìn trên livestream rất to đẹp vậy mà nhận về bị nhồi bông xẹp lép và rách chỉ."),
    ("Đời sống & Nhà trọ", "Đồng hồ thông minh nhiều tính năng quảng cáo hay nhưng kết nối điện thoại toàn báo lỗi bực mình."),
]

# ==============================================================================
# NHÓM 3: 50 CÂU MỈA MAI CHÂM BIẾM & HẬU QUẢ NGHIÊM TRỌNG (SARCASM / IRONY)
# ==============================================================================
LEVEL3_SARCASM_IRONY: List[Tuple[str, str]] = [
    # --- 25 câu Chủ đề Sinh viên trường CMC ---
    ("Cơ sở vật chất & CNTT", "Hệ thống đăng ký tín chỉ xịn quá cơ, mới mở cổng 2 phút đã sập web làm cả khoa ngồi ngó."),
    ("Cơ sở vật chất & CNTT", "Wifi trường mạnh đến mức gửi một tin nhắn văn bản cũng quay tròn suốt 15 phút không đi."),
    ("Cơ sở vật chất & CNTT", "Mạng phòng thực hành mượt đến nỗi bật trang tài liệu từ đầu tiết đến hết tiết vẫn trắng tinh."),
    ("Cơ sở vật chất & CNTT", "Thang máy vận hành hiệu quả quá cơ, đứng đợi từ lúc chưa vào ca đến lúc điểm danh xong vẫn ở tầng 1."),
    ("Cơ sở vật chất & CNTT", "Điều hòa mát quá cơ, ngồi học trong phòng mà mồ hôi chảy ướt đẫm cả lưng áo như phòng xông hơi."),
    ("Cơ sở vật chất & CNTT", "Máy tính phòng lab hiện đại đến mức mới chạy vài dòng code cơ bản đã treo máy đứng hình."),
    ("Cơ sở vật chất & CNTT", "Cổng thông tin nâng cấp tuyệt vời quá cơ, đăng nhập 10 lần thì báo lỗi hệ thống hết cả 10."),
    ("Học vụ & Giảng viên", "Lịch thi xếp tâm lý quá cơ, sáng thi Toán rời rạc chiều thi Lập trình cho sinh viên khỏi kịp thở."),
    ("Học vụ & Giảng viên", "Hỗ trợ sinh viên nhiệt tình đến mức mình gửi email hỏi từ đầu tháng đến cuối tháng vẫn bị lơ đẹp."),
    ("Học vụ & Giảng viên", "Cảm ơn hệ thống điểm danh tự động thông minh đã nhận diện nhầm làm mình bị trừ điểm oan."),
    ("Học vụ & Giảng viên", "Đề thi ra sát chương trình quá cơ, đọc xong câu hỏi cả phòng nhìn nhau tưởng đang thi môn của trường khác."),
    ("Học vụ & Giảng viên", "Phản hồi thắc mắc nhanh đến mức học kỳ mới bắt đầu rồi mà đơn kiến nghị kỳ trước vẫn im re."),
    ("Học vụ & Giảng viên", "Thông báo lịch học bù sớm quá cơ, 7 giờ sáng học mà 11 giờ đêm hôm trước mới nhắn lên nhóm."),
    ("Đời sống & Nhà trọ", "Bãi gửi xe rộng rãi quá cơ, mỗi lần lấy xe ra là được tập thể dục chen lấn toát mồ hôi hột."),
    ("Đời sống & Nhà trọ", "Suất cơm căng tin đầy đặn đến mức ăn xong 5 phút đã thấy đói cồn cào mà giá thì chát."),
    ("Đời sống & Nhà trọ", "Chủ trọ uy tín quá cơ, lúc thu tiền thì nhanh mà lúc hỏng nước gọi 3 ngày liền vẫn bơ đẹp."),
    ("Đời sống & Nhà trọ", "Cách âm phòng trọ tốt đến mức bạn phòng bên cạnh hắt hơi nhẹ một cái bên này cũng giật mình."),
    ("Đời sống & Nhà trọ", "Mạng internet khu trọ tốc độ cao quá cơ, tối đến vào học online là rớt mạng liên hoàn."),
    ("Hoạt động & CLB", "Sự kiện tổ chức chu đáo đến mức khán giả đến nơi phải đứng ngoài hành lang chịu nóng suốt 2 tiếng."),
    ("Hoạt động & CLB", "Ban tổ chức làm việc chuyên nghiệp quá cơ, hẹn phỏng vấn 2 giờ chiều mà 4 giờ vẫn chưa thấy ai gọi."),
    ("Hoạt động & CLB", "Quà tặng sự kiện hấp dẫn quá cơ, xếp hàng cả buổi trưa nắng nhận về tờ rơi quảng cáo."),
    ("Tìm đồ & Hỗ trợ", "An ninh tự giác cao đến mức để quên cái ô ở bàn học quay lại sau 5 phút đã bốc hơi không dấu vết."),
    ("Giao lưu & Khác", "Kỳ học này nhàn hạ quá cơ, mở mắt ra là ngập trong deadline với bài tập lớn muốn đau đầu."),
    ("Giao lưu & Khác", "Đi học ngày mưa trải nghiệm tuyệt vời quá cơ, đường tắc cứng đứng chôn chân ngoài đường 2 tiếng bực mình."),
    ("Giao lưu & Khác", "Nhóm làm bài tập lớn đoàn kết đến mức lúc chia việc ai cũng im re để một mình mình gánh còng lưng."),
    # --- 25 câu Chủ đề Đời sống / Mua sắm / Dịch vụ ---
    ("Đời sống & Nhà trọ", "Tuyệt vời quá cơ, đặt màu đen giao màu hồng chói lọi không mặc đi đâu được."),
    ("Đời sống & Nhà trọ", "Hàng xịn đến mức giặt 1 lần đã phai màu loang lổ khắp cả chậu quần áo."),
    ("Đời sống & Nhà trọ", "Shop làm ăn uy tín quá cơ, đặt size L mà giao size S cho trẻ con mặc vừa."),
    ("Đời sống & Nhà trọ", "Đóng gói cẩn thận đến mức mở bưu phẩm ra bên trong vỡ nát không còn nguyên mảnh nào."),
    ("Đời sống & Nhà trọ", "Cảm ơn shop rất nhiều vì đã bán cho mình món hàng lỗi kèm theo một cục tức to đùng."),
    ("Đời sống & Nhà trọ", "Giày bền đến mức mới xỏ chân đi bộ từ cổng trường vào lớp đã bung keo há mõm."),
    ("Đời sống & Nhà trọ", "Chăm sóc khách hàng chu đáo quá cơ, lúc chưa chuyển khoản thì rep 1 giây mà nhận hàng rách nhắn lại thì lơ đẹp."),
    ("Đời sống & Nhà trọ", "Tai nghe chất lượng đỉnh cao, mới cắm sạc lần đầu tiên đã bốc mùi khét lẹt rồi chết máy."),
    ("Đời sống & Nhà trọ", "Áo chống nắng cao cấp đến mức mặc ra đường 15 phút mà rát hết cả hai cánh tay."),
    ("Đời sống & Nhà trọ", "Giao hàng thần tốc quá cơ, đặt áo ấm từ đầu mùa đông đến lúc trời sang xuân mới nhận được."),
    ("Đời sống & Nhà trọ", "Pin dự phòng dung lượng khủng đến nỗi sạc được nửa cây pin điện thoại đã sập nguồn tắt ngúm."),
    ("Đời sống & Nhà trọ", "Quảng cáo chống nước tuyệt đối, mới dính vài giọt nước mưa màn hình đã liệt cảm ứng hoàn toàn."),
    ("Đời sống & Nhà trọ", "Bàn phím cơ gõ êm đến mức gõ bài lúc nửa đêm mà cả xóm trọ tưởng đang đập đá."),
    ("Đời sống & Nhà trọ", "Hàng chuẩn mẫu 100 phần trăm, đặt một đằng giao một nẻo nhìn chẳng khác gì giẻ lau."),
    ("Đời sống & Nhà trọ", "Dịch vụ sửa laptop chuyên nghiệp quá cơ, mang máy đi vệ sinh xong về bật không lên nguồn luôn."),
    ("Đời sống & Nhà trọ", "Bình giữ nhiệt xịn sò ghê, đổ nước đá vào bên trong mà vỏ bình bên ngoài chảy nước ướt nhẹp cả balo."),
    ("Đời sống & Nhà trọ", "Son môi chính hãng chuẩn đến mức đánh lên môi khô tróc vảy và mùi nhựa nồng nặc đau đầu."),
    ("Đời sống & Nhà trọ", "Ghế công thái học êm ái quá cơ, ngồi học 30 phút đã đau lưng mỏi cổ muốn vứt đi."),
    ("Đời sống & Nhà trọ", "Shop kiểm hàng kỹ đến mức gửi cho khách chiếc quần bị rách toạc cả túi sau và mất cúc."),
    ("Đời sống & Nhà trọ", "Đồ ăn giao tới tươi ngon quá cơ, mở hộp cơm ra đã bốc mùi ôi thiu phải đổ thẳng vào sọt rác."),
    ("Đời sống & Nhà trọ", "Chuột gaming nhạy đến mức bấm 5 lần mới nhận 1 lần làm thua luôn trận đấu bực cả mình."),
    ("Đời sống & Nhà trọ", "Kính chống ánh sáng xanh xịn đến nỗi đeo vào 10 phút là hoa mắt chóng mặt nhức đầu."),
    ("Đời sống & Nhà trọ", "Tủ nhựa lắp ghép chắc chắn quá cơ, mới để mấy quyển sách giáo trình lên đã sập gãy nát chốt."),
    ("Đời sống & Nhà trọ", "Mua hàng online đúng là trải nghiệm tuyệt vời, bỏ tiền thật ra để rước cục tức vào người."),
    ("Đời sống & Nhà trọ", "Chính sách đổi trả dễ dàng quá cơ, gửi video khui hàng bị vỡ nát mà shop vẫn đổ lỗi cho khách."),
]


def main() -> None:
    all_hard_negatives = (
        [("negated_pos", topic, text) for topic, text in LEVEL1_NEGATED_POSITIVES]
        + [("mixed_contrast", topic, text) for topic, text in LEVEL2_MIXED_CONTRAST]
        + [("sarcasm_irony", topic, text) for topic, text in LEVEL3_SARCASM_IRONY]
    )
    assert len(all_hard_negatives) == 150, f"Expected 150 sentences, got {len(all_hard_negatives)}"

    analyzer = PhoBERTSentimentAnalyzer(use_pretrained_backbone=False)

    with open(LABELED_CSV_PATH, mode="r", encoding="utf-8-sig") as f:
        existing_rows = list(csv.DictReader(f))
        fieldnames = [
            "id", "type", "time", "topic", "content",
            "cleaned_content", "likes", "label", "sentiment", "confidence",
        ]

    # Loại bỏ các dòng hard_neg_ cũ nếu chạy lại script để tránh nhân bản
    base_rows = [r for r in existing_rows if not str(r.get("id", "")).startswith("hard_neg_")]

    new_rows = []
    for idx, (cat_code, topic, text) in enumerate(all_hard_negatives, start=1):
        res = analyzer.predict(text)
        new_rows.append(
            {
                "id": f"hard_neg_{cat_code}_{idx:03d}",
                "type": "comment" if idx % 2 == 0 else "post",
                "time": "2026-11-11T16:00:00.000Z",
                "topic": topic,
                "content": text,
                "cleaned_content": res.preprocessed_text,
                "likes": (idx % 7) + 1,
                "label": "Tiêu cực",
                "sentiment": "Tiêu cực",
                "confidence": res.confidence,
            }
        )

    final_rows = base_rows + new_rows

    for target_csv in (LABELED_CSV_PATH, CRAWLER_CSV_PATH):
        if target_csv.parent.exists():
            with open(target_csv, mode="w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(final_rows)

    print("=" * 65)
    print("HOÀN TẤT BỔ SUNG 150 CÂU TIÊU CỰC KHÓ (HARD NEGATIVES)")
    print("=" * 65)
    print(f"- Số câu Cấp độ 1 (Phủ định từ tích cực) : {len(LEVEL1_NEGATED_POSITIVES)} câu")
    print(f"- Số câu Cấp độ 2 (Khen chê lẫn lộn)     : {len(LEVEL2_MIXED_CONTRAST)} câu")
    print(f"- Số câu Cấp độ 3 (Mỉa mai châm biếm)    : {len(LEVEL3_SARCASM_IRONY)} câu")
    print(f"- Tổng số câu Hard Negatives đã nối thêm : {len(new_rows)} câu")
    print(f"- Tổng số bản ghi trong {LABELED_CSV_PATH.name} : {len(final_rows):,} dòng (từ {len(base_rows):,} dòng gốc)")
    print("=" * 65)


if __name__ == "__main__":
    main()

