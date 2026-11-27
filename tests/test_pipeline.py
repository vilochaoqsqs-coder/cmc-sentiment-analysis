"""
Bộ kiểm thử tự động (Unit Tests) xác minh toàn bộ quy trình:
1. Ẩn danh thông tin cá nhân PII (SĐT, Email, MSSV) và băm ID.
2. Chuẩn hóa teencode không bị lặp 'đại học đại học cmc' và không biến 'ko bt' thành 'không bình thường'.
3. Đồng bộ tiền xử lý cụm nhiều từ ('điều hoà' -> 'điều hòa') và bảo toàn từ phủ định/chuyển ý.
4. Phân loại chủ đề theo ranh giới từ và suy luận cảm xúc với PhoBERT.

Cách chạy:
    python -m unittest discover -s tests -v
"""

from pathlib import Path
import sys
import unittest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.label_dataset import classify_topic
from model.preprocess import VietnameseTextPreprocessor, anonymize_pii, hash_record_id
from model.sentiment import DEFAULT_MODEL_DIR, PhoBERTSentimentAnalyzer


class TestPreprocessingAndPrivacy(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = VietnameseTextPreprocessor()

    def test_pii_anonymization(self) -> None:
        raw = "Liên hệ bạn Hào BIT250128 qua sđt 0336.964.799 hoặc mail sv@cmc-u.edu.vn nhé"
        masked = anonymize_pii(raw)
        self.assertIn("[MSSV]", masked)
        self.assertIn("[PHONE]", masked)
        self.assertIn("[EMAIL]", masked)
        self.assertNotIn("0336.964.799", masked)
        self.assertNotIn("BIT250128", masked)

    def test_hash_record_id_is_deterministic_and_irreversible(self) -> None:
        h1 = hash_record_id("1429766309137697", prefix="post")
        h2 = hash_record_id("1429766309137697", prefix="post")
        self.assertEqual(h1, h2)
        self.assertTrue(h1.startswith("post_"))
        self.assertNotIn("1429766309137697", h1)

    def test_no_duplicate_cmc_or_wrong_ko_bt(self) -> None:
        s1 = self.prep.clean_display_content("Sinh viên Trường Đại học CMC năng động")
        self.assertNotIn("đại học đại học", s1.lower())

        s2 = self.prep.clean_display_content("Em năm nhất nên ko bt đăng ký tín chỉ ở đâu")
        self.assertNotIn("không bình thường", s2.lower())

    def test_multiword_teencode_and_negation_preserved(self) -> None:
        cleaned = self.prep.clean_text("Phòng học điều hoà không hề mát nhưng bàn ghế đẹp")
        self.assertIn("điều hòa", cleaned)
        self.assertIn("không hề", cleaned)
        self.assertIn("nhưng", cleaned)

    def test_topic_word_boundary(self) -> None:
        self.assertEqual(
            classify_topic("Cho mình hỏi lịch thi môn Toán rời rạc kỳ này"),
            "Học vụ & Giảng viên",
        )
        self.assertEqual(
            classify_topic("Bạn nào nhặt được thẻ sinh viên để quên ở phòng 401"),
            "Tìm đồ & Hỗ trợ",
        )


class TestSentimentInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer = PhoBERTSentimentAnalyzer(
            model_name_or_path=DEFAULT_MODEL_DIR,
            use_pretrained_backbone=True,
        )

    def test_negated_positive_is_negative(self) -> None:
        res = self.analyzer.predict("Cổng đăng ký môn học kỳ này không hề mượt chút nào.")
        self.assertEqual(res.label, "Tiêu cực")

    def test_contrast_clause_is_negative(self) -> None:
        res = self.analyzer.predict("Giảng viên giảng bài khá hay tuy nhiên lúc sinh viên nhắn hỏi lại bị lơ đẹp.")
        self.assertEqual(res.label, "Tiêu cực")

    def test_positive_feedback(self) -> None:
        res = self.analyzer.predict("Thầy giảng bài dễ hiểu cực kỳ, phòng thực hành hiện đại.")
        self.assertEqual(res.label, "Tích cực")

    def test_profanity_insults_and_slang(self) -> None:
        negative_curses = [
            "ngu vl",
            "nguuuu vlll",
            "dốt vcl",
            "làm ăn như cc",
            "đ*o hiểu xếp lịch kiểu gì",
            "óc chó thực sự",
            "lag vl",
            "chan vl",
            "thái độ bố láo mất dạy",
        ]
        for s in negative_curses:
            res = self.analyzer.predict(s)
            self.assertEqual(res.label, "Tiêu cực", msg=f"Failed on negative curse: {s} -> {res.label}")

        # Tiếng lóng đi kèm tính từ khen ngợi vẫn phải là Tích cực
        pos_slang = self.analyzer.predict("Phòng thực hành máy tính mới xịn vl")
        self.assertEqual(pos_slang.label, "Tích cực")

        # Từ thông thường có âm gần giống ('đi ngủ', 'mọi người') không bị bắt nhầm thành 'ngu'
        neutral_normal = self.analyzer.predict("Mọi người hôm nay đi ngủ lúc mấy giờ vậy?")
        self.assertNotEqual(neutral_normal.label, "Tiêu cực")


if __name__ == "__main__":
    unittest.main()
