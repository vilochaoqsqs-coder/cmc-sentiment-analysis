"""
Bộ kiểm thử tự động (Unit Tests & Streamlit AppTest) cho Hệ thống Cảnh báo Sớm Quan điểm Tiêu cực:
1. Phân tầng mức độ cảnh báo (`normal`, `low_sample`, `warning`, `critical`) và chống báo động giả cỡ mẫu nhỏ.
2. Phát hiện điểm nóng theo chủ đề (`detect_topic_hotspots`) và khuyến nghị hành động theo phòng ban.
3. Phát hiện ngày bùng phát tiêu cực (`detect_time_spikes`) và trích xuất bài phản ánh ưu tiên (`extract_priority_negative_records`).
4. Lưu nhật ký cảnh báo (`record_alert_log`) trên thư mục tạm an toàn.
5. Kiểm thử giao diện Streamlit (`AppTest`) đảm bảo Dashboard và các tab cảnh báo vận hành không phát sinh lỗi.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.alerting import (
    AlertThresholds,
    detect_time_spikes,
    detect_topic_hotspots,
    evaluate_recent_window_alert,
    evaluate_sentiment_alert,
    extract_priority_negative_records,
    record_alert_log,
)


class TestSentimentAlertEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.thresholds = AlertThresholds(
            warning_pct=25.0,
            critical_pct=40.0,
            min_samples=5,
            recent_window_days=7,
        )

    def test_empty_and_low_sample_guard(self) -> None:
        empty_res = evaluate_sentiment_alert(pd.DataFrame(), thresholds=self.thresholds)
        self.assertEqual(empty_res.level, "normal")
        self.assertFalse(empty_res.is_triggered)

        # Chỉ có 3 bản ghi (nhỏ hơn min_samples=5) dù 2/3 tiêu cực -> low_sample, không báo động giả
        small_df = pd.DataFrame(
            {
                "label": ["Tiêu cực", "Tiêu cực", "Bình thường"],
                "topic": ["Học vụ & Giảng viên"] * 3,
            }
        )
        low_res = evaluate_sentiment_alert(small_df, thresholds=self.thresholds)
        self.assertEqual(low_res.level, "low_sample")
        self.assertFalse(low_res.is_triggered)

    def test_warning_and_critical_levels(self) -> None:
        # 30% tiêu cực (6/20) -> warning
        warn_df = pd.DataFrame(
            {
                "label": ["Tiêu cực"] * 6 + ["Bình thường"] * 10 + ["Tích cực"] * 4,
                "topic": ["Học vụ & Giảng viên"] * 20,
            }
        )
        warn_res = evaluate_sentiment_alert(warn_df, scope_name="Học vụ", thresholds=self.thresholds)
        self.assertEqual(warn_res.level, "warning")
        self.assertTrue(warn_res.is_triggered)
        self.assertAlmostEqual(warn_res.neg_pct, 30.0)
        self.assertTrue(any("Phòng Đào tạo" in act for act in warn_res.recommended_actions))

        # 50% tiêu cực (10/20) -> critical
        crit_df = pd.DataFrame(
            {
                "label": ["Tiêu cực"] * 10 + ["Bình thường"] * 6 + ["Tích cực"] * 4,
                "topic": ["Cơ sở vật chất & CNTT"] * 20,
            }
        )
        crit_res = evaluate_sentiment_alert(crit_df, scope_name="CSVC", thresholds=self.thresholds)
        self.assertEqual(crit_res.level, "critical")
        self.assertTrue(crit_res.is_triggered)
        self.assertAlmostEqual(crit_res.neg_pct, 50.0)
        self.assertTrue(any("CNTT" in act for act in crit_res.recommended_actions))

    def test_topic_hotspots_ranking(self) -> None:
        df = pd.DataFrame(
            {
                "topic": (
                    ["Cơ sở vật chất & CNTT"] * 10
                    + ["Học vụ & Giảng viên"] * 10
                    + ["Giao lưu & Khác"] * 10
                ),
                "label": (
                    ["Tiêu cực"] * 5 + ["Bình thường"] * 5          # 50% -> critical
                    + ["Tiêu cực"] * 3 + ["Bình thường"] * 7        # 30% -> warning
                    + ["Tiêu cực"] * 1 + ["Bình thường"] * 9        # 10% -> normal
                ),
                "confidence": [0.91] * 30,
            }
        )
        hotspots = detect_topic_hotspots(df, thresholds=self.thresholds)
        self.assertEqual(len(hotspots), 3)
        self.assertEqual(hotspots.iloc[0]["topic"], "Cơ sở vật chất & CNTT")
        self.assertEqual(hotspots.iloc[0]["level"], "critical")
        self.assertEqual(hotspots.iloc[1]["topic"], "Học vụ & Giảng viên")
        self.assertEqual(hotspots.iloc[1]["level"], "warning")
        self.assertEqual(hotspots.iloc[2]["level"], "normal")

    def test_time_spikes_and_priority_records(self) -> None:
        df = pd.DataFrame(
            {
                "time": (
                    ["2026-11-26T08:00:00Z"] * 6
                    + ["2026-11-25T08:00:00Z"] * 6
                ),
                "topic": ["Cơ sở vật chất & CNTT"] * 12,
                "content": [f"Phản ánh số {i}" for i in range(12)],
                "label": (
                    ["Tiêu cực"] * 4 + ["Bình thường"] * 2   # 2026-11-26: 66.7% -> critical
                    + ["Bình thường"] * 6                    # 2026-11-25: 0% -> normal
                ),
                "confidence": [0.70, 0.95, 0.80, 0.85, 0.90, 0.90] + [0.80] * 6,
                "likes": [1, 15, 3, 0, 0, 0] + [0] * 6,
            }
        )
        spikes = detect_time_spikes(df, thresholds=self.thresholds, only_triggered=True)
        self.assertEqual(len(spikes), 1)
        self.assertEqual(spikes.iloc[0]["date_display"], "26/11/2026")
        self.assertEqual(spikes.iloc[0]["level"], "critical")

        recent = evaluate_recent_window_alert(df, thresholds=self.thresholds)
        self.assertTrue(recent.is_triggered)

        priority = extract_priority_negative_records(df, limit=5)
        self.assertEqual(len(priority), 4)
        # Bản ghi index 1 có confidence=0.95 & likes=15 phải đứng đầu
        self.assertEqual(priority.iloc[0]["content"], "Phản ánh số 1")

    def test_record_alert_log(self) -> None:
        df = pd.DataFrame(
            {
                "label": ["Tiêu cực"] * 6 + ["Bình thường"] * 4,
                "topic": ["Đời sống & Nhà trọ"] * 10,
            }
        )
        summary = evaluate_sentiment_alert(df, scope_name="Kiểm thử Log", thresholds=self.thresholds)
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "alerts_log.csv"
            saved = record_alert_log(summary, log_path=log_file)
            self.assertTrue(saved.exists())
            logged_df = pd.read_csv(saved, encoding="utf-8-sig")
            self.assertEqual(len(logged_df), 1)
            self.assertEqual(logged_df.iloc[0]["level"], "critical")


class TestDashboardAlertUI(unittest.TestCase):
    def test_streamlit_app_renders_alerts_without_exception(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(BASE_DIR / "app.py")
        at = AppTest.from_file(app_path, default_timeout=45).run()
        self.assertFalse(at.exception, msg=f"App raised exception: {at.exception}")
        # Với bộ dữ liệu thực tế có chủ đề Cơ sở vật chất & CNTT > 40% tiêu cực, cảnh báo phải xuất hiện
        self.assertTrue(
            len(at.error) > 0 or len(at.warning) > 0,
            "Expected at least one negative sentiment alert banner to render.",
        )


if __name__ == "__main__":
    unittest.main()
