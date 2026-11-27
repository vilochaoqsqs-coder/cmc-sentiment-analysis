"""
Script phân loại chủ đề (theo Regex ranh giới từ) và gán nhãn cảm xúc 3 lớp
(`Tích cực`, `Bình thường`, `Tiêu cực`) bằng mô hình PhoBERT fine-tuned thực tế
(`model/cmc_phobert_sentiment`, `use_pretrained_backbone=True`) trên toàn bộ bản ghi
trong `data/processed/cmc_dataset_clean.csv`, xuất ra `data/processed/cmc_dataset_labeled.csv`.

Cách chạy:
    python scripts/label_dataset.py
"""

import csv
from pathlib import Path
import re
import sys
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.sentiment import DEFAULT_MODEL_DIR, PhoBERTSentimentAnalyzer

INPUT_CSV_PATH = BASE_DIR / "data" / "processed" / "cmc_dataset_clean.csv"
OUTPUT_CSV_PATH = BASE_DIR / "data" / "processed" / "cmc_dataset_labeled.csv"

TOPIC_RULES: Dict[str, List[str]] = {
    "Hoạt động & CLB": [
        "câu lạc bộ", "clb", "casting", "tuyển thành viên", "gen", "fest",
        "sự kiện", "ban nhạc", "nhảy", "múa", "khởi nghiệp", "hatch", "gim",
        "the ix", "okc", "rebels", "esport", "free fire", "ctf", "giải đấu",
        "tình nguyện", "club day",
    ],
    "Đời sống & Nhà trọ": [
        "trọ", "roommate", "roomate", "ở ghép", "phòng ở", "tiền phòng",
        "vệ sinh khép kín", "vạn phúc", "hà đông", "căng tin", "đồ ăn",
        "gửi xe", "xe điện", "ship", "billiards", "minecraft", "server",
    ],
    "Tìm đồ & Hỗ trợ": [
        "để quên", "nhặt được", "đánh rơi", "tìm lại", "thẻ sinh viên",
        "móc khoá", "chìa khoá", "ipad", "sạc dự phòng", "điện thoại",
        "khảo sát", "xin lại", "hậu tạ",
    ],
    "Cơ sở vật chất & CNTT": [
        "cơ sở vật chất", "phòng thực hành", "phòng học", "tầng", "cơ sở 1",
        "cơ sở 2", "wifi", "mạng", "điều hòa", "thư viện", "thang máy",
        "itest", "đăng ký môn học", "cổng thông tin",
    ],
    "Học vụ & Giảng viên": [
        "giảng viên", "thầy", "cô", "môn", "học phần", "tín chỉ", "lịch thi",
        "lịch học", "bài tập", "hạn nộp bài", "điểm", "qua môn", "trượt môn",
        "công tác sinh viên", "học bổng", "thực tập", "tiếng anh", "toán",
    ],
}

COMPILED_TOPIC_PATTERNS: Dict[str, List[re.Pattern]] = {
    topic: [
        re.compile(rf"(?<!\w){re.escape(kw.strip())}(?!\w)", flags=re.IGNORECASE)
        for kw in kws
    ]
    for topic, kws in TOPIC_RULES.items()
}


def classify_topic(text: str) -> str:
    """Phân loại chủ đề thảo luận sinh viên theo ranh giới từ (tránh khớp chuỗi con sai)."""
    if not text:
        return "Giao lưu & Khác"
    best_topic = "Giao lưu & Khác"
    best_score = 0
    for topic, patterns in COMPILED_TOPIC_PATTERNS.items():
        score = sum(1 for pat in patterns if pat.search(text))
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def main() -> None:
    if not INPUT_CSV_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {INPUT_CSV_PATH}")

    analyzer = PhoBERTSentimentAnalyzer(
        model_name_or_path=DEFAULT_MODEL_DIR,
        use_pretrained_backbone=True,
    )
    print(f"🚀 Đang gán nhãn với Engine: {analyzer.backend_status}")

    with open(INPUT_CSV_PATH, mode="r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    contents = [row.get("content", "") for row in rows]
    predictions = analyzer.predict_batch(contents, batch_size=32)

    labeled_rows = []
    label_counts = {"Tích cực": 0, "Bình thường": 0, "Tiêu cực": 0}
    topic_counts: Dict[str, int] = {}

    for row, res in zip(rows, predictions):
        content = row.get("content", "")
        topic = classify_topic(content)

        label_counts[res.label] = label_counts.get(res.label, 0) + 1
        topic_counts[topic] = topic_counts.get(topic, 0) + 1

        labeled_rows.append(
            {
                "id": row.get("id", ""),
                "type": row.get("type", "post"),
                "time": row.get("time", ""),
                "topic": topic,
                "content": content,
                "cleaned_content": res.preprocessed_text,
                "likes": int(row.get("likes", 0) or 0),
                "label": res.label,
                "sentiment": res.label,
                "confidence": res.confidence,
            }
        )

    fieldnames = [
        "id",
        "type",
        "time",
        "topic",
        "content",
        "cleaned_content",
        "likes",
        "label",
        "sentiment",
        "confidence",
    ]
    with open(OUTPUT_CSV_PATH, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labeled_rows)

    print("=" * 65)
    print(f"HOÀN TẤT GÁN NHÃN BẰNG PHOBERT ({len(labeled_rows):,} BẢN GHI)")
    print("=" * 65)
    for lbl, cnt in label_counts.items():
        pct = (cnt / len(labeled_rows) * 100) if labeled_rows else 0.0
        print(f"  - {lbl:<12}: {cnt:>5,} ({pct:.1f}%)")
    print("=" * 65)


if __name__ == "__main__":
    main()
