import os
from pathlib import Path
import sys
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

# Thêm thư mục gốc dự án vào sys.path để Python tìm thấy package `model` và `data`
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data.extract_json_to_csv import (
    clean_whitespace,
    extract_comments_from_post,
    is_valid_text,
    load_teencode_normalizer,
    parse_likes,
)
from data.label_dataset import classify_topic
from model.sentiment import (
    DEFAULT_MODEL_DIR,
    PhoBERTSentimentAnalyzer,
    predict_sentiment,
)

# Tải API Token từ file .env
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

CSV_PATH = BASE_DIR / "data" / "cmc_dataset_labeled.csv"
CRAWLER_CSV_BACKUP_PATH = BASE_DIR / "crawler" / "cmc_dataset_labeled.csv"
TEENCODE_PATH = BASE_DIR / "data" / "teencode.json"


def run_daily_update(
    analyzer: Optional[PhoBERTSentimentAnalyzer] = None,
    results_limit: int = 20,
) -> int:
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    apify_token = os.getenv("APIFY_API_TOKEN", "").strip()
    group_url = os.getenv(
        "GROUP_URL", "https://www.facebook.com/groups/1077494534364878"
    ).strip()

    if not apify_token or apify_token == "dien_token_cua_ban_vao_day":
        raise ValueError(
            "Chưa cấu hình APIFY_API_TOKEN hợp lệ trong file `.env`. "
            "Vui lòng kiểm tra lại biến APIFY_API_TOKEN."
        )

    print("🚀 Bắt đầu cào dữ liệu mới từ Facebook Group...")
    client = ApifyClient(apify_token)

    # 1. Cấu hình Actor apify/facebook-groups-scraper (2chN8UQcH1CfxLRNE)
    run_input = {
        "startUrls": [{"url": group_url}],
        "resultsLimit": results_limit,
        "viewOption": "CHRONOLOGICAL",  # Lấy bài mới nhất
        "onlyPostsNewerThan": "2024-01-01",
    }

    print(f"⏳ Đang đợi Apify thu thập {results_limit} bài mới nhất từ {group_url} (khoảng 1-2 phút)...")
    run = client.actor("2chN8UQcH1CfxLRNE").call(run_input=run_input)
    dataset_id = (
        getattr(run, "default_dataset_id", None)
        or getattr(run, "defaultDatasetId", None)
        or (run.get("defaultDatasetId") if isinstance(run, dict) else None)
    )
    items = list(client.dataset(dataset_id).iterate_items())
    items = [item.model_dump() if hasattr(item, "model_dump") else dict(item) for item in items]
    print(f"📥 Đã tải về {len(items)} bài đăng từ Apify.")

    # 2. Đọc file CSV cũ để đối chiếu, tránh lưu trùng lặp cả id và content
    if CSV_PATH.exists():
        existing_df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
        existing_ids = set(existing_df["id"].dropna().astype(str).str.strip())
        existing_contents = set(
            existing_df["content"].dropna().astype(str).str.strip().str.lower()
        )
    else:
        existing_df = pd.DataFrame()
        existing_ids = set()
        existing_contents = set()

    normalize_teencode = load_teencode_normalizer(TEENCODE_PATH)
    if analyzer is None:
        analyzer = PhoBERTSentimentAnalyzer(
            model_name_or_path=DEFAULT_MODEL_DIR,
            use_pretrained_backbone=True,
        )

    new_rows = []

    # 3. Tách bài đăng (post) + bình luận (comment), chuẩn hóa teencode, phân loại topic & gán nhãn PhoBERT
    for item in items:
        if not isinstance(item, dict):
            continue

        # --- Xử lý bài viết chính (post) ---
        raw_post_text = clean_whitespace(item.get("text") or item.get("postText") or item.get("message") or "")
        shared = item.get("sharedPost")
        if isinstance(shared, dict):
            shared_text = clean_whitespace(shared.get("text") or shared.get("message") or "")
            if shared_text and shared_text not in raw_post_text:
                raw_post_text = f"{raw_post_text} {shared_text}".strip() if raw_post_text else shared_text

        if is_valid_text(raw_post_text, min_words=2):
            post_id = str(item.get("legacyId") or item.get("postId") or item.get("id") or "").strip()
            post_text = normalize_teencode(raw_post_text)
            post_key = post_text.lower()

            if (not post_id or post_id not in existing_ids) and post_key not in existing_contents:
                res = analyzer.predict(post_text)
                topic = classify_topic(post_text)
                new_rows.append(
                    {
                        "id": post_id,
                        "type": "post",
                        "time": item.get("time") or item.get("date") or "",
                        "topic": topic,
                        "content": post_text,
                        "cleaned_content": res.preprocessed_text,
                        "likes": parse_likes(
                            item.get("likesCount", item.get("likes", item.get("reactionLikeCount", 0)))
                        ),
                        "label": res.label,
                        "sentiment": res.label,
                        "confidence": res.confidence,
                    }
                )
                if post_id:
                    existing_ids.add(post_id)
                existing_contents.add(post_key)

        # --- Xử lý toàn bộ bình luận bên dưới bài viết (comments & topComments) ---
        for cmt in extract_comments_from_post(item):
            raw_cmt_text = clean_whitespace(cmt.get("text") or cmt.get("message") or "")
            if not is_valid_text(raw_cmt_text, min_words=2):
                continue

            cmt_id = str(cmt.get("commentId") or cmt.get("id") or "").strip()
            cmt_text = normalize_teencode(raw_cmt_text)
            cmt_key = cmt_text.lower()

            if (not cmt_id or cmt_id not in existing_ids) and cmt_key not in existing_contents:
                res = analyzer.predict(cmt_text)
                topic = classify_topic(cmt_text)
                new_rows.append(
                    {
                        "id": cmt_id,
                        "type": "comment",
                        "time": cmt.get("date") or cmt.get("time") or item.get("time") or "",
                        "topic": topic,
                        "content": cmt_text,
                        "cleaned_content": res.preprocessed_text,
                        "likes": parse_likes(
                            cmt.get("likesCount", cmt.get("likes", cmt.get("reactionLikeCount", 0)))
                        ),
                        "label": res.label,
                        "sentiment": res.label,
                        "confidence": res.confidence,
                    }
                )
                if cmt_id:
                    existing_ids.add(cmt_id)
                existing_contents.add(cmt_key)

    # 4. Đưa các bài mới lên đầu bảng (để dễ nhìn trên CSV và Web Dashboard) và lưu lại
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        updated_df = pd.concat([new_df, existing_df], ignore_index=True)
        updated_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
        if CRAWLER_CSV_BACKUP_PATH.parent.exists():
            updated_df.to_csv(CRAWLER_CSV_BACKUP_PATH, index=False, encoding="utf-8-sig")
        print(f"✅ Đã tự động phân tích và thêm {len(new_rows)} bài viết/bình luận mới!")
        return len(new_rows)
    else:
        # Đồng bộ luôn file crawler/cmc_dataset_labeled.csv nếu chưa khớp
        if not existing_df.empty and CRAWLER_CSV_BACKUP_PATH.parent.exists():
            existing_df.to_csv(CRAWLER_CSV_BACKUP_PATH, index=False, encoding="utf-8-sig")
        print("ℹ️ Không có bài viết nào mới để cập nhật.")
        return 0


if __name__ == "__main__":
    run_daily_update()
