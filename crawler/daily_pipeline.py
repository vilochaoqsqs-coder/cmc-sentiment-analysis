import os
from pathlib import Path
import sys
from typing import Optional

import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=None, override=False) -> bool:
        if dotenv_path and Path(dotenv_path).exists():
            for line in Path(dotenv_path).read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    k, v = k.strip(), v.strip().strip('"').strip("'")
                    if override or k not in os.environ:
                        os.environ[k] = v
            return True
        return False

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.extract_json_to_csv import (
    clean_whitespace,
    extract_comments_from_post,
    is_valid_text,
    parse_likes,
)
from scripts.label_dataset import classify_topic
from model.alerting import (
    AlertThresholds,
    evaluate_recent_window_alert,
    evaluate_sentiment_alert,
    record_alert_log,
    send_webhook_alert,
)
from model.preprocess import VietnameseTextPreprocessor, hash_record_id
from model.sentiment import DEFAULT_MODEL_DIR, PhoBERTSentimentAnalyzer

ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

CSV_PATH = BASE_DIR / "data" / "processed" / "cmc_dataset_labeled.csv"
TEENCODE_PATH = BASE_DIR / "data" / "dictionaries" / "teencode.json"


def run_daily_update(
    analyzer: Optional[PhoBERTSentimentAnalyzer] = None,
    results_limit: int = 20,
    thresholds: Optional[AlertThresholds] = None,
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

    run_input = {
        "startUrls": [{"url": group_url}],
        "resultsLimit": results_limit,
        "viewOption": "CHRONOLOGICAL",
        "onlyPostsNewerThan": "2024-01-01",
    }

    print(f"⏳ Đang đợi Apify thu thập {results_limit} bài mới nhất từ {group_url}...")
    try:
        from apify_client import ApifyClient

        client = ApifyClient(apify_token)
        run = client.actor("2chN8UQcH1CfxLRNE").call(run_input=run_input)
        dataset_id = (
            getattr(run, "default_dataset_id", None)
            or getattr(run, "defaultDatasetId", None)
            or (run.get("defaultDatasetId") if isinstance(run, dict) else None)
        )
        items = list(client.dataset(dataset_id).iterate_items())
        items = [item.model_dump() if hasattr(item, "model_dump") else dict(item) for item in items]
    except ImportError:
        import requests

        resp = requests.post(
            "https://api.apify.com/v2/acts/2chN8UQcH1CfxLRNE/run-sync-get-dataset-items",
            params={"token": apify_token},
            json=run_input,
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        items = data if isinstance(data, list) else []

    print(f"📥 Đã tải về {len(items)} bài đăng từ Apify.")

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

    preprocessor = VietnameseTextPreprocessor(teencode_path=TEENCODE_PATH)
    if analyzer is None:
        analyzer = PhoBERTSentimentAnalyzer(
            model_name_or_path=DEFAULT_MODEL_DIR,
            use_pretrained_backbone=True,
        )

    new_rows = []

    for item in items:
        if not isinstance(item, dict):
            continue

        raw_post_text = clean_whitespace(item.get("text") or item.get("postText") or item.get("message") or "")
        shared = item.get("sharedPost")
        if isinstance(shared, dict):
            shared_text = clean_whitespace(shared.get("text") or shared.get("message") or "")
            if shared_text and shared_text not in raw_post_text:
                raw_post_text = f"{raw_post_text} {shared_text}".strip() if raw_post_text else shared_text

        post_text = preprocessor.clean_display_content(raw_post_text)
        if is_valid_text(post_text, min_words=2):
            raw_pid = str(item.get("legacyId") or item.get("postId") or item.get("id") or post_text).strip()
            hashed_pid = hash_record_id(raw_pid, prefix="post")
            post_key = post_text.lower()

            if hashed_pid not in existing_ids and post_key not in existing_contents:
                res = analyzer.predict(post_text)
                topic = classify_topic(post_text)
                new_rows.append(
                    {
                        "id": hashed_pid,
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
                existing_ids.add(hashed_pid)
                existing_contents.add(post_key)

        for cmt in extract_comments_from_post(item):
            raw_cmt_text = clean_whitespace(cmt.get("text") or cmt.get("message") or "")
            cmt_text = preprocessor.clean_display_content(raw_cmt_text)
            if not is_valid_text(cmt_text, min_words=2):
                continue

            raw_cid = str(cmt.get("commentId") or cmt.get("id") or cmt_text).strip()
            hashed_cid = hash_record_id(raw_cid, prefix="cmt")
            cmt_key = cmt_text.lower()

            if hashed_cid not in existing_ids and cmt_key not in existing_contents:
                res = analyzer.predict(cmt_text)
                topic = classify_topic(cmt_text)
                new_rows.append(
                    {
                        "id": hashed_cid,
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
                existing_ids.add(hashed_cid)
                existing_contents.add(cmt_key)

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        updated_df = pd.concat([new_df, existing_df], ignore_index=True)
        updated_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
        print(f"✅ Đã tự động phân tích và thêm {len(new_rows)} bài viết/bình luận mới!")

        alert_cfg = thresholds or AlertThresholds.from_env()
        batch_alert = evaluate_sentiment_alert(
            new_df,
            scope_name=f"Đợt cập nhật mới ({len(new_rows)} thảo luận)",
            thresholds=alert_cfg,
        )
        recent_alert = evaluate_recent_window_alert(updated_df, thresholds=alert_cfg)

        active_alert = batch_alert if batch_alert.is_triggered else (
            recent_alert if recent_alert.is_triggered else None
        )
        if active_alert is not None:
            icon = "🚨" if active_alert.level == "critical" else "⚠️"
            print(f"{icon} [{active_alert.title}]")
            print(f"   ↳ {active_alert.message}")
            if active_alert.recommended_actions:
                print(f"   ↳ Khuyến nghị: {active_alert.recommended_actions[0]}")
            log_file = record_alert_log(active_alert)
            print(f"   ↳ Đã lưu nhật ký cảnh báo tại: {log_file}")
            if send_webhook_alert(active_alert):
                print("   ↳ Đã gửi thông báo cảnh báo qua ALERT_WEBHOOK_URL!")

        return len(new_rows)

    print("ℹ️ Không có bài viết nào mới để cập nhật.")
    return 0


if __name__ == "__main__":
    run_daily_update()
