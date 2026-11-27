"""
Kịch bản chạy ngầm (Background Scheduler) sử dụng APScheduler để tự động
kích hoạt `run_daily_update()` vào lúc 23:00 mỗi ngày.

Cách chạy:
    python scheduler.py
    python scheduler.py --run-now   # Chạy thử ngay lập tức 1 lần trước khi vào chế độ hẹn giờ 23:00
"""

import argparse
from datetime import datetime
import logging
from pathlib import Path
import sys

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd

from crawler.daily_pipeline import CSV_PATH, run_daily_update
from model.alerting import AlertThresholds, evaluate_recent_window_alert

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CMC_Daily_Scheduler")


def scheduled_job() -> None:
    """Công việc tự động chạy lúc 23:00 mỗi ngày."""
    logger.info("Bắt đầu tiến trình tự động cào và phân tích bài viết mới (Daily Cronjob)...")
    try:
        new_records = run_daily_update()
        logger.info(
            "Hoàn tất Daily Cronjob! Đã thêm mới %d bản ghi vào data/processed/cmc_dataset_labeled.csv.",
            new_records,
        )
        if CSV_PATH.exists():
            df_latest = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
            recent_alert = evaluate_recent_window_alert(
                df_latest,
                thresholds=AlertThresholds.from_env(),
            )
            if recent_alert.is_triggered:
                logger.warning(
                    "[%s] %s — %s",
                    recent_alert.level_label_vn.upper(),
                    recent_alert.title,
                    recent_alert.message,
                )
    except Exception as exc:
        logger.error("Lỗi khi thực thi run_daily_update(): %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="APScheduler tự động chạy run_daily_update() vào 23:00 mỗi ngày."
    )
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="Chạy ngay lập tức run_daily_update() một lần khi vừa khởi động.",
    )
    args = parser.parse_args()

    if args.run_now:
        scheduled_job()

    scheduler = BlockingScheduler(timezone="Asia/Ho_Chi_Minh")
    scheduler.add_job(
        scheduled_job,
        trigger=CronTrigger(hour=23, minute=0, timezone="Asia/Ho_Chi_Minh"),
        id="cmc_daily_phobert_pipeline",
        name="Cào bài mới từ Facebook Group CMC & dự đoán cảm xúc PhoBERT lúc 23:00 hàng ngày",
        replace_existing=True,
    )

    logger.info("===============================================================")
    logger.info("  CMC SENTIMENT ANALYSIS - DAILY CRONJOB SCHEDULER (23:00)     ")
    logger.info("===============================================================")
    logger.info("Thời gian hệ thống hiện tại: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Đã đặt lịch chạy `run_daily_update()` tự động vào 23:00 mỗi ngày (Asia/Ho_Chi_Minh).")
    logger.info("Nhấn Ctrl+C để dừng tiến trình chạy ngầm.")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Đã dừng tiến trình APScheduler.")


if __name__ == "__main__":
    main()

