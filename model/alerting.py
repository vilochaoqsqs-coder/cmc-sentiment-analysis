"""
Hệ thống Cảnh báo Sớm Quan điểm Tiêu cực (Negative Sentiment Early Warning System)
cho cộng đồng sinh viên Trường Đại học CMC.

Chức năng chính:
1. Đánh giá mức độ tiêu cực trên tập dữ liệu bất kỳ (Toàn cục, Bộ lọc, Theo ngày, Cửa sổ trượt 7 ngày, Lô dữ liệu mới).
2. Phân tầng cảnh báo 3 cấp độ có kiểm soát cỡ mẫu tối thiểu (`min_samples`) chống báo động giả:
   - `critical` (Khẩn cấp): Tỷ lệ tiêu cực >= ngưỡng khẩn cấp (mặc định 40%) hoặc nhãn Tiêu cực chiếm đa số tuyệt đối.
   - `warning` (Cảnh báo): Tỷ lệ tiêu cực >= ngưỡng cảnh báo (mặc định 25%) hoặc lượng phản ánh tiêu cực vượt tích cực đáng kể.
   - `low_sample` (Theo dõi mẫu nhỏ): Tỷ lệ tiêu cực cao nhưng tổng thảo luận < `min_samples`.
   - `normal` (Ổn định): Tỷ lệ tiêu cực nằm trong ngưỡng an toàn.
3. Phát hiện Điểm nóng theo Chủ đề (`detect_topic_hotspots`) và Đợt bùng phát theo Ngày (`detect_time_spikes`).
4. Đề xuất hành động xử lý cụ thể cho từng phòng ban chức năng của Trường Đại học CMC.
5. Lưu nhật ký cảnh báo (`sentiment_alerts_log.csv`) và gửi thông báo qua Webhook (`ALERT_WEBHOOK_URL`) khi chạy tự động.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ALERT_LOG_PATH = BASE_DIR / "data" / "processed" / "sentiment_alerts_log.csv"
VN_TZ = timezone(timedelta(hours=7))

TOPIC_RECOMMENDATIONS: Dict[str, str] = {
    "Cơ sở vật chất & CNTT": (
        "Phối hợp Phòng Quản trị Thiết bị & CNTT rà soát hạ tầng Wi-Fi, phòng thực hành máy tính, "
        "điều hòa, thang máy và độ ổn định của cổng đăng ký tín chỉ."
    ),
    "Học vụ & Giảng viên": (
        "Chuyển phản ánh tới Phòng Đào tạo kiểm tra lịch học/lịch thi trùng ca, quy trình đăng ký học phần, "
        "tiến độ phản hồi sinh viên và chất lượng giảng dạy."
    ),
    "Đời sống & Nhà trọ": (
        "Phối hợp Phòng Công tác Sinh viên (CTSV) & bộ phận an ninh kiểm tra khu vực nhà xe, "
        "cảnh báo an toàn tài sản và hỗ trợ thông tin nhà trọ uy tín."
    ),
    "Tìm đồ & Hỗ trợ": (
        "Hỗ trợ đăng tin tìm đồ thất lạc qua kênh CTSV / quầy lễ tân cơ sở 1 & cơ sở 2, "
        "đồng thời nhắc nhở sinh viên bảo quản tài sản cá nhân."
    ),
    "Hoạt động & CLB": (
        "Trao đổi với Đoàn Thanh niên & Ban Chủ nhiệm các CLB để cải thiện khâu tổ chức sự kiện, "
        "âm thanh hội trường và kênh truyền thông đăng ký."
    ),
    "Giao lưu & Khác": (
        "Theo dõi sát các cuộc thảo luận bức xúc chung hoặc bình luận tiêu cực có tương tác cao "
        "để kịp thời giải đáp, định hướng thông tin chính thống."
    ),
}

DEFAULT_RECOMMENDATION = (
    "Rà soát các bài đăng và bình luận tiêu cực có độ tin cậy và lượt tương tác cao để phản hồi kịp thời."
)

LEVEL_LABELS_VN: Dict[str, str] = {
    "critical": "Khẩn cấp",
    "warning": "Cảnh báo",
    "low_sample": "Mẫu nhỏ cần theo dõi",
    "normal": "Ổn định",
}

LEVEL_BADGES_VN: Dict[str, str] = {
    "critical": "🚨 Khẩn cấp",
    "warning": "⚠️ Cảnh báo",
    "low_sample": "🔍 Mẫu nhỏ",
    "normal": "✅ Ổn định",
}

SEVERITY_RANK: Dict[str, int] = {
    "critical": 0,
    "warning": 1,
    "low_sample": 2,
    "normal": 3,
}


@dataclass(frozen=True)
class AlertThresholds:
    """Cấu hình ngưỡng kích hoạt cảnh báo quan điểm tiêu cực."""

    warning_pct: float = 25.0
    critical_pct: float = 40.0
    min_samples: int = 5
    recent_window_days: int = 7

    def __post_init__(self) -> None:
        if self.warning_pct < 0 or self.warning_pct > 100:
            raise ValueError("warning_pct phải nằm trong khoảng [0, 100].")
        if self.critical_pct < self.warning_pct or self.critical_pct > 100:
            raise ValueError("critical_pct phải lớn hơn hoặc bằng warning_pct và <= 100.")
        if self.min_samples < 1:
            raise ValueError("min_samples phải >= 1.")
        if self.recent_window_days < 1:
            raise ValueError("recent_window_days phải >= 1.")

    @classmethod
    def from_env(cls) -> "AlertThresholds":
        """Đọc cấu hình ngưỡng cảnh báo từ biến môi trường (nếu có), ngược lại dùng giá trị mặc định chuẩn."""

        def _parse_float(key: str, default: float) -> float:
            raw = os.getenv(key, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        def _parse_int(key: str, default: int) -> int:
            raw = os.getenv(key, "").strip()
            if not raw:
                return default
            try:
                return max(1, int(raw))
            except ValueError:
                return default

        warn = max(5.0, min(95.0, _parse_float("ALERT_WARNING_PCT", 25.0)))
        crit = max(warn + 5.0, min(100.0, _parse_float("ALERT_CRITICAL_PCT", 40.0)))
        min_n = _parse_int("ALERT_MIN_SAMPLES", 5)
        win_days = _parse_int("ALERT_RECENT_WINDOW_DAYS", 7)
        return cls(
            warning_pct=warn,
            critical_pct=crit,
            min_samples=min_n,
            recent_window_days=win_days,
        )


@dataclass
class AlertSummary:
    """Kết quả đánh giá cảnh báo tiêu cực cho một phạm vi dữ liệu."""

    scope_name: str
    level: str  # "critical" | "warning" | "low_sample" | "normal"
    total_count: int
    neg_count: int
    neu_count: int
    pos_count: int
    neg_pct: float
    neu_pct: float
    pos_pct: float
    dominant_label: str
    title: str
    message: str
    top_negative_topics: List[Tuple[str, int, float]] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)

    @property
    def is_triggered(self) -> bool:
        """Trả về True khi cảnh báo chính thức được kích hoạt (warning hoặc critical)."""
        return self.level in {"warning", "critical"}

    @property
    def level_label_vn(self) -> str:
        return LEVEL_LABELS_VN.get(self.level, "Ổn định")


def _ensure_label_column(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if "label" in df.columns:
        return df
    out = df.copy()
    if "sentiment" in out.columns:
        out["label"] = out["sentiment"]
    else:
        out["label"] = "Bình thường"
    return out


def _ensure_local_datetime(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if "local_dt" in df.columns and "local_date" in df.columns:
        return df
    out = df.copy()
    if "time" in out.columns:
        parsed_dt = pd.to_datetime(out["time"], errors="coerce", utc=True)
        out["local_dt"] = parsed_dt.dt.tz_convert(VN_TZ)
        out["local_date"] = out["local_dt"].dt.date
    else:
        out["local_dt"] = pd.NaT
        out["local_date"] = pd.NaT
    return out


def get_topic_recommendation(topic: str) -> str:
    """Lấy khuyến nghị hành động tương ứng với chủ đề thảo luận."""
    return TOPIC_RECOMMENDATIONS.get(str(topic).strip(), DEFAULT_RECOMMENDATION)


def classify_alert_level(
    total_count: int,
    neg_count: int,
    neu_count: int,
    pos_count: int,
    thresholds: AlertThresholds,
) -> str:
    """
    Xác định cấp độ cảnh báo dựa trên tỷ lệ tiêu cực, tương quan giữa các nhãn và cỡ mẫu tối thiểu.
    """
    if total_count <= 0 or neg_count <= 0:
        return "normal"

    neg_pct = (neg_count / total_count) * 100.0

    if total_count < thresholds.min_samples:
        if neg_pct >= thresholds.warning_pct:
            return "low_sample"
        return "normal"

    # Khẩn cấp khi vượt ngưỡng critical HOẶC Tiêu cực chiếm đa số cao nhất trong 3 nhãn
    is_neg_dominant = neg_count >= pos_count and neg_count >= neu_count and neg_pct >= thresholds.warning_pct
    if neg_pct >= thresholds.critical_pct or is_neg_dominant:
        return "critical"

    # Cảnh báo khi vượt ngưỡng warning HOẶC lượng tiêu cực vượt hẳn tích cực ở mức đáng kể
    if neg_pct >= thresholds.warning_pct or (
        neg_count > pos_count and neg_pct >= thresholds.warning_pct * 0.85
    ):
        return "warning"

    return "normal"


def evaluate_sentiment_alert(
    df: pd.DataFrame,
    scope_name: str = "Toàn bộ thảo luận",
    thresholds: Optional[AlertThresholds] = None,
) -> AlertSummary:
    """Đánh giá toàn diện mức độ tiêu cực trên tập dữ liệu `df` và sinh nội dung cảnh báo + khuyến nghị."""
    cfg = thresholds or AlertThresholds()
    work_df = _ensure_label_column(df)
    total = len(work_df)

    if total == 0:
        return AlertSummary(
            scope_name=scope_name,
            level="normal",
            total_count=0,
            neg_count=0,
            neu_count=0,
            pos_count=0,
            neg_pct=0.0,
            neu_pct=0.0,
            pos_pct=0.0,
            dominant_label="Chưa có dữ liệu",
            title=f"Chưa có dữ liệu thảo luận ({scope_name})",
            message="Không có bản ghi nào trong phạm vi đang chọn để đánh giá cảnh báo.",
        )

    neg_cnt = int((work_df["label"] == "Tiêu cực").sum())
    neu_cnt = int((work_df["label"] == "Bình thường").sum())
    pos_cnt = int((work_df["label"] == "Tích cực").sum())

    neg_pct = round(neg_cnt / total * 100.0, 1)
    neu_pct = round(neu_cnt / total * 100.0, 1)
    pos_pct = round(pos_cnt / total * 100.0, 1)

    counts = {"Tích cực": pos_cnt, "Bình thường": neu_cnt, "Tiêu cực": neg_cnt}
    dominant_label = max(counts, key=counts.get)

    level = classify_alert_level(total, neg_cnt, neu_cnt, pos_cnt, cfg)

    top_topics: List[Tuple[str, int, float]] = []
    actions: List[str] = []

    if "topic" in work_df.columns and neg_cnt > 0:
        neg_only = work_df[work_df["label"] == "Tiêu cực"]
        topic_totals = work_df["topic"].fillna("Chưa phân loại").value_counts()
        topic_neg_counts = neg_only["topic"].fillna("Chưa phân loại").value_counts()

        for topic_name, t_neg in topic_neg_counts.head(3).items():
            t_total = int(topic_totals.get(topic_name, t_neg))
            t_rate = round(int(t_neg) / t_total * 100.0, 1) if t_total else 0.0
            top_topics.append((str(topic_name), int(t_neg), t_rate))
            rec = get_topic_recommendation(str(topic_name))
            if rec not in actions:
                actions.append(rec)

    if not actions and neg_cnt > 0:
        actions.append(DEFAULT_RECOMMENDATION)

    topic_hint = ""
    if top_topics:
        formatted = ", ".join(
            f"**{t_name}** ({t_neg} phản ánh · {t_rate:.1f}%)"
            for t_name, t_neg, t_rate in top_topics[:2]
        )
        topic_hint = f" Tập trung nhiều nhất ở: {formatted}."

    if level == "critical":
        title = (
            f"CẢNH BÁO KHẨN CẤP ({scope_name}): Tỷ lệ tiêu cực đạt {neg_pct:.1f}% "
            f"({neg_cnt:,}/{total:,} thảo luận)"
        )
        message = (
            f"Quan điểm tiêu cực của sinh viên đang ở mức **nghiêm trọng** "
            f"(vượt ngưỡng khẩn cấp **{cfg.critical_pct:.0f}%** hoặc chiếm xu hướng áp đảo so với tích cực {pos_pct:.1f}%)."
            f"{topic_hint} Nhà trường cần kiểm tra và phản hồi sớm để giải tỏa bức xúc."
        )
    elif level == "warning":
        title = (
            f"CẢNH BÁO CHÚ Ý ({scope_name}): Tỷ lệ tiêu cực tăng lên {neg_pct:.1f}% "
            f"({neg_cnt:,}/{total:,} thảo luận)"
        )
        message = (
            f"Tỷ lệ ý kiến phàn nàn, băn khoăn đã chạm/vượt ngưỡng cảnh báo (**{cfg.warning_pct:.0f}%**), "
            f"trong khi tỷ lệ tích cực đạt **{pos_pct:.1f}%**."
            f"{topic_hint} Đề nghị theo dõi sát các phản ánh bên dưới."
        )
    elif level == "low_sample":
        title = (
            f"Theo dõi cỡ mẫu nhỏ ({scope_name}): {neg_cnt}/{total} thảo luận mang sắc thái tiêu cực ({neg_pct:.1f}%)"
        )
        message = (
            f"Tỷ lệ tiêu cực cao nhưng tổng số thảo luận ({total}) còn nhỏ hơn ngưỡng thống kê tối thiểu "
            f"(**{cfg.min_samples}** bản ghi), chưa kích hoạt báo động diện rộng.{topic_hint}"
        )
    else:
        title = f"Trạng thái ổn định ({scope_name}): Tỷ lệ tiêu cực ở mức {neg_pct:.1f}% ({neg_cnt:,}/{total:,})"
        message = (
            f"Tâm lý thảo luận chung đang trong vùng an toàn (dưới ngưỡng cảnh báo **{cfg.warning_pct:.0f}%**, "
            f"tích cực **{pos_pct:.1f}%** · bình thường **{neu_pct:.1f}%**)."
        )

    return AlertSummary(
        scope_name=scope_name,
        level=level,
        total_count=total,
        neg_count=neg_cnt,
        neu_count=neu_cnt,
        pos_count=pos_cnt,
        neg_pct=neg_pct,
        neu_pct=neu_pct,
        pos_pct=pos_pct,
        dominant_label=dominant_label,
        title=title,
        message=message,
        top_negative_topics=top_topics,
        recommended_actions=actions,
    )


def evaluate_recent_window_alert(
    df: pd.DataFrame,
    thresholds: Optional[AlertThresholds] = None,
    reference_dt: Optional[datetime] = None,
) -> AlertSummary:
    """Đánh giá cảnh báo trên cửa sổ trượt N ngày gần nhất (mặc định 7 ngày tính từ mốc dữ liệu mới nhất)."""
    cfg = thresholds or AlertThresholds()
    work_df = _ensure_local_datetime(_ensure_label_column(df))
    valid_dt = work_df.dropna(subset=["local_dt"])

    if valid_dt.empty:
        return evaluate_sentiment_alert(
            pd.DataFrame(),
            scope_name=f"{cfg.recent_window_days} ngày gần nhất",
            thresholds=cfg,
        )

    anchor = reference_dt if reference_dt is not None else valid_dt["local_dt"].max()
    cutoff = anchor - pd.Timedelta(days=cfg.recent_window_days)
    recent_df = valid_dt[valid_dt["local_dt"] >= cutoff]
    scope = (
        f"{cfg.recent_window_days} ngày gần nhất "
        f"({cutoff.strftime('%d/%m')} – {anchor.strftime('%d/%m/%Y')})"
    )
    return evaluate_sentiment_alert(recent_df, scope_name=scope, thresholds=cfg)


def detect_topic_hotspots(
    df: pd.DataFrame,
    thresholds: Optional[AlertThresholds] = None,
) -> pd.DataFrame:
    """
    Phân tích tỷ lệ tiêu cực theo từng Chủ đề để phát hiện 'Điểm nóng' (Hotspots)
    ngay cả khi tỷ lệ tiêu cực trung bình toàn trường vẫn thấp.
    """
    cfg = thresholds or AlertThresholds()
    cols = [
        "topic",
        "total",
        "neg_count",
        "neu_count",
        "pos_count",
        "neg_pct",
        "pos_pct",
        "high_conf_neg",
        "level",
        "status_vn",
        "recommendation",
    ]
    work_df = _ensure_label_column(df)
    if work_df.empty or "topic" not in work_df.columns:
        return pd.DataFrame(columns=cols)

    has_conf = "confidence" in work_df.columns
    rows = []
    for topic_name, grp in work_df.groupby(work_df["topic"].fillna("Chưa phân loại")):
        total = len(grp)
        neg_cnt = int((grp["label"] == "Tiêu cực").sum())
        neu_cnt = int((grp["label"] == "Bình thường").sum())
        pos_cnt = int((grp["label"] == "Tích cực").sum())
        neg_pct = round(neg_cnt / total * 100.0, 1) if total else 0.0
        pos_pct = round(pos_cnt / total * 100.0, 1) if total else 0.0

        if has_conf:
            conf_series = pd.to_numeric(grp["confidence"], errors="coerce").fillna(0.0)
            high_conf_neg = int(((grp["label"] == "Tiêu cực") & (conf_series >= 0.80)).sum())
        else:
            high_conf_neg = neg_cnt

        lvl = classify_alert_level(total, neg_cnt, neu_cnt, pos_cnt, cfg)
        rows.append(
            {
                "topic": str(topic_name),
                "total": total,
                "neg_count": neg_cnt,
                "neu_count": neu_cnt,
                "pos_count": pos_cnt,
                "neg_pct": neg_pct,
                "pos_pct": pos_pct,
                "high_conf_neg": high_conf_neg,
                "level": lvl,
                "status_vn": LEVEL_BADGES_VN.get(lvl, "✅ Ổn định"),
                "recommendation": get_topic_recommendation(str(topic_name)),
                "_rank": SEVERITY_RANK.get(lvl, 3),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(
        by=["_rank", "neg_pct", "neg_count"],
        ascending=[True, False, False],
    ).drop(columns=["_rank"]).reset_index(drop=True)
    return out_df


def detect_time_spikes(
    df: pd.DataFrame,
    thresholds: Optional[AlertThresholds] = None,
    only_triggered: bool = True,
) -> pd.DataFrame:
    """
    Phát hiện các ngày có tỷ lệ thảo luận tiêu cực bùng phát vượt ngưỡng cảnh báo.
    """
    cfg = thresholds or AlertThresholds()
    cols = [
        "date",
        "date_display",
        "total",
        "neg_count",
        "neu_count",
        "pos_count",
        "neg_pct",
        "level",
        "status_vn",
        "top_topic",
    ]
    work_df = _ensure_local_datetime(_ensure_label_column(df))
    valid_df = work_df.dropna(subset=["local_date"])
    if valid_df.empty:
        return pd.DataFrame(columns=cols)

    has_topic = "topic" in valid_df.columns
    rows = []
    for d_val, grp in valid_df.groupby("local_date"):
        total = len(grp)
        neg_cnt = int((grp["label"] == "Tiêu cực").sum())
        neu_cnt = int((grp["label"] == "Bình thường").sum())
        pos_cnt = int((grp["label"] == "Tích cực").sum())
        neg_pct = round(neg_cnt / total * 100.0, 1) if total else 0.0
        lvl = classify_alert_level(total, neg_cnt, neu_cnt, pos_cnt, cfg)

        if only_triggered and lvl not in {"warning", "critical"}:
            continue

        top_topic = "—"
        if has_topic and neg_cnt > 0:
            neg_topics = grp[grp["label"] == "Tiêu cực"]["topic"].dropna()
            if not neg_topics.empty:
                top_topic = str(neg_topics.value_counts().index[0])

        rows.append(
            {
                "date": d_val,
                "date_display": d_val.strftime("%d/%m/%Y") if hasattr(d_val, "strftime") else str(d_val),
                "total": total,
                "neg_count": neg_cnt,
                "neu_count": neu_cnt,
                "pos_count": pos_cnt,
                "neg_pct": neg_pct,
                "level": lvl,
                "status_vn": LEVEL_BADGES_VN.get(lvl, "✅ Ổn định"),
                "top_topic": top_topic,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows).sort_values("date", ascending=False).reset_index(drop=True)


def extract_priority_negative_records(
    df: pd.DataFrame,
    limit: int = 50,
) -> pd.DataFrame:
    """
    Trích xuất danh sách các bài đăng/bình luận Tiêu cực cần ưu tiên xử lý trước,
    sắp xếp theo mức độ đồng tình (`likes`), độ tin cậy dự đoán (`confidence`) và độ mới (`local_dt`).
    """
    work_df = _ensure_local_datetime(_ensure_label_column(df))
    if work_df.empty:
        return work_df

    neg_df = work_df[work_df["label"] == "Tiêu cực"].copy()
    if neg_df.empty:
        return neg_df

    likes = (
        pd.to_numeric(neg_df["likes"], errors="coerce").fillna(0)
        if "likes" in neg_df.columns
        else pd.Series(0, index=neg_df.index)
    )
    conf = (
        pd.to_numeric(neg_df["confidence"], errors="coerce").fillna(0.0)
        if "confidence" in neg_df.columns
        else pd.Series(0.0, index=neg_df.index)
    )

    # Điểm ưu tiên: kết hợp độ tin cậy (0..100) + trọng số tương tác đồng tình (mỗi like cộng thêm điểm, có trần)
    neg_df["priority_score"] = (conf * 100.0 + likes.clip(upper=30) * 2.5).round(1)

    sort_cols = ["priority_score"]
    ascending = [False]
    if "local_dt" in neg_df.columns and neg_df["local_dt"].notna().any():
        sort_cols.append("local_dt")
        ascending.append(False)

    neg_df = neg_df.sort_values(by=sort_cols, ascending=ascending)
    return neg_df.head(limit).reset_index(drop=True)


def record_alert_log(
    summary: AlertSummary,
    log_path: Path = ALERT_LOG_PATH,
) -> Path:
    """Ghi nhận cảnh báo đã kích hoạt vào tệp CSV lịch sử để phục vụ kiểm tra & báo cáo."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    topics_str = "; ".join(
        f"{t} ({c} - {r:.1f}%)" for t, c, r in summary.top_negative_topics
    )

    new_entry = pd.DataFrame(
        [
            {
                "timestamp": now_str,
                "scope": summary.scope_name,
                "level": summary.level,
                "level_vn": summary.level_label_vn,
                "total_count": summary.total_count,
                "neg_count": summary.neg_count,
                "neg_pct": summary.neg_pct,
                "top_topics": topics_str,
                "title": summary.title,
            }
        ]
    )

    if log_path.exists():
        existing = pd.read_csv(log_path, encoding="utf-8-sig")
        combined = pd.concat([new_entry, existing], ignore_index=True).head(500)
    else:
        combined = new_entry

    combined.to_csv(log_path, index=False, encoding="utf-8-sig")
    return log_path


def send_webhook_alert(
    summary: AlertSummary,
    webhook_url: Optional[str] = None,
    timeout: int = 10,
) -> bool:
    """
    Gửi thông báo cảnh báo tự động qua HTTP Webhook (tương thích Discord, Slack, Google Chat, Teams)
    nếu cấu hình `ALERT_WEBHOOK_URL` trong biến môi trường hoặc truyền trực tiếp.
    """
    if not summary.is_triggered:
        return False

    target_url = (webhook_url if webhook_url is not None else os.getenv("ALERT_WEBHOOK_URL", "")).strip()
    if not target_url or not target_url.startswith(("http://", "https://")):
        return False

    icon = "🚨" if summary.level == "critical" else "⚠️"
    topics_line = (
        ", ".join(f"{t} ({c} bài - {r:.1f}%)" for t, c, r in summary.top_negative_topics)
        if summary.top_negative_topics
        else "Chưa xác định"
    )
    action_line = summary.recommended_actions[0] if summary.recommended_actions else DEFAULT_RECOMMENDATION

    text_body = (
        f"{icon} **[CMC Sentiment Alert - {summary.level_label_vn.upper()}]**\n"
        f"- Phạm vi: {summary.scope_name}\n"
        f"- Tỷ lệ tiêu cực: **{summary.neg_pct:.1f}%** ({summary.neg_count}/{summary.total_count} thảo luận)\n"
        f"- Chủ đề nổi cộm: {topics_line}\n"
        f"- Khuyến nghị: {action_line}"
    )

    payload = json.dumps({"content": text_body, "text": text_body}).encode("utf-8")
    req = urllib.request.Request(
        target_url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False
