"""
Giao diện Web Dashboard phân tích quan điểm sinh viên Trường Đại học CMC.
Chạy ứng dụng:
    python -m streamlit run app.py
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from crawler.daily_pipeline import run_daily_update
from model.alerting import (
    ALERT_LOG_PATH,
    AlertSummary,
    AlertThresholds,
    detect_time_spikes,
    detect_topic_hotspots,
    evaluate_recent_window_alert,
    evaluate_sentiment_alert,
    extract_priority_negative_records,
    get_topic_recommendation,
    record_alert_log,
)
from model.sentiment import DEFAULT_MODEL_DIR, PhoBERTSentimentAnalyzer
from scripts.label_dataset import classify_topic

BASE_DIR = Path(__file__).resolve().parent
LABELED_DATA_PATH = BASE_DIR / "data" / "processed" / "cmc_dataset_labeled.csv"
CSS_PATH = BASE_DIR / "assets" / "style.css"
THREE_HERO_PATH = BASE_DIR / "assets" / "three_hero.html"

VN_TZ = timezone(timedelta(hours=7))

COLOR_MAP = {
    "Tích cực": "#10B981",     # Xanh ngọc
    "Bình thường": "#0EA5E9",  # Xanh da trời
    "Tiêu cực": "#EF4444",     # Đỏ cảnh báo
}

ALERT_LEVEL_COLORS = {
    "🚨 Khẩn cấp": "#DC2626",
    "⚠️ Cảnh báo": "#F59E0B",
    "🔍 Mẫu nhỏ": "#64748B",
    "✅ Ổn định": "#10B981",
}

SENTIMENT_META = {
    "Tích cực": {
        "emoji": "😊",
        "desc": "Không khí thảo luận tích cực, hào hứng và nhiều phản hồi ủng hộ.",
    },
    "Bình thường": {
        "emoji": "😐",
        "desc": "Thảo luận chủ yếu mang tính hỏi đáp, tìm kiếm và chia sẻ thông tin trung lập.",
    },
    "Tiêu cực": {
        "emoji": "😟",
        "desc": "Xuất hiện nhiều ý kiến phàn nàn, băn khoăn hoặc bức xúc cần lưu ý.",
    },
}

st.set_page_config(
    page_title="CMC Student Sentiment",
    page_icon="🎓",
    layout="wide",
)


def inject_theme_and_header(enable_3d_banner: bool = True) -> None:
    """Nạp giao diện CSS và Banner đầu trang."""
    if CSS_PATH.exists():
        css_content = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)

    if enable_3d_banner and THREE_HERO_PATH.exists():
        st.iframe(
            THREE_HERO_PATH,
            height=158,
            alt="Banner 3D Phân tích Quan điểm Sinh viên Đại học CMC",
        )
    else:
        st.markdown("### 🎓 Phân tích Quan điểm Sinh viên Đại học CMC")
        st.caption("Theo dõi xu hướng thảo luận tích cực, bình thường và tiêu cực từ cộng đồng sinh viên.")


@st.cache_resource(show_spinner="Đang khởi tạo mô hình phân tích cảm xúc PhoBERT...")
def load_phobert_analyzer(_version: str = "v2.1_profanity") -> PhoBERTSentimentAnalyzer:
    """Nạp mô hình PhoBERT một lần duy nhất vào bộ nhớ cache."""
    return PhoBERTSentimentAnalyzer(
        model_name_or_path=DEFAULT_MODEL_DIR,
        use_pretrained_backbone=True,
    )


@st.cache_data(show_spinner="Đang tải dữ liệu thảo luận sinh viên...")
def load_labeled_dataset(csv_path: Path) -> pd.DataFrame:
    """Đọc dữ liệu đã gán nhãn và chuẩn hóa cột thời gian theo giờ Việt Nam (UTC+7)."""
    if not csv_path.exists():
        return pd.DataFrame(
            columns=[
                "id", "type", "time", "topic", "content",
                "cleaned_content", "likes", "label", "sentiment", "confidence",
            ]
        )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "label" not in df.columns and "sentiment" in df.columns:
        df["label"] = df["sentiment"]
    elif "sentiment" not in df.columns and "label" in df.columns:
        df["sentiment"] = df["label"]

    if "likes" in df.columns:
        df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)

    if "time" in df.columns:
        parsed_dt = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df["local_dt"] = parsed_dt.dt.tz_convert(VN_TZ)
        df["local_date"] = df["local_dt"].dt.date
        df["time_display"] = df["local_dt"].dt.strftime("%d/%m/%Y %H:%M").fillna("")
    else:
        df["local_dt"] = pd.NaT
        df["local_date"] = pd.NaT
        df["time_display"] = ""

    return df


def render_sentiment_alert_banner(
    summary: AlertSummary,
    show_actions: bool = True,
    show_when_normal: bool = False,
) -> None:
    """Hiển thị băng rôn cảnh báo khi tỷ lệ thảo luận tiêu cực vượt ngưỡng cho phép."""
    if summary.total_count == 0:
        return

    body_lines = [summary.message]
    if show_actions and summary.is_triggered and summary.recommended_actions:
        rec_items = "\n".join(f"- {act}" for act in summary.recommended_actions[:2])
        body_lines.append(f"**Khuyến nghị xử lý:**\n{rec_items}")

    body_md = "\n\n".join(body_lines)

    if summary.level == "critical":
        st.error(body_md, title=summary.title, icon="🚨")
    elif summary.level == "warning":
        st.warning(body_md, title=summary.title, icon="⚠️")
    elif summary.level == "low_sample":
        st.info(body_md, title=summary.title, icon="🔍")
    elif show_when_normal:
        st.success(body_md, title=summary.title, icon="✅")


def render_verdict_card(
    title: str,
    description: str,
    color: str,
    pos_pct: float,
    neu_pct: float,
    neg_pct: float,
) -> None:
    """Hiển thị thẻ kết luận quan điểm tổng hợp bằng thẻ ngữ nghĩa <article>."""
    st.markdown(
        f"""
        <article class="verdict-card" style="--verdict-color: {color};">
            <div>
                <header>
                    <h3>{title}</h3>
                </header>
                <p>{description}</p>
            </div>
            <div class="verdict-pills">
                <span class="verdict-pill">🟢 Tích cực: {pos_pct:.1f}%</span>
                <span class="verdict-pill">🔵 Bình thường: {neu_pct:.1f}%</span>
                <span class="verdict-pill">🔴 Tiêu cực: {neg_pct:.1f}%</span>
            </div>
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(df_subset: pd.DataFrame) -> None:
    """Hiển thị 4 thẻ KPI cân đối: Tổng thảo luận, Tích cực, Bình thường, Tiêu cực."""
    total = len(df_subset)
    post_cnt = int((df_subset["type"] == "post").sum()) if "type" in df_subset.columns else 0
    cmt_cnt = int((df_subset["type"] == "comment").sum()) if "type" in df_subset.columns else 0
    pos_cnt = int((df_subset["label"] == "Tích cực").sum())
    neu_cnt = int((df_subset["label"] == "Bình thường").sum())
    neg_cnt = int((df_subset["label"] == "Tiêu cực").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("💬 Tổng thảo luận", f"{total:,}", f"{post_cnt:,} bài đăng · {cmt_cnt:,} bình luận")
    k2.metric("😊 Tích cực", f"{pos_cnt:,}", f"{(pos_cnt / total * 100) if total else 0:.1f}%")
    k3.metric("😐 Bình thường", f"{neu_cnt:,}", f"{(neu_cnt / total * 100) if total else 0:.1f}%")
    k4.metric(
        "😟 Tiêu cực",
        f"{neg_cnt:,}",
        f"{(neg_cnt / total * 100) if total else 0:.1f}%",
        delta_color="inverse",
    )


def render_charts_row(df_subset: pd.DataFrame, key_prefix: str) -> None:
    """Hiển thị cặp biểu đồ Tỷ lệ cảm xúc và Phân bố theo chủ đề."""
    c1, c2 = st.columns([1, 1.45])

    with c1:
        st.markdown("##### 🥧 Tỷ lệ quan điểm")
        pie_df = (
            df_subset["label"]
            .value_counts()
            .reindex(["Tích cực", "Bình thường", "Tiêu cực"], fill_value=0)
            .reset_index()
        )
        pie_df.columns = ["label", "count"]
        pie_df = pie_df[pie_df["count"] > 0]
        fig_pie = px.pie(
            pie_df,
            names="label",
            values="count",
            color="label",
            color_discrete_map=COLOR_MAP,
            hole=0.48,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(t=15, b=15, l=10, r=10),
            showlegend=True,
            legend_title_text="",
        )
        st.plotly_chart(fig_pie, width="stretch", key=f"{key_prefix}_pie")

    with c2:
        st.markdown("##### 📊 Phân bố theo chủ đề thảo luận")
        topic_df = (
            df_subset.groupby(["topic", "label"])
            .size()
            .reset_index(name="count")
        )
        fig_bar = px.bar(
            topic_df,
            x="topic",
            y="count",
            color="label",
            barmode="group",
            color_discrete_map=COLOR_MAP,
            category_orders={"label": ["Tích cực", "Bình thường", "Tiêu cực"]},
            labels={"topic": "Chủ đề", "count": "Số lượng", "label": "Quan điểm"},
            text_auto=True,
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(t=15, b=15, l=10, r=10),
            legend_title_text="",
        )
        st.plotly_chart(fig_bar, width="stretch", key=f"{key_prefix}_bar")


def render_trend_chart(df_subset: pd.DataFrame) -> None:
    """Hiển thị biểu đồ xu hướng quan điểm sinh viên theo thời gian (Tuần / Ngày)."""
    if "local_dt" not in df_subset.columns or df_subset["local_dt"].dropna().empty:
        return

    t_col1, t_col2 = st.columns([2.5, 1])
    with t_col1:
        st.markdown("##### 📈 Xu hướng quan điểm theo thời gian")
    with t_col2:
        granularity = st.radio(
            "Chu kỳ thời gian",
            ["Theo tuần", "Theo ngày (30 ngày gần nhất)"],
            horizontal=True,
            label_visibility="collapsed",
        )

    valid_t = df_subset.dropna(subset=["local_dt"]).copy()
    if granularity == "Theo ngày (30 ngày gần nhất)":
        max_dt = valid_t["local_dt"].max()
        valid_t = valid_t[valid_t["local_dt"] >= (max_dt - pd.Timedelta(days=30))]
        valid_t["period"] = valid_t["local_dt"].dt.strftime("%Y-%m-%d")
    else:
        valid_t["period"] = valid_t["local_dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))

    if valid_t.empty:
        return

    trend_df = (
        valid_t.groupby(["period", "label"])
        .size()
        .reset_index(name="count")
        .sort_values("period")
    )
    fig_trend = px.line(
        trend_df,
        x="period",
        y="count",
        color="label",
        markers=True,
        color_discrete_map=COLOR_MAP,
        category_orders={"label": ["Tích cực", "Bình thường", "Tiêu cực"]},
        labels={"period": "Mốc thời gian", "count": "Số lượng thảo luận", "label": "Quan điểm"},
    )
    fig_trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=290,
        margin=dict(t=10, b=15, l=10, r=10),
        legend_title_text="",
    )
    st.plotly_chart(fig_trend, width="stretch", key="dashboard_trend")


def render_clean_table(df_subset: pd.DataFrame, key: Optional[str] = None) -> None:
    """Hiển thị bảng danh sách thảo luận gọn gàng, lược bỏ cột ID kỹ thuật."""
    display_df = df_subset.copy()
    if "local_dt" in display_df.columns and display_df["local_dt"].notna().any() and "priority_score" not in display_df.columns:
        display_df = display_df.sort_values("local_dt", ascending=False)

    type_map = {"post": "Bài đăng", "comment": "Bình luận"}
    if "type" in display_df.columns:
        display_df["type_vn"] = display_df["type"].map(type_map).fillna(display_df["type"])
    if "confidence" in display_df.columns:
        display_df["conf_pct"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"

    candidate_cols = [
        "time_display",
        "type_vn",
        "topic",
        "content",
        "label",
        "conf_pct",
        "likes",
        "priority_score",
    ]
    cols = [c for c in candidate_cols if c in display_df.columns]
    st.dataframe(
        display_df[cols],
        width="stretch",
        hide_index=True,
        height=390,
        key=key,
        column_config={
            "time_display": st.column_config.TextColumn("Thời gian"),
            "type_vn": st.column_config.TextColumn("Loại"),
            "topic": st.column_config.TextColumn("Chủ đề"),
            "content": st.column_config.TextColumn("Nội dung thảo luận", width="large"),
            "label": st.column_config.TextColumn("Quan điểm"),
            "conf_pct": st.column_config.TextColumn("Độ tin cậy"),
            "likes": st.column_config.NumberColumn("Lượt thích"),
            "priority_score": st.column_config.NumberColumn("Điểm ưu tiên", format="%.1f"),
        },
    )


def render_tab_dashboard(
    df: pd.DataFrame,
    thresholds: AlertThresholds,
    enable_alerts: bool = True,
) -> None:
    """Tab 1: Tổng quan toàn bộ dữ liệu thảo luận kèm phát hiện cảnh báo tự động."""
    if df.empty:
        st.error("Không tìm thấy dữ liệu thảo luận.")
        return

    f1, f2, f3, f4 = st.columns([1.1, 1.25, 1.1, 1.55])
    with f1:
        type_options = {
            "Tất cả nội dung": "all",
            "Chỉ Bài đăng": "post",
            "Chỉ Bình luận": "comment",
        }
        selected_type = type_options[st.selectbox("Loại nội dung", list(type_options.keys()))]
    with f2:
        all_topics = ["Tất cả chủ đề"] + sorted(df["topic"].dropna().unique().tolist())
        selected_topic = st.selectbox("Chủ đề", all_topics)
    with f3:
        selected_label = st.selectbox("Quan điểm", ["Tất cả", "Tích cực", "Bình thường", "Tiêu cực"])
    with f4:
        keyword = st.text_input("Tìm từ khóa", placeholder="Nhập từ khóa (vd: học phí, clb, tín chỉ...)")

    # Tập ngữ cảnh đánh giá tỷ lệ cảm xúc công bằng trước khi lọc riêng 1 nhãn cảm xúc
    context_df = df.copy()
    if selected_type != "all":
        context_df = context_df[context_df["type"] == selected_type]
    if selected_topic != "Tất cả chủ đề":
        context_df = context_df[context_df["topic"] == selected_topic]
    if keyword.strip():
        kw = keyword.strip().lower()
        context_df = context_df[context_df["content"].fillna("").str.lower().str.contains(kw, na=False)]

    filtered_df = (
        context_df[context_df["label"] == selected_label].copy()
        if selected_label != "Tất cả"
        else context_df
    )

    if enable_alerts and not context_df.empty:
        scope_parts = []
        if selected_topic != "Tất cả chủ đề":
            scope_parts.append(f"Chủ đề: {selected_topic}")
        if keyword.strip():
            scope_parts.append(f"Từ khóa: '{keyword.strip()}'")
        if selected_type != "all":
            scope_parts.append("Bài đăng" if selected_type == "post" else "Bình luận")
        scope_label = " · ".join(scope_parts) if scope_parts else "Toàn bộ dữ liệu"

        alert_summary = evaluate_sentiment_alert(
            context_df,
            scope_name=scope_label,
            thresholds=thresholds,
        )
        if alert_summary.is_triggered or alert_summary.level == "low_sample":
            render_sentiment_alert_banner(alert_summary, show_actions=True)
        elif selected_topic == "Tất cả chủ đề":
            # Khi tổng thể toàn trường ổn định nhưng có chủ đề con vượt ngưỡng -> Nhắc điểm nóng cục bộ
            hotspots = detect_topic_hotspots(context_df, thresholds=thresholds)
            triggered_hotspots = hotspots[hotspots["level"].isin(["critical", "warning"])]
            if not triggered_hotspots.empty:
                top_row = triggered_hotspots.iloc[0]
                crit_n = int((triggered_hotspots["level"] == "critical").sum())
                warn_n = int((triggered_hotspots["level"] == "warning").sum())
                hotspot_list = ", ".join(
                    f"**{r['topic']}** ({r['neg_pct']:.1f}%)"
                    for _, r in triggered_hotspots.head(3).iterrows()
                )
                alert_fn = st.error if crit_n > 0 else st.warning
                alert_icon = "🚨" if crit_n > 0 else "⚠️"
                alert_fn(
                    f"Tỷ lệ tiêu cực trung bình toàn trường đang ở mức **{alert_summary.neg_pct:.1f}%** (ổn định), "
                    f"nhưng phát hiện **{len(triggered_hotspots)} chủ đề vượt ngưỡng cảnh báo** "
                    f"({crit_n} khẩn cấp · {warn_n} cảnh báo): {hotspot_list}.\n\n"
                    f"👉 **Ưu tiên kiểm tra:** {top_row['recommendation']} "
                    f"*(Xem chi tiết tại tab **🚨 Cảnh báo Tiêu cực**)*.",
                    title=f"Phát hiện điểm nóng tiêu cực cục bộ — Cao nhất: {top_row['topic']} ({top_row['neg_pct']:.1f}%)",
                    icon=alert_icon,
                )

    render_kpi_row(filtered_df)

    if filtered_df.empty:
        st.warning("Không có thảo luận nào khớp với bộ lọc hiện tại.")
        return

    render_charts_row(filtered_df, key_prefix="all")
    render_trend_chart(filtered_df)
    st.markdown(f"##### 📋 Danh sách thảo luận ({len(filtered_df):,} bản ghi)")
    render_clean_table(filtered_df, key="table_all")


def render_tab_today_sentiment(
    df: pd.DataFrame,
    thresholds: AlertThresholds,
    enable_alerts: bool = True,
) -> None:
    """Tab 2: Phân tích quan điểm sinh viên trong ngày hôm nay kèm cảnh báo bùng phát."""
    today_vn = datetime.now(VN_TZ).date()
    time_df = df.dropna(subset=["local_date"]).copy() if "local_date" in df.columns else pd.DataFrame()

    if time_df.empty:
        st.warning("Chưa có dữ liệu thời gian hợp lệ để phân tích theo ngày.")
        return

    c_date, c_type = st.columns([1.1, 2.9])
    with c_date:
        selected_date = st.date_input("Chọn ngày xem", value=today_vn)
    with c_type:
        type_choice = st.radio(
            "Loại thảo luận",
            ["Tất cả", "Chỉ Bài đăng", "Chỉ Bình luận"],
            horizontal=True,
        )

    day_df = time_df[time_df["local_date"] == selected_date].copy()
    if type_choice == "Chỉ Bài đăng":
        day_df = day_df[day_df["type"] == "post"]
    elif type_choice == "Chỉ Bình luận":
        day_df = day_df[day_df["type"] == "comment"]

    date_label = "hôm nay" if selected_date == today_vn else f"ngày {selected_date.strftime('%d/%m/%Y')}"

    if day_df.empty:
        latest_date = time_df["local_date"].max()
        st.info(
            f"Chưa có bài viết hoặc bình luận nào được ghi nhận trong **{date_label}** "
            f"({selected_date.strftime('%d/%m/%Y')}).\n\n"
            f"💡 Bạn có thể bấm **🔄 Cập nhật dữ liệu mới** ở thanh bên trái để lấy bài mới nhất, "
            f"hoặc chọn ngày gần nhất có dữ liệu là **{latest_date.strftime('%d/%m/%Y')}**."
        )
        return

    if enable_alerts:
        day_alert = evaluate_sentiment_alert(
            day_df,
            scope_name=f"Thảo luận {date_label}",
            thresholds=thresholds,
        )
        render_sentiment_alert_banner(day_alert, show_actions=True)

    total_day = len(day_df)
    pos_cnt = int((day_df["label"] == "Tích cực").sum())
    neu_cnt = int((day_df["label"] == "Bình thường").sum())
    neg_cnt = int((day_df["label"] == "Tiêu cực").sum())

    pos_pct = pos_cnt / total_day * 100
    neu_pct = neu_cnt / total_day * 100
    neg_pct = neg_cnt / total_day * 100

    counts = {"Tích cực": pos_cnt, "Bình thường": neu_cnt, "Tiêu cực": neg_cnt}
    max_cnt = max(counts.values())
    top_labels = [lbl for lbl, cnt in counts.items() if cnt == max_cnt]

    if len(top_labels) == 1:
        dom = top_labels[0]
        v_color = COLOR_MAP[dom]
        v_title = f"{SENTIMENT_META[dom]['emoji']} Quan điểm chủ đạo {date_label}: {dom}"
        v_desc = SENTIMENT_META[dom]["desc"]
    else:
        v_color = "#0EA5E9"
        v_title = f"⚖️ Quan điểm {date_label}: Cân bằng ({' & '.join(top_labels)})"
        v_desc = "Tỷ lệ các nhóm cảm xúc đang ngang nhau, chưa có xu hướng áp đảo."

    render_verdict_card(v_title, v_desc, v_color, pos_pct, neu_pct, neg_pct)
    render_kpi_row(day_df)
    render_charts_row(day_df, key_prefix="today")
    st.markdown(f"##### 📋 Chi tiết thảo luận {date_label} ({total_day:,} bản ghi)")
    render_clean_table(day_df, key="table_today")


def render_tab_alerts(df: pd.DataFrame, thresholds: AlertThresholds) -> None:
    """Tab 3: Trung tâm Cảnh báo Sớm & Giám sát Điểm nóng Tiêu cực."""
    if df.empty:
        st.error("Chưa có dữ liệu thảo luận để phân tích cảnh báo.")
        return

    overall_alert = evaluate_sentiment_alert(df, scope_name="Toàn bộ dữ liệu", thresholds=thresholds)
    recent_alert = evaluate_recent_window_alert(df, thresholds=thresholds)
    hotspots_df = detect_topic_hotspots(df, thresholds=thresholds)
    spikes_df = detect_time_spikes(df, thresholds=thresholds, only_triggered=True)

    triggered_topics = hotspots_df[hotspots_df["level"].isin(["critical", "warning"])]
    crit_topic_cnt = int((hotspots_df["level"] == "critical").sum())
    warn_topic_cnt = int((hotspots_df["level"] == "warning").sum())

    conf_series = (
        pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
        if "confidence" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    likes_series = (
        pd.to_numeric(df["likes"], errors="coerce").fillna(0)
        if "likes" in df.columns
        else pd.Series(0, index=df.index)
    )
    urgent_neg_cnt = int(
        ((df["label"] == "Tiêu cực") & ((conf_series >= 0.80) | (likes_series >= 2))).sum()
    )

    # Băng rôn trạng thái cửa sổ gần nhất hoặc toàn cục
    primary_summary = recent_alert if recent_alert.is_triggered else overall_alert
    render_sentiment_alert_banner(primary_summary, show_actions=True, show_when_normal=True)

    # Hàng KPI giám sát rủi ro
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"🕒 Tiêu cực ({thresholds.recent_window_days} ngày gần nhất)",
        f"{recent_alert.neg_pct:.1f}%",
        f"{recent_alert.neg_count:,}/{recent_alert.total_count:,} thảo luận",
        delta_color="inverse",
    )
    m2.metric(
        "🔥 Chủ đề vượt ngưỡng",
        f"{len(triggered_topics)}/{len(hotspots_df)}",
        f"{crit_topic_cnt} khẩn cấp · {warn_topic_cnt} cảnh báo",
        delta_color="inverse" if len(triggered_topics) > 0 else "off",
    )
    m3.metric(
        "📅 Ngày bùng phát tiêu cực",
        f"{len(spikes_df)}",
        f"Ngưỡng >= {thresholds.warning_pct:.0f}% (n >= {thresholds.min_samples})",
        delta_color="inverse" if len(spikes_df) > 0 else "off",
    )
    m4.metric(
        "⚡ Phản ánh gay gắt / tương tác cao",
        f"{urgent_neg_cnt:,}",
        "Tin cậy >= 80% hoặc >= 2 lượt thích",
        delta_color="inverse" if urgent_neg_cnt > 0 else "off",
    )

    # Biểu đồ Điểm nóng Chủ đề + Bảng Khuyến nghị Hành động
    col_chart, col_rec = st.columns([1.15, 1.25])

    with col_chart:
        st.markdown("##### 🎯 Tỷ lệ tiêu cực theo chủ đề & ngưỡng cảnh báo")
        if not hotspots_df.empty:
            chart_df = hotspots_df.sort_values("neg_pct", ascending=True)
            fig_hot = px.bar(
                chart_df,
                x="neg_pct",
                y="topic",
                orientation="h",
                color="status_vn",
                color_discrete_map=ALERT_LEVEL_COLORS,
                text="neg_pct",
                labels={
                    "neg_pct": "Tỷ lệ tiêu cực (%)",
                    "topic": "Chủ đề",
                    "status_vn": "Trạng thái",
                },
                hover_data={"neg_count": True, "total": True},
            )
            fig_hot.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_hot.add_vline(
                x=thresholds.warning_pct,
                line_dash="dash",
                line_color="#F59E0B",
                annotation_text=f"Cảnh báo ({thresholds.warning_pct:.0f}%)",
                annotation_position="top",
            )
            fig_hot.add_vline(
                x=thresholds.critical_pct,
                line_dash="dot",
                line_color="#DC2626",
                annotation_text=f"Khẩn cấp ({thresholds.critical_pct:.0f}%)",
                annotation_position="bottom right",
            )
            max_x = max(float(chart_df["neg_pct"].max()) + 12.0, thresholds.critical_pct + 12.0, 55.0)
            fig_hot.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                xaxis_range=[0, min(105.0, max_x)],
                margin=dict(t=25, b=15, l=10, r=20),
                legend_title_text="",
            )
            st.plotly_chart(fig_hot, width="stretch", key="alert_hotspot_bar")

    with col_rec:
        st.markdown("##### 🛠️ Khuyến nghị xử lý cho các đơn vị chức năng")
        st.dataframe(
            hotspots_df[["topic", "status_vn", "neg_pct", "neg_count", "total", "recommendation"]],
            width="stretch",
            hide_index=True,
            height=340,
            key="alert_hotspot_table",
            column_config={
                "topic": st.column_config.TextColumn("Chủ đề"),
                "status_vn": st.column_config.TextColumn("Mức cảnh báo"),
                "neg_pct": st.column_config.NumberColumn("Tiêu cực (%)", format="%.1f%%"),
                "neg_count": st.column_config.NumberColumn("Số tiêu cực"),
                "total": st.column_config.NumberColumn("Tổng bài"),
                "recommendation": st.column_config.TextColumn("Đề xuất hành động xử lý", width="large"),
            },
        )

    # Nhật ký các ngày bùng phát tiêu cực
    st.markdown("##### 📅 Các ngày bùng phát quan điểm tiêu cực vượt ngưỡng")
    if spikes_df.empty:
        st.success(
            f"Không có ngày nào vượt ngưỡng cảnh báo **{thresholds.warning_pct:.0f}%** "
            f"(với tối thiểu **{thresholds.min_samples}** thảo luận/ngày)."
        )
    else:
        st.dataframe(
            spikes_df[["date_display", "status_vn", "neg_pct", "neg_count", "pos_count", "total", "top_topic"]],
            width="stretch",
            hide_index=True,
            height=220,
            key="alert_spikes_table",
            column_config={
                "date_display": st.column_config.TextColumn("Ngày (UTC+7)"),
                "status_vn": st.column_config.TextColumn("Mức độ"),
                "neg_pct": st.column_config.NumberColumn("Tỷ lệ tiêu cực", format="%.1f%%"),
                "neg_count": st.column_config.NumberColumn("Tiêu cực"),
                "pos_count": st.column_config.NumberColumn("Tích cực"),
                "total": st.column_config.NumberColumn("Tổng thảo luận"),
                "top_topic": st.column_config.TextColumn("Chủ đề tiêu cực chính"),
            },
        )

    # Danh sách phản ánh tiêu cực cần ưu tiên xử lý + Xuất báo cáo
    st.markdown("##### 🚨 Danh sách phản ánh tiêu cực cần ưu tiên rà soát")
    act_col1, act_col2, act_col3 = st.columns([1.5, 1, 1], vertical_alignment="bottom")

    hotspot_topic_names = triggered_topics["topic"].tolist()
    filter_choices = ["Tất cả phản ánh tiêu cực"]
    if hotspot_topic_names:
        filter_choices.append("Chỉ các chủ đề đang vượt ngưỡng")
    filter_choices.extend(hotspots_df["topic"].tolist())

    with act_col1:
        chosen_neg_scope = st.selectbox(
            "Lọc theo phạm vi điểm nóng",
            filter_choices,
            key="alert_priority_scope",
        )

    target_neg_source = df
    if chosen_neg_scope == "Chỉ các chủ đề đang vượt ngưỡng" and hotspot_topic_names:
        target_neg_source = df[df["topic"].isin(hotspot_topic_names)]
    elif chosen_neg_scope not in {"Tất cả phản ánh tiêu cực", "Chỉ các chủ đề đang vượt ngưỡng"}:
        target_neg_source = df[df["topic"] == chosen_neg_scope]

    priority_neg_df = extract_priority_negative_records(target_neg_source, limit=100)

    with act_col2:
        export_cols = [
            c for c in ["time_display", "type", "topic", "content", "confidence", "likes", "priority_score"]
            if c in priority_neg_df.columns
        ]
        csv_bytes = priority_neg_df[export_cols].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "📥 Xuất DS phản ánh tiêu cực (CSV)",
            data=csv_bytes,
            file_name=f"cmc_canh_bao_tieu_cuc_{datetime.now(VN_TZ).strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            width="stretch",
        )

    with act_col3:
        if st.button("📝 Lưu biên bản cảnh báo hiện tại", width="stretch"):
            log_target = primary_summary if primary_summary.is_triggered else evaluate_sentiment_alert(
                target_neg_source,
                scope_name=chosen_neg_scope,
                thresholds=thresholds,
            )
            saved_path = record_alert_log(log_target)
            st.toast(f"Đã ghi nhận vào {saved_path.name}", icon="✅")

    if priority_neg_df.empty:
        st.info("Không có phản ánh tiêu cực nào trong phạm vi lọc hiện tại.")
    else:
        render_clean_table(priority_neg_df, key="table_priority_neg")

    if ALERT_LOG_PATH.exists():
        with st.expander("📜 Xem lịch sử nhật ký cảnh báo đã ghi nhận"):
            log_df = pd.read_csv(ALERT_LOG_PATH, encoding="utf-8-sig")
            st.dataframe(log_df, width="stretch", hide_index=True, key="table_alert_history")


def render_tab_live_ai(
    analyzer: PhoBERTSentimentAnalyzer,
    enable_alerts: bool = True,
) -> None:
    """Tab 4: Phân tích trực tiếp câu bình luận/bài viết bất kỳ của sinh viên."""
    sample_options = [
        "Tự nhập nội dung...",
        "CSVC trường mik xịn sò thực sự, phòng lab máy cấu hình cao học AI mượt lun!",
        "Cho mình hỏi lịch thi cuối kỳ học phần Toán rời rạc xem ở đâu vậy mọi người?",
        "Trường tự xếp lịch học kiểu gì mà trùng ca tùm lum, nhắn phòng đào tạo mãi chưa thấy phản hồi.",
        "Câu lạc bộ tổ chức sự kiện chu đáo nhiệt tình, nhưng âm thanh hội trường hôm nay hơi rè.",
        "Thầy giảng bài dễ hiểu cực kỳ, tài liệu ôn tập cũng rõ ràng nữa.",
    ]
    chosen_sample = st.selectbox("💡 Chọn nhanh câu mẫu của sinh viên hoặc tự nhập bên dưới:", sample_options)

    default_text = (
        "CSVC trường mik xịn sò thực sự, phòng lab máy cấu hình cao học AI mượt lun!"
        if chosen_sample == sample_options[0]
        else chosen_sample
    )

    user_text = st.text_area(
        "✍️ Nội dung bài viết / bình luận cần phân tích:",
        value=default_text,
        height=105,
        placeholder="Nhập bình luận của sinh viên (hỗ trợ cả từ viết tắt như mik, ko, đk, csvc, clb, gv)...",
    )

    if st.button("✨ Phân tích quan điểm", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung trước khi phân tích.")
            return

        with st.spinner("Đang phân tích quan điểm..."):
            result = analyzer.predict(user_text)
            detected_topic = classify_topic(user_text)

        badge_color = COLOR_MAP.get(result.label, "#0EA5E9")
        emoji = SENTIMENT_META.get(result.label, {}).get("emoji", "🎯")

        if enable_alerts and result.label == "Tiêu cực":
            cleaned_plain = analyzer.preprocessor.clean_text(user_text)
            is_hard_neg, severity, _ = analyzer._detect_hard_negative_signals(
                cleaned_plain, result.preprocessed_text
            )
            rec_action = get_topic_recommendation(detected_topic)
            if is_hard_neg or result.confidence >= 0.80:
                st.error(
                    f"Phát hiện phản ánh **Tiêu cực mức độ cao** thuộc chủ đề **{detected_topic}** "
                    f"(độ tin cậy **{result.confidence_percent:.1f}%**).\n\n"
                    f"**Hướng xử lý đề xuất:** {rec_action}",
                    title="Cảnh báo phản ánh bức xúc cần ưu tiên tiếp nhận",
                    icon="🚨",
                )
            else:
                st.warning(
                    f"Nội dung mang sắc thái **Tiêu cực** thuộc chủ đề **{detected_topic}** "
                    f"(độ tin cậy **{result.confidence_percent:.1f}%**).\n\n"
                    f"**Hướng xử lý đề xuất:** {rec_action}",
                    title="Lưu ý phản hồi ý kiến băn khoăn của sinh viên",
                    icon="⚠️",
                )

        res_col1, res_col2 = st.columns([1.15, 1])
        with res_col1:
            st.markdown(
                f"""
                <article class="verdict-card" style="--verdict-color: {badge_color};">
                    <div>
                        <header>
                            <h3>{emoji} Kết quả: {result.label}</h3>
                        </header>
                        <p>Chủ đề: <b>{detected_topic}</b> · Độ tin cậy: <b>{result.confidence_percent:.1f}%</b></p>
                    </div>
                </article>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("🔍 Xem văn bản sau khi chuẩn hóa từ viết tắt & tách từ"):
                st.code(result.preprocessed_text, language="text")

        with res_col2:
            prob_df = pd.DataFrame(
                {
                    "Quan điểm": list(result.probabilities.keys()),
                    "Xác suất (%)": [round(v * 100, 1) for v in result.probabilities.values()],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Xác suất (%)",
                y="Quan điểm",
                orientation="h",
                color="Quan điểm",
                color_discrete_map=COLOR_MAP,
                range_x=[0, 100],
                text_auto=".1f",
            )
            fig_prob.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                height=210,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_prob, width="stretch")


def main() -> None:
    analyzer = load_phobert_analyzer()
    df = load_labeled_dataset(LABELED_DATA_PATH)

    with st.sidebar:
        st.markdown("### 🎓 CMC Sentiment")
        latest_str = (
            df["local_date"].dropna().max().strftime("%d/%m/%Y")
            if "local_date" in df.columns and df["local_date"].notna().any()
            else "Chưa rõ"
        )
        if analyzer.model is not None:
            st.caption(f"🟢 Engine: **PhoBERT Fine-tuned** · Lưu trữ **{len(df):,}** thảo luận · Mới nhất: **{latest_str}**")
        else:
            st.warning(
                "Chưa tìm thấy trọng số `model/cmc_phobert_sentiment` (>500MB, không lưu trực tiếp trên Git). "
                "Hệ thống đang chạy chế độ dự phòng từ vựng (Fallback Mode). Xem `README.md` để đặt thư mục model."
            )
            st.caption(f"Lưu trữ **{len(df):,}** thảo luận · Mới nhất: **{latest_str}**")

        update_clicked = st.button("🔄 Cập nhật dữ liệu mới", type="primary", width="stretch")

        st.divider()
        st.markdown("#### 🚨 Cấu hình cảnh báo")
        enable_alerts = st.toggle("Bật cảnh báo tiêu cực", value=True, key="cfg_enable_alerts")
        warning_pct = st.slider(
            "Ngưỡng cảnh báo chú ý (%)",
            min_value=10,
            max_value=60,
            value=25,
            step=5,
            disabled=not enable_alerts,
            help="Phát cảnh báo vàng khi tỷ lệ thảo luận Tiêu cực chạm hoặc vượt mức này.",
        )
        min_crit_val = min(warning_pct + 5, 85)
        default_crit_val = max(40, min_crit_val)
        critical_pct = st.slider(
            "Ngưỡng khẩn cấp (%)",
            min_value=min_crit_val,
            max_value=90,
            value=default_crit_val,
            step=5,
            disabled=not enable_alerts,
            help="Phát cảnh báo đỏ khẩn cấp khi tỷ lệ thảo luận Tiêu cực chạm hoặc vượt mức này.",
        )
        min_samples = int(
            st.number_input(
                "Số thảo luận tối thiểu",
                min_value=1,
                max_value=50,
                value=5,
                step=1,
                disabled=not enable_alerts,
                help="Cần ít nhất bấy nhiêu bài/bình luận để kích hoạt cảnh báo thống kê, tránh nhiễu khi mẫu quá ít.",
            )
        )

        thresholds = AlertThresholds(
            warning_pct=float(warning_pct),
            critical_pct=float(critical_pct),
            min_samples=min_samples,
        )

        if update_clicked:
            with st.spinner("Đang thu thập và phân tích bài viết mới..."):
                try:
                    new_count = run_daily_update(analyzer=analyzer, thresholds=thresholds)
                    load_labeled_dataset.clear()
                    df = load_labeled_dataset(LABELED_DATA_PATH)
                    if new_count > 0:
                        st.success(f"Đã thêm {new_count} thảo luận mới!")
                        if enable_alerts:
                            latest_batch_alert = evaluate_sentiment_alert(
                                df.head(new_count),
                                scope_name=f"{new_count} thảo luận mới cập nhật",
                                thresholds=thresholds,
                            )
                            if latest_batch_alert.is_triggered:
                                st.toast(
                                    f"Cảnh báo: {latest_batch_alert.neg_pct:.1f}% bài mới mang sắc thái tiêu cực!",
                                    icon="🚨",
                                )
                    else:
                        st.info("Dữ liệu hiện tại đã là mới nhất.")
                except Exception as exc:
                    st.error(f"Không thể cập nhật: {exc}")

        if enable_alerts and not df.empty:
            sidebar_hotspots = detect_topic_hotspots(df, thresholds=thresholds)
            crit_cnt = int((sidebar_hotspots["level"] == "critical").sum())
            warn_cnt = int((sidebar_hotspots["level"] == "warning").sum())
            if crit_cnt > 0:
                st.error(
                    f"Phát hiện **{crit_cnt}** chủ đề khẩn cấp & **{warn_cnt}** chủ đề cảnh báo.",
                    title="Trạng thái: Cần chú ý",
                    icon="🚨",
                )
            elif warn_cnt > 0:
                st.warning(
                    f"Có **{warn_cnt}** chủ đề vượt ngưỡng {warning_pct}%.",
                    title="Trạng thái: Theo dõi",
                    icon="⚠️",
                )
            else:
                st.success(
                    "Mọi chủ đề đều dưới ngưỡng cảnh báo.",
                    title="Trạng thái: Ổn định",
                    icon="✅",
                )

        st.divider()
        enable_3d = st.toggle("✨ Banner 3D chuyển động", value=True)

    inject_theme_and_header(enable_3d_banner=enable_3d)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Tổng quan",
            "📅 Quan điểm Hôm nay",
            "🚨 Cảnh báo Tiêu cực",
            "✨ Phân tích Trực tiếp",
        ]
    )

    with tab1:
        render_tab_dashboard(df, thresholds=thresholds, enable_alerts=enable_alerts)

    with tab2:
        render_tab_today_sentiment(df, thresholds=thresholds, enable_alerts=enable_alerts)

    with tab3:
        render_tab_alerts(df, thresholds=thresholds)

    with tab4:
        render_tab_live_ai(analyzer, enable_alerts=enable_alerts)


if __name__ == "__main__":
    main()
