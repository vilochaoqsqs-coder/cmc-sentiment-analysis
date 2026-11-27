"""
Giao diện Web Dashboard phân tích quan điểm sinh viên Trường Đại học CMC.
Chạy ứng dụng:
    python -m streamlit run app.py
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from crawler.daily_pipeline import run_daily_update
from model.sentiment import DEFAULT_MODEL_DIR, PhoBERTSentimentAnalyzer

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
        three_html = THREE_HERO_PATH.read_text(encoding="utf-8")
        components.html(three_html, height=158, scrolling=False)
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
    k4.metric("😟 Tiêu cực", f"{neg_cnt:,}", f"{(neg_cnt / total * 100) if total else 0:.1f}%")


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
        st.plotly_chart(fig_pie, use_container_width=True, key=f"{key_prefix}_pie")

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
        st.plotly_chart(fig_bar, use_container_width=True, key=f"{key_prefix}_bar")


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
    st.plotly_chart(fig_trend, use_container_width=True, key="dashboard_trend")


def render_clean_table(df_subset: pd.DataFrame) -> None:
    """Hiển thị bảng danh sách thảo luận gọn gàng, lược bỏ cột ID kỹ thuật."""
    display_df = df_subset.copy()
    if "local_dt" in display_df.columns and display_df["local_dt"].notna().any():
        display_df = display_df.sort_values("local_dt", ascending=False)

    type_map = {"post": "Bài đăng", "comment": "Bình luận"}
    if "type" in display_df.columns:
        display_df["type_vn"] = display_df["type"].map(type_map).fillna(display_df["type"])
    if "confidence" in display_df.columns:
        display_df["conf_pct"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"

    cols = [
        c for c in ["time_display", "type_vn", "topic", "content", "label", "conf_pct", "likes"]
        if c in display_df.columns
    ]
    st.dataframe(
        display_df[cols],
        use_container_width=True,
        hide_index=True,
        height=390,
        column_config={
            "time_display": st.column_config.TextColumn("Thời gian"),
            "type_vn": st.column_config.TextColumn("Loại"),
            "topic": st.column_config.TextColumn("Chủ đề"),
            "content": st.column_config.TextColumn("Nội dung thảo luận", width="large"),
            "label": st.column_config.TextColumn("Quan điểm"),
            "conf_pct": st.column_config.TextColumn("Độ tin cậy"),
            "likes": st.column_config.NumberColumn("Lượt thích"),
        },
    )


def render_tab_dashboard(df: pd.DataFrame) -> None:
    """Tab 1: Tổng quan toàn bộ dữ liệu thảo luận."""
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

    filtered_df = df.copy()
    if selected_type != "all":
        filtered_df = filtered_df[filtered_df["type"] == selected_type]
    if selected_topic != "Tất cả chủ đề":
        filtered_df = filtered_df[filtered_df["topic"] == selected_topic]
    if selected_label != "Tất cả":
        filtered_df = filtered_df[filtered_df["label"] == selected_label]
    if keyword.strip():
        kw = keyword.strip().lower()
        filtered_df = filtered_df[filtered_df["content"].fillna("").str.lower().str.contains(kw, na=False)]

    render_kpi_row(filtered_df)

    if filtered_df.empty:
        st.warning("Không có thảo luận nào khớp với bộ lọc hiện tại.")
        return

    render_charts_row(filtered_df, key_prefix="all")
    render_trend_chart(filtered_df)
    st.markdown(f"##### 📋 Danh sách thảo luận ({len(filtered_df):,} bản ghi)")
    render_clean_table(filtered_df)


def render_tab_today_sentiment(df: pd.DataFrame) -> None:
    """Tab 2: Phân tích quan điểm sinh viên trong ngày hôm nay."""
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
    render_clean_table(day_df)


def render_tab_live_ai(analyzer: PhoBERTSentimentAnalyzer) -> None:
    """Tab 3: Phân tích trực tiếp câu bình luận/bài viết bất kỳ của sinh viên."""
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

        badge_color = COLOR_MAP.get(result.label, "#0EA5E9")
        emoji = SENTIMENT_META.get(result.label, {}).get("emoji", "🎯")

        res_col1, res_col2 = st.columns([1.15, 1])
        with res_col1:
            st.markdown(
                f"""
                <article class="verdict-card" style="--verdict-color: {badge_color};">
                    <div>
                        <header>
                            <h3>{emoji} Kết quả: {result.label}</h3>
                        </header>
                        <p>Độ tin cậy của dự đoán: <b>{result.confidence_percent:.1f}%</b></p>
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
            st.plotly_chart(fig_prob, use_container_width=True)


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

        if st.button("🔄 Cập nhật dữ liệu mới", type="primary", use_container_width=True):
            with st.spinner("Đang thu thập và phân tích bài viết mới..."):
                try:
                    new_count = run_daily_update(analyzer=analyzer)
                    load_labeled_dataset.clear()
                    df = load_labeled_dataset(LABELED_DATA_PATH)
                    if new_count > 0:
                        st.success(f"Đã thêm {new_count} thảo luận mới!")
                    else:
                        st.info("Dữ liệu hiện tại đã là mới nhất.")
                except Exception as exc:
                    st.error(f"Không thể cập nhật: {exc}")

        st.divider()
        enable_3d = st.toggle("✨ Banner 3D chuyển động", value=True)

    inject_theme_and_header(enable_3d_banner=enable_3d)

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Tổng quan",
            "📅 Quan điểm Hôm nay",
            "✨ Phân tích Trực tiếp",
        ]
    )

    with tab1:
        render_tab_dashboard(df)

    with tab2:
        render_tab_today_sentiment(df)

    with tab3:
        render_tab_live_ai(analyzer)


if __name__ == "__main__":
    main()
