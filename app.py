"""
Giao diện Dashboard Streamlit phân tích quan điểm sinh viên Trường Đại học CMC.
Sử dụng mô hình PhoBERT đã fine-tune tại `model/cmc_phobert_sentiment`,
tập dữ liệu thực tế `data/cmc_dataset_labeled.csv`, kết hợp giao diện chủ đạo
Xanh da trời (Sky Blue) và hiệu ứng 3D tương tác bằng Three.js (`assets/three_hero.html`).

Cách chạy:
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
LABELED_DATA_PATH = BASE_DIR / "data" / "cmc_dataset_labeled.csv"
CSS_PATH = BASE_DIR / "assets" / "style.css"
THREE_HERO_PATH = BASE_DIR / "assets" / "three_hero.html"

VN_TZ = timezone(timedelta(hours=7))

COLOR_MAP = {
    "Tích cực": "#10B981",     # Xanh ngọc tươi
    "Bình thường": "#0EA5E9",  # Xanh da trời chủ đạo (Sky Blue)
    "Tiêu cực": "#EF4444",     # Đỏ cảnh báo
}

SENTIMENT_META = {
    "Tích cực": {"emoji": "😊", "desc": "Không khí thảo luận tích cực, hào hứng và ủng hộ."},
    "Bình thường": {"emoji": "😐", "desc": "Thảo luận mang tính hỏi đáp, chia sẻ thông tin trung lập."},
    "Tiêu cực": {"emoji": "😟", "desc": "Xuất hiện nhiều phàn nàn, bức xúc hoặc lo lắng cần chú ý."},
}

st.set_page_config(
    page_title="CMC Student Sentiment Analysis",
    page_icon="🎓",
    layout="wide",
)


def inject_custom_theme_and_threejs(enable_3d_banner: bool = True) -> None:
    """Nạp CSS chủ đạo Xanh da trời (`assets/style.css`) và Banner 3D Three.js (`assets/three_hero.html`)."""
    if CSS_PATH.exists():
        css_content = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)

    if enable_3d_banner and THREE_HERO_PATH.exists():
        three_html = THREE_HERO_PATH.read_text(encoding="utf-8")
        components.html(three_html, height=222, scrolling=False)
    else:
        st.title("🎓 Hệ thống Phân tích Quan điểm Sinh viên Trường Đại học CMC")
        st.caption(
            "Mô hình: Fine-tuned PhoBERT (`model/cmc_phobert_sentiment`) | "
            "Tiền xử lý: `data/teencode.json` + `underthesea` | "
            "Dữ liệu: `data/cmc_dataset_labeled.csv`"
        )


@st.cache_resource(show_spinner="Đang nạp mô hình PhoBERT fine-tuned (model/cmc_phobert_sentiment)...")
def load_phobert_analyzer() -> PhoBERTSentimentAnalyzer:
    """
    Chỉ nạp mô hình PhoBERT từ thư mục local `model/cmc_phobert_sentiment`
    đúng 1 lần duy nhất và giữ trong bộ nhớ cache giúp giao diện chạy mượt trên laptop.
    """
    return PhoBERTSentimentAnalyzer(
        model_name_or_path=DEFAULT_MODEL_DIR,
        use_pretrained_backbone=True,
    )


@st.cache_data(show_spinner="Đang tải dữ liệu bài viết và bình luận sinh viên CMC...")
def load_labeled_dataset(csv_path: Path) -> pd.DataFrame:
    """Đọc dữ liệu đã gán nhãn từ `data/cmc_dataset_labeled.csv`."""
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
    return df


def render_tab_dashboard(df: pd.DataFrame) -> None:
    """Hiển thị Tab 1: Dashboard Thống kê từ `data/cmc_dataset_labeled.csv`."""
    if df.empty:
        st.error(f"Không tìm thấy dữ liệu tại `{LABELED_DATA_PATH}`.")
        return

    # --- BỘ LỌC DỮ LIỆU ---
    st.markdown("#### 🔍 Bộ lọc dữ liệu")
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.1, 1.3, 1.1, 1.5])

    with f_col1:
        type_options = {
            "Tất cả (Bài đăng & Bình luận)": "all",
            "📝 Chỉ Bài đăng (post)": "post",
            "💬 Chỉ Bình luận (comment)": "comment",
        }
        selected_type_label = st.selectbox("Loại nội dung:", list(type_options.keys()))
        selected_type = type_options[selected_type_label]

    with f_col2:
        all_topics = ["Tất cả"] + sorted(df["topic"].dropna().unique().tolist())
        selected_topic = st.selectbox("Chủ đề (Topic):", all_topics)

    with f_col3:
        selected_label = st.selectbox(
            "Nhãn cảm xúc:",
            ["Tất cả", "Tích cực", "Bình thường", "Tiêu cực"],
        )

    with f_col4:
        keyword = st.text_input("Tìm kiếm từ khóa trong nội dung:", placeholder="Nhập từ khóa (vd: clb, học phí, wifi...)")

    # Áp dụng bộ lọc
    filtered_df = df.copy()
    if selected_type != "all":
        filtered_df = filtered_df[filtered_df["type"] == selected_type]
    if selected_topic != "Tất cả":
        filtered_df = filtered_df[filtered_df["topic"] == selected_topic]
    if selected_label != "Tất cả":
        filtered_df = filtered_df[filtered_df["label"] == selected_label]
    if keyword.strip():
        kw = keyword.strip().lower()
        filtered_df = filtered_df[filtered_df["content"].fillna("").str.lower().str.contains(kw, na=False)]

    # --- THẺ KPI TỔNG QUAN ---
    total_records = len(filtered_df)
    post_cnt = int((filtered_df["type"] == "post").sum())
    comment_cnt = int((filtered_df["type"] == "comment").sum())
    pos_cnt = int((filtered_df["label"] == "Tích cực").sum())
    neu_cnt = int((filtered_df["label"] == "Bình thường").sum())
    neg_cnt = int((filtered_df["label"] == "Tiêu cực").sum())

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric(
        "📊 Tổng bản ghi",
        f"{total_records:,}",
        f"{post_cnt:,} posts | {comment_cnt:,} comments",
    )
    kpi2.metric(
        "😊 Tích cực",
        f"{pos_cnt:,}",
        f"{(pos_cnt / total_records * 100) if total_records else 0:.1f}%",
    )
    kpi3.metric(
        "😐 Bình thường",
        f"{neu_cnt:,}",
        f"{(neu_cnt / total_records * 100) if total_records else 0:.1f}%",
    )
    kpi4.metric(
        "😟 Tiêu cực",
        f"{neg_cnt:,}",
        f"{(neg_cnt / total_records * 100) if total_records else 0:.1f}%",
    )
    kpi5.metric(
        "👍 Tổng lượt thích",
        f"{int(filtered_df['likes'].sum()):,}",
        f"TB: {filtered_df['likes'].mean() if total_records else 0:.1f} likes/bài",
    )

    st.divider()

    # --- BIỂU ĐỒ TRÒN & BIỂU ĐỒ CỘT THEO CHỦ ĐỀ ---
    chart_col1, chart_col2 = st.columns([1, 1.35])

    with chart_col1:
        st.subheader("🥧 Tỷ lệ 3 nhãn cảm xúc")
        if not filtered_df.empty:
            pie_df = (
                filtered_df["label"]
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
                hole=0.42,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label+value")
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
                legend_title_text="Nhãn cảm xúc",
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.warning("Không có dữ liệu phù hợp với điều kiện lọc hiện tại.")

    with chart_col2:
        st.subheader("📊 Phân bố cảm xúc theo Chủ đề (Topic)")
        if not filtered_df.empty:
            topic_df = (
                filtered_df.groupby(["topic", "label"])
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
                labels={"topic": "Chủ đề thảo luận", "count": "Số lượng", "label": "Nhãn cảm xúc"},
                text_auto=True,
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("Không có dữ liệu phù hợp với điều kiện lọc hiện tại.")

    st.divider()

    # --- BẢNG DANH SÁCH BÀI VIẾT & BÌNH LUẬN THỰC TẾ ---
    st.subheader(f"📋 Danh sách bài viết & bình luận thực tế ({len(filtered_df):,} bản ghi)")
    display_cols = ["id", "type", "time", "topic", "content", "likes", "label", "confidence"]
    available_cols = [c for c in display_cols if c in filtered_df.columns]

    display_df = filtered_df[available_cols].copy()
    if "confidence" in display_df.columns:
        display_df["confidence"] = (display_df["confidence"] * 100).round(2).astype(str) + "%"

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=420,
        column_config={
            "id": st.column_config.TextColumn("ID"),
            "type": st.column_config.TextColumn("Loại"),
            "time": st.column_config.TextColumn("Thời gian"),
            "topic": st.column_config.TextColumn("Chủ đề"),
            "content": st.column_config.TextColumn("Nội dung bài viết / bình luận", width="large"),
            "likes": st.column_config.NumberColumn("Lượt thích"),
            "label": st.column_config.TextColumn("Nhãn cảm xúc"),
            "confidence": st.column_config.TextColumn("Độ tự tin"),
        },
    )


def render_tab_live_ai(analyzer: PhoBERTSentimentAnalyzer) -> None:
    """Hiển thị Tab 2: Phân tích AI Trực tiếp bằng mô hình `cmc_phobert_sentiment`."""
    st.subheader("🤖 Phân tích Cảm xúc Sinh viên Trực tiếp với `cmc_phobert_sentiment`")
    st.markdown(
        "Nhập bất kỳ câu bài viết hoặc bình luận nào của sinh viên trường Đại học CMC "
        "(hỗ trợ tự động chuẩn hóa từ viết tắt qua `data/teencode.json` và tách từ tiếng Việt bằng `underthesea` trước khi đưa vào PhoBERT):"
    )

    sample_options = [
        "Tự nhập nội dung bất kỳ...",
        "CSVC trường mik xịn sò thực sự, phòng lab máy cấu hình cao học AI mượt lun!",
        "Giao hàng không những không nhanh mà còn vỡ nát hết cả hộp bên trong.",
        "Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn.",
        "Tư vấn nhiệt tình cơ mà áo bị rách một đường dài ở cổ.",
        "Tuyệt vời quá cơ, đặt màu đen giao màu hồng.",
        "Hàng xịn đến mức giặt 1 lần đã phai màu loang lổ.",
        "Giảng viên giảng bài khá hay tuy nhiên lúc sinh viên nhắn hỏi lại bị lơ đẹp.",
        "Cho mik hỏi lịch thi cuối kỳ học phần Toán rời rạc xem ở đâu z mn?",
    ]
    chosen_sample = st.selectbox("💡 Chọn nhanh câu mẫu để thử nghiệm:", sample_options)

    default_text = (
        "CSVC trường mik xịn sò thực sự, phòng lab máy cấu hình cao học AI mượt lun!"
        if chosen_sample == sample_options[0]
        else chosen_sample
    )

    user_text = st.text_area(
        "✍️ Nhập nội dung bình luận / bài viết của sinh viên:",
        value=default_text,
        height=120,
        placeholder="Gõ câu bình luận chứa teencode (vd: mik, ko, đk, dkmh, csvc, clb, gv, sv)...",
    )

    if st.button("🚀 Dự đoán với PhoBERT (`cmc_phobert_sentiment`)", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung văn bản trước khi phân tích.")
            return

        with st.spinner("Đang chuẩn hóa teencode, tách từ Underthesea và suy luận bằng PhoBERT..."):
            result = analyzer.predict(user_text)

        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            st.markdown("##### 1️⃣ Văn bản sau khi chuẩn hóa `teencode.json` & tách từ `underthesea`")
            st.code(result.preprocessed_text, language="text")

            badge_color = COLOR_MAP.get(result.label, "#0EA5E9")
            st.markdown(
                f"""
                ##### 2️⃣ Kết quả dự đoán từ `cmc_phobert_sentiment`
                <div style="padding: 16px 20px; border-radius: 12px; background-color: rgba(255, 255, 255, 0.88); border: 1px solid {badge_color}55; border-left: 6px solid {badge_color}; margin-top: 8px; box-shadow: 0 6px 18px rgba(2, 132, 199, 0.10);">
                    <div style="font-size: 1.4rem; font-weight: 800; color: {badge_color};">
                        Nhãn cảm xúc: {result.label}
                    </div>
                    <div style="margin-top: 6px; font-size: 1.05rem; color: #0c4a6e;">
                        Độ tự tin (Confidence Score): <b>{result.confidence_percent:.2f}%</b>
                    </div>
                    <div style="margin-top: 4px; font-size: 0.85rem; color: #0369a1; opacity: 0.85;">
                        Engine: {result.backend}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_col2:
            st.markdown("##### 📊 Phân bố xác suất dự đoán (3 lớp)")
            prob_df = pd.DataFrame(
                {
                    "Nhãn cảm xúc": list(result.probabilities.keys()),
                    "Độ tự tin (%)": [round(v * 100, 2) for v in result.probabilities.values()],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Độ tự tin (%)",
                y="Nhãn cảm xúc",
                orientation="h",
                color="Nhãn cảm xúc",
                color_discrete_map=COLOR_MAP,
                range_x=[0, 100],
                text_auto=".2f",
            )
            fig_prob.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                height=240,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_prob, use_container_width=True)


def render_tab_today_sentiment(df: pd.DataFrame) -> None:
    """Hiển thị Tab 3: Phân tích Quan điểm Sinh viên Hôm nay (Tích cực / Bình thường / Tiêu cực)."""
    today_vn = datetime.now(VN_TZ).date()
    st.subheader(f"📅 Phân tích Quan điểm Sinh viên Hôm nay ({today_vn.strftime('%d/%m/%Y')})")

    if df.empty or "time" not in df.columns:
        st.warning("Chưa có dữ liệu thời gian để phân tích theo ngày.")
        return

    time_df = df.copy()
    parsed_dt = pd.to_datetime(time_df["time"], errors="coerce", utc=True)
    time_df["local_dt"] = parsed_dt.dt.tz_convert(VN_TZ)
    time_df = time_df.dropna(subset=["local_dt"]).copy()

    if time_df.empty:
        st.warning("Không có bản ghi nào có định dạng thời gian hợp lệ.")
        return

    time_df["local_date"] = time_df["local_dt"].dt.date
    time_df["local_hour"] = time_df["local_dt"].dt.hour

    ctrl_col1, ctrl_col2 = st.columns([1.2, 2.8])
    with ctrl_col1:
        selected_date = st.date_input(
            "📆 Chọn ngày phân tích (giờ Việt Nam UTC+7):",
            value=today_vn,
        )
    with ctrl_col2:
        type_choice = st.radio(
            "Lọc loại nội dung:",
            ["Tất cả", "📝 Chỉ Bài đăng (post)", "💬 Chỉ Bình luận (comment)"],
            horizontal=True,
        )

    day_df = time_df[time_df["local_date"] == selected_date].copy()
    if type_choice == "📝 Chỉ Bài đăng (post)":
        day_df = day_df[day_df["type"] == "post"]
    elif type_choice == "💬 Chỉ Bình luận (comment)":
        day_df = day_df[day_df["type"] == "comment"]

    is_today = selected_date == today_vn
    date_label = "hôm nay" if is_today else f"ngày {selected_date.strftime('%d/%m/%Y')}"

    if day_df.empty:
        latest_date = time_df["local_date"].max()
        st.info(
            f"ℹ️ Chưa có bài viết hoặc bình luận nào được ghi nhận cho **{date_label}** "
            f"({selected_date.strftime('%d/%m/%Y')}).\n\n"
            f"- Bạn có thể bấm **🔄 Cập nhật bài viết mới ngay** ở thanh bên trái để cào dữ liệu mới nhất.\n"
            f"- Ngày gần nhất có dữ liệu trong hệ thống là **{latest_date.strftime('%d/%m/%Y')}** "
            f"(bạn có thể chọn ngày này ở ô lịch phía trên)."
        )
        return

    total_day = len(day_df)
    pos_cnt = int((day_df["label"] == "Tích cực").sum())
    neu_cnt = int((day_df["label"] == "Bình thường").sum())
    neg_cnt = int((day_df["label"] == "Tiêu cực").sum())

    pos_pct = pos_cnt / total_day * 100
    neu_pct = neu_cnt / total_day * 100
    neg_pct = neg_cnt / total_day * 100
    net_score = (pos_cnt - neg_cnt) / total_day * 100

    counts = {"Tích cực": pos_cnt, "Bình thường": neu_cnt, "Tiêu cực": neg_cnt}
    max_cnt = max(counts.values())
    top_labels = [lbl for lbl, cnt in counts.items() if cnt == max_cnt]

    if len(top_labels) == 1:
        dominant_label = top_labels[0]
        verdict_color = COLOR_MAP[dominant_label]
        verdict_emoji = SENTIMENT_META[dominant_label]["emoji"]
        verdict_desc = SENTIMENT_META[dominant_label]["desc"]
        verdict_title = f"Quan điểm chủ đạo {date_label}: {dominant_label}"
    else:
        verdict_color = "#0EA5E9"
        verdict_emoji = "⚖️"
        verdict_title = f"Quan điểm {date_label}: Cân bằng ({' & '.join(top_labels)})"
        verdict_desc = "Tỷ lệ các nhóm cảm xúc đang ngang nhau, chưa có xu hướng áp đảo rõ rệt."

    # --- THẺ KẾT LUẬN CHỦ ĐẠO ---
    st.markdown(
        f"""
        <div style="padding: 18px 22px; border-radius: 14px; background: rgba(255, 255, 255, 0.90); border: 1px solid {verdict_color}55; border-left: 7px solid {verdict_color}; box-shadow: 0 8px 22px rgba(2, 132, 199, 0.10); margin-bottom: 16px;">
            <div style="font-size: 1.45rem; font-weight: 800; color: {verdict_color};">
                {verdict_emoji} {verdict_title}
            </div>
            <div style="margin-top: 6px; font-size: 1rem; color: #0c4a6e;">
                {verdict_desc}
            </div>
            <div style="margin-top: 10px; font-size: 0.95rem; color: #0369a1;">
                <b>Tỷ lệ:</b> 🟢 Tích cực <b>{pos_pct:.1f}%</b> ({pos_cnt}) &nbsp;|&nbsp;
                🔵 Bình thường <b>{neu_pct:.1f}%</b> ({neu_cnt}) &nbsp;|&nbsp;
                🔴 Tiêu cực <b>{neg_pct:.1f}%</b> ({neg_cnt}) &nbsp;|&nbsp;
                📈 Chỉ số cảm xúc ròng (Net Sentiment): <b>{net_score:+.1f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- KPI TRONG NGÀY ---
    post_cnt = int((day_df["type"] == "post").sum())
    cmt_cnt = int((day_df["type"] == "comment").sum())
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📊 Tổng thảo luận", f"{total_day:,}", f"{post_cnt} posts | {cmt_cnt} comments")
    k2.metric("😊 Tích cực", f"{pos_cnt:,}", f"{pos_pct:.1f}%")
    k3.metric("😐 Bình thường", f"{neu_cnt:,}", f"{neu_pct:.1f}%")
    k4.metric("😟 Tiêu cực", f"{neg_cnt:,}", f"{neg_pct:.1f}%")
    k5.metric("👍 Tổng lượt thích", f"{int(day_df['likes'].sum()):,}", f"TB {day_df['likes'].mean():.1f}/bài")

    st.divider()

    # --- BIỂU ĐỒ TRONG NGÀY ---
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown(f"##### 🥧 Tỷ lệ quan điểm {date_label}")
        pie_df = (
            day_df["label"]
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
            hole=0.45,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label+value")
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=15, b=15, l=10, r=10),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.markdown(f"##### ⏰ Diễn biến quan điểm theo giờ ({selected_date.strftime('%d/%m/%Y')})")
        hourly_df = (
            day_df.groupby(["local_hour", "label"])
            .size()
            .reset_index(name="count")
        )
        hourly_df["Giờ"] = hourly_df["local_hour"].apply(lambda h: f"{h:02d}:00")
        fig_hour = px.bar(
            hourly_df,
            x="Giờ",
            y="count",
            color="label",
            barmode="stack",
            color_discrete_map=COLOR_MAP,
            category_orders={"label": ["Tích cực", "Bình thường", "Tiêu cực"]},
            labels={"Giờ": "Khung giờ (VN)", "count": "Số lượng", "label": "Quan điểm"},
            text_auto=True,
        )
        fig_hour.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=15, b=15, l=10, r=10),
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    st.markdown(f"##### 🏷️ Chủ đề nổi bật {date_label}")
    topic_day_df = (
        day_df.groupby(["topic", "label"])
        .size()
        .reset_index(name="count")
    )
    fig_topic = px.bar(
        topic_day_df,
        x="topic",
        y="count",
        color="label",
        barmode="group",
        color_discrete_map=COLOR_MAP,
        category_orders={"label": ["Tích cực", "Bình thường", "Tiêu cực"]},
        labels={"topic": "Chủ đề", "count": "Số lượng", "label": "Quan điểm"},
        text_auto=True,
    )
    fig_topic.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=15, b=15, l=10, r=10),
    )
    st.plotly_chart(fig_topic, use_container_width=True)

    st.divider()

    # --- DANH SÁCH CHI TIẾT TRONG NGÀY ---
    st.markdown(f"##### 📋 Chi tiết bài viết & bình luận {date_label} ({total_day:,} bản ghi)")
    table_df = day_df.sort_values("local_dt", ascending=False).copy()
    table_df["giờ_vn"] = table_df["local_dt"].dt.strftime("%H:%M:%S")
    if "confidence" in table_df.columns:
        table_df["confidence"] = (table_df["confidence"] * 100).round(2).astype(str) + "%"

    show_cols = [c for c in ["giờ_vn", "type", "topic", "content", "likes", "label", "confidence"] if c in table_df.columns]
    st.dataframe(
        table_df[show_cols],
        use_container_width=True,
        hide_index=True,
        height=380,
        column_config={
            "giờ_vn": st.column_config.TextColumn("Giờ (VN)"),
            "type": st.column_config.TextColumn("Loại"),
            "topic": st.column_config.TextColumn("Chủ đề"),
            "content": st.column_config.TextColumn("Nội dung", width="large"),
            "likes": st.column_config.NumberColumn("Lượt thích"),
            "label": st.column_config.TextColumn("Quan điểm"),
            "confidence": st.column_config.TextColumn("Độ tự tin"),
        },
    )


def main() -> None:
    # Load model 1 lần duy nhất qua @st.cache_resource
    analyzer = load_phobert_analyzer()
    df = load_labeled_dataset(LABELED_DATA_PATH)

    with st.sidebar:
        st.header("🎨 Giao diện & Hiệu ứng")
        enable_3d = st.toggle("✨ Bật hiệu ứng 3D Three.js", value=True)
        st.divider()

        st.header("🔄 Tự động Cập nhật Dữ liệu")
        st.caption(
            "Kết nối Apify (`facebook-groups-scraper`) cào 9 bài đăng mới nhất kèm bình luận, "
            "lọc trùng và gán nhãn trực tiếp bằng mô hình `cmc_phobert_sentiment`."
        )
        if st.button("🔄 Cập nhật bài viết mới ngay", type="primary", use_container_width=True):
            with st.spinner("Đang cào bài viết mới từ Facebook Group & phân tích bằng PhoBERT..."):
                try:
                    new_count = run_daily_update(analyzer=analyzer)
                    load_labeled_dataset.clear()
                    df = load_labeled_dataset(LABELED_DATA_PATH)
                    if new_count > 0:
                        st.success(f"🎉 Đã cào và cập nhật thêm {new_count} bài viết/bình luận mới!")
                    else:
                        st.info("ℹ️ Không có bài viết/bình luận mới nào (dữ liệu đã là mới nhất).")
                except Exception as exc:
                    st.error(f"⚠️ Lỗi khi cập nhật dữ liệu: {exc}")

        st.divider()
        st.header("🤖 Thông tin Mô hình")
        st.info(f"**Engine đang chạy:**\n{analyzer.backend_status}")
        st.markdown(
            f"""
            - **Đường dẫn model:** `model/cmc_phobert_sentiment`
            - **Từ điển Teencode:** `data/teencode.json`
            - **Tách từ tiếng Việt:** `underthesea`
            - **Dữ liệu thống kê:** `{LABELED_DATA_PATH.name}` ({len(df):,} dòng)
            - **3 nhãn phân lớp:**
              - 🟢 `Tích cực` (ID: 2)
              - 🔵 `Bình thường` (ID: 1)
              - 🔴 `Tiêu cực` (ID: 0)
            """
        )

    inject_custom_theme_and_threejs(enable_3d_banner=enable_3d)

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Tab 1: Dashboard Thống kê",
            "🤖 Tab 2: Phân tích AI Trực tiếp",
            "📅 Tab 3: Quan điểm Hôm nay",
        ]
    )

    with tab1:
        render_tab_dashboard(df)

    with tab2:
        render_tab_live_ai(analyzer)

    with tab3:
        render_tab_today_sentiment(df)


if __name__ == "__main__":
    main()
