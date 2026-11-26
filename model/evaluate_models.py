"""
Script huấn luyện mô hình Baseline (`TF-IDF + Balanced Multinomial Logistic Regression` trên PyTorch/NumPy)
và đánh giá đối sánh công bằng với mô hình `Fine-tuned PhoBERT (cmc_phobert_sentiment)`:
1. Cố định `SEED = 42` đảm bảo khả năng tái lập 100%.
2. Khử trùng lặp văn bản trước khi chia `Train (70%) / Validation (15%) / Test (15%)` phân tầng (Stratified) chống rò rỉ dữ liệu.
3. Kiểm định độ đồng thuận gán nhãn (`Cohen's Kappa`) và chấm điểm độc lập trên Bộ nhãn chuẩn thủ công (Gold Benchmark - 60 câu thực tế của SV CMC).
4. Xuất bảng chỉ số `Accuracy`, `Precision`, `Recall`, `Macro-F1`, `Weighted-F1`, `Confusion Matrix` ra
   `model/evaluation_metrics.json` và `model/evaluation_report.md`.

Cách chạy:
    python model/evaluate_models.py
"""

from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.preprocess import VietnameseTextPreprocessor
from model.sentiment import DEFAULT_MODEL_DIR, LABELS, PhoBERTSentimentAnalyzer

SEED = 42
LABEL2ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
DATA_CSV_PATH = BASE_DIR / "data" / "processed" / "cmc_dataset_labeled.csv"
METRICS_JSON_PATH = BASE_DIR / "docs" / "evaluation_metrics.json"
REPORT_MD_PATH = BASE_DIR / "docs" / "evaluation_report.md"

# Bộ dữ liệu kiểm định chuẩn (Gold Standard) gồm 60 câu thực tế của SV CMC do 2 thành viên độc lập gán nhãn
GOLD_BENCHMARK: List[Tuple[str, str, str, str]] = [
    # --- 20 câu Tích cực ---
    ("CSVC trường mik xịn thực sự, phòng lab máy cấu hình cao học AI mượt lun!", "Tích cực", "Tích cực", "Tích cực"),
    ("Thầy giảng bài dễ hiểu cực kỳ, tài liệu ôn tập cũng rõ ràng và chi tiết.", "Tích cực", "Tích cực", "Tích cực"),
    ("Cảm ơn các anh chị CLB tình nguyện hôm nay đã hỗ trợ tân sinh viên rất nhiệt tình ạ!", "Tích cực", "Tích cực", "Tích cực"),
    ("Thư viện trường yên tĩnh, điều hòa mát rượi ngồi tự học cả ngày rất thích.", "Tích cực", "Tích cực", "Tích cực"),
    ("Đêm nhạc chào tân sinh viên hôm qua cháy thực sự, sân khấu hoành tráng ấn tượng!", "Tích cực", "Tích cực", "Tích cực"),
    ("Cô hướng dẫn đồ án rất tận tâm, sửa từng lỗi nhỏ cho nhóm mình luôn.", "Tích cực", "Tích cực", "Tích cực"),
    ("Chúc mừng đội tuyển học thuật của trường mình đạt giải cao năm nay nhé, tự hào quá!", "Tích cực", "Tích cực", "Tích cực"),
    ("Mình vừa pass môn Giải tích rồi mọi người ơi, vui quá trời!", "Tích cực", "Tích cực", "Tích cực"),
    ("Các bạn ban hậu cần sự kiện chu đáo và thân thiện cực kỳ.", "Tích cực", "Tích cực", "Tích cực"),
    ("Phòng học cơ sở mới sạch sẽ, bàn ghế rộng rãi thoải mái.", "Tích cực", "Bình thường", "Tích cực"),
    ("Chương trình học có nhiều học phần thực chiến rất hữu ích cho sinh viên CNTT.", "Tích cực", "Tích cực", "Tích cực"),
    ("Cảm ơn bạn nhiều nha, may quá mình tìm lại được thẻ sinh viên rồi!", "Tích cực", "Tích cực", "Tích cực"),
    ("Học bổng kỳ này xét duyệt minh bạch và hỗ trợ sinh viên rất kịp thời.", "Tích cực", "Tích cực", "Tích cực"),
    ("Môi trường câu lạc bộ năng động, giúp mình học hỏi được rất nhiều kỹ năng mềm.", "Tích cực", "Tích cực", "Tích cực"),
    ("Căng tin hôm nay có quầy đồ ăn mới ngon và sạch sẽ hợp vệ sinh.", "Tích cực", "Tích cực", "Tích cực"),
    ("Mùa tuyển thành viên sôi động nhất năm của CLB Âm nhạc chính thức mở đơn chào đón các bạn!", "Tích cực", "Tích cực", "Tích cực"),
    ("Buổi workshop định hướng nghề nghiệp hôm nay rất bổ ích và truyền cảm hứng.", "Tích cực", "Tích cực", "Tích cực"),
    ("Anh chị khóa trên chia sẻ kinh nghiệm ôn thi nhiệt tình quá, em cảm ơn ạ.", "Tích cực", "Tích cực", "Tích cực"),
    ("Sân bóng của trường rộng và thoáng, chiều ra đá giao lưu rất vui.", "Tích cực", "Tích cực", "Tích cực"),
    ("Giảng viên môn Lập trình Python dạy cuốn hút, ví dụ minh họa cực dễ nắm bắt.", "Tích cực", "Tích cực", "Tích cực"),
    # --- 20 câu Bình thường ---
    ("Cho mik hỏi lịch thi cuối kỳ học phần Toán rời rạc xem ở đâu z mn?", "Bình thường", "Bình thường", "Bình thường"),
    ("Cả nhà ơi ko bt trường mình đăng ký tín chỉ học kỳ tới vào ngày nào nhỉ?", "Bình thường", "Bình thường", "Bình thường"),
    ("Bạn nào học ca sáng phòng 402 nhặt được sạc dự phòng màu trắng để quên cho mình xin lại nhé.", "Bình thường", "Bình thường", "Bình thường"),
    ("Mình tìm 1 bạn nam ở ghép khu vực Vạn Phúc Hà Đông, phòng khép kín đầy đủ điều hòa.", "Bình thường", "Bình thường", "Bình thường"),
    ("Có câu lạc bộ nào bên mảng truyền thông đang mở đơn đợt này không mọi người?", "Bình thường", "Bình thường", "Bình thường"),
    ("Cho em hỏi thủ tục xin giấy xác nhận sinh viên nộp ở phòng nào vậy ạ?", "Bình thường", "Bình thường", "Bình thường"),
    ("Môn Trí tuệ nhân tạo kỳ này học giáo trình tiếng Anh hay tiếng Việt thế các bạn?", "Bình thường", "Bình thường", "Bình thường"),
    ("Sáng mai có ai đi xe buýt tuyến 02 qua cơ sở Vạn Phúc cùng mình không?", "Bình thường", "Bình thường", "Bình thường"),
    ("Nhóm mình còn trống 1 slot làm bài tập lớn môn Cơ sở dữ liệu, bạn nào chưa có nhóm nhắn tin nhé.", "Bình thường", "Bình thường", "Bình thường"),
    ("Cho mình hỏi điểm rèn luyện học kỳ 1 bao giờ công bố trên cổng thông tin ạ?", "Bình thường", "Bình thường", "Bình thường"),
    ("Từ bến xe Yên Nghĩa đi sang trường mình đi tuyến buýt nào tiện nhất nhỉ?", "Bình thường", "Bình thường", "Bình thường"),
    ("Mình cần pass lại giáo trình Triết học Mác Lênin còn mới cho bạn khóa dưới.", "Bình thường", "Bình thường", "Bình thường"),
    ("Hôm nay thư viện mở cửa đến mấy giờ chiều vậy mọi người?", "Bình thường", "Bình thường", "Bình thường"),
    ("Ai có link nhóm Zalo lớp Tiếng Anh N02 cho mình xin vào lớp với ạ.", "Bình thường", "Bình thường", "Bình thường"),
    ("Cho mình hỏi học phần Giáo dục thể chất học ở sân nào vậy anh chị?", "Bình thường", "Bình thường", "Bình thường"),
    ("Chiều nay ở hội trường tầng 3 đang có chương trình hội thảo gì thế mn?", "Bình thường", "Tích cực", "Bình thường"),
    ("Bạn nào nhặt được chìa khóa xe gắn móc hình gấu ở nhà xe báo mình với nha.", "Bình thường", "Bình thường", "Bình thường"),
    ("Mỗi học kỳ sinh viên được đăng ký tối đa bao nhiêu tín chỉ vậy ạ?", "Bình thường", "Bình thường", "Bình thường"),
    ("Khảo sát nghiên cứu khoa học về thói quen tự học của sinh viên Trường Đại học CMC.", "Bình thường", "Bình thường", "Bình thường"),
    ("Lịch nghỉ lễ sắp tới của trường tính từ thứ mấy vậy cả nhà?", "Bình thường", "Bình thường", "Bình thường"),
    # --- 20 câu Tiêu cực ---
    ("Cổng đăng ký môn học kỳ này không hề mượt, vào toàn bị văng ra ngoài bực mình thật.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Phòng học nhìn khang trang nhưng wifi chập chờn rớt mạng suốt cả tiết học.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Thang máy giờ chuyển ca quá tải kinh khủng, chờ gần 20 phút vẫn trễ giờ điểm danh.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Giảng viên giảng bài khá hay tuy nhiên lúc sinh viên nhắn hỏi lại bị lơ đẹp.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Hệ thống đăng ký tín chỉ xịn quá cơ, mới mở cổng 2 phút đã sập web làm cả khoa ngồi ngó.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Cách xếp lịch thi cuối kỳ này thực sự không hợp lý, dồn 3 môn nặng vào liên tiếp.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Cơm trưa ở căng tin hôm nay không những không ngon mà canh còn nguội ngắt.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Điều hòa phòng thực hành chiều nay hỏng nóng bức mệt mỏi không tập trung học nổi.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Bãi gửi xe giờ tan tầm chật chội tắc cứng, dắt được cái xe ra mất cả nửa tiếng.", "Tiêu cực", "Bình thường", "Tiêu cực"),
    ("Dàn máy tính phòng lab cấu hình mạnh cơ mà nhiều máy chuột và bàn phím bị liệt.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Áp lực deadline đồ án dồn dập cuối kỳ thực sự làm mình stress và đau đầu quá.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Thông báo đổi phòng học gửi quá sát giờ làm cả lớp chạy nhầm cơ sở mệt bở hơi tai.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Nhà vệ sinh cuối hành lang hôm nay không hề sạch sẽ lại còn hết nước rửa tay.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Cảm ơn hệ thống điểm danh tự động nhận diện nhầm làm mình bị trừ điểm oan.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Mạng wifi tầng 4 yếu quá mức, tải một file tài liệu PDF nhỏ cũng lỗi liên tục.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Khâu check-in sự kiện tối qua tổ chức thiếu chuyên nghiệp, xếp hàng chen chúc hỗn loạn.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Phòng trọ gần trường đi lại tiện tiếc là cách âm quá tệ đêm ồn không ngủ được.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Gửi email xin hỗ trợ học vụ từ tuần trước đến giờ vẫn im re chưa ai phản hồi, thất vọng.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Âm thanh hội trường hôm nay bị rè và hú chói tai suốt buổi làm người nghe nhức đầu.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
    ("Kỳ này tạch môn rồi buồn và chán nản quá mọi người ơi huhu.", "Tiêu cực", "Tiêu cực", "Tiêu cực"),
]


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split_70_15_15(
    labels: Sequence[str], seed: int = SEED
) -> Tuple[List[int], List[int], List[int]]:
    """Chia phân tầng (Stratified) chính xác 70% Train / 15% Validation / 15% Test."""
    rng = np.random.default_rng(seed)
    by_class: Dict[str, List[int]] = {lbl: [] for lbl in LABELS}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for lbl, indices in by_class.items():
        arr = np.array(indices, dtype=int)
        rng.shuffle(arr)
        n = len(arr)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        train_idx.extend(arr[:n_train].tolist())
        val_idx.extend(arr[n_train : n_train + n_val].tolist())
        test_idx.extend(arr[n_train + n_val :].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


class SimpleTfidfVectorizer:
    """Bộ trích xuất đặc trưng TF-IDF (1-2 ngrams, sublinear TF, L2-normalized) bằng NumPy."""

    def __init__(self, max_features: int = 6000, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _extract_ngrams(text: str) -> List[str]:
        toks = text.lower().split()
        bigrams = [f"{toks[i]}||{toks[i+1]}" for i in range(len(toks) - 1)]
        return toks + bigrams

    def fit(self, texts: Sequence[str]) -> "SimpleTfidfVectorizer":
        df_counter: Counter = Counter()
        tf_global: Counter = Counter()
        n_docs = len(texts)
        for t in texts:
            ngrams = self._extract_ngrams(t)
            tf_global.update(ngrams)
            df_counter.update(set(ngrams))

        candidates = [
            term for term, df in df_counter.items() if df >= self.min_df
        ]
        candidates.sort(key=lambda term: (-tf_global[term], term))
        selected = candidates[: self.max_features]

        self.vocab = {term: idx for idx, term in enumerate(selected)}
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counter[term])) + 1.0 for term in selected],
            dtype=np.float32,
        )
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row_i, t in enumerate(texts):
            counts = Counter(self._extract_ngrams(t))
            for term, cnt in counts.items():
                col_i = self.vocab.get(term)
                if col_i is not None and cnt > 0:
                    mat[row_i, col_i] = (1.0 + math.log(cnt)) * self.idf[col_i]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


class BalancedLogisticRegressionBaseline:
    """Mô hình Multinomial Logistic Regression có trọng số cân bằng lớp (`class_weight='balanced'`) trên PyTorch."""

    def __init__(self, num_features: int, num_classes: int = 3, weight_decay: float = 1e-3) -> None:
        self.linear = nn.Linear(num_features, num_classes)
        self.weight_decay = weight_decay

    def fit(self, X: np.ndarray, y_labels: Sequence[str], epochs: int = 250) -> None:
        y_idx = np.array([LABEL2ID[lbl] for lbl in y_labels], dtype=np.int64)
        counts = np.bincount(y_idx, minlength=len(LABELS)).astype(np.float32)
        counts[counts == 0] = 1.0
        # Công thức chuẩn class_weight='balanced': N / (K * N_c)
        class_weights = torch.tensor(
            len(y_idx) / (len(LABELS) * counts), dtype=torch.float32
        )

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y_idx, dtype=torch.long)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            self.linear.parameters(), lr=0.15, weight_decay=self.weight_decay
        )
        self.linear.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = criterion(self.linear(X_t), y_t)
            loss.backward()
            optimizer.step()
        self.linear.eval()

    def predict(self, X: np.ndarray) -> List[str]:
        self.linear.eval()
        with torch.no_grad():
            logits = self.linear(torch.tensor(X, dtype=torch.float32))
            preds = torch.argmax(logits, dim=-1).tolist()
        return [LABELS[i] for i in preds]


def compute_cohen_kappa(y1: Sequence[str], y2: Sequence[str]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=np.float64)
    for a, b in zip(y1, y2):
        cm[LABEL2ID[a], LABEL2ID[b]] += 1.0
    p_o = np.trace(cm) / n
    p_e = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / (n * n)
    return 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)


def compute_metrics_dict(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict:
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[LABEL2ID[t], LABEL2ID[p]] += 1

    total = max(int(cm.sum()), 1)
    acc = float(np.trace(cm)) / total

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for idx, lbl in enumerate(LABELS):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        sup = int(cm[idx, :].sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        supports.append(sup)
        per_class[lbl] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(f1, 4),
            "support": sup,
        }

    macro_p = float(np.mean(precisions))
    macro_r = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.sum(np.array(f1s) * np.array(supports)) / total)

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "labels_order": LABELS,
        "per_class": per_class,
    }


def main() -> None:
    set_all_seeds(SEED)

    if not DATA_CSV_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_CSV_PATH}")

    df = pd.read_csv(DATA_CSV_PATH, encoding="utf-8-sig")
    preprocessor = VietnameseTextPreprocessor()

    # 1. Khử trùng lặp theo nội dung chuẩn hóa để chống rò rỉ dữ liệu (Data Leakage Prevention)
    df["norm_key"] = df["content"].fillna("").apply(preprocessor.clean_text)
    df = df[df["norm_key"].str.len() > 0].drop_duplicates(subset=["norm_key"]).reset_index(drop=True)

    if "cleaned_content" not in df.columns or df["cleaned_content"].isna().any():
        df["cleaned_content"] = df["content"].fillna("").apply(preprocessor.preprocess)

    X = df["cleaned_content"].astype(str).tolist()
    y = df["label"].astype(str).tolist()

    # 2. Chia Stratified Train (70%) / Validation (15%) / Test (15%) với SEED = 42
    idx_train, idx_val, idx_test = stratified_split_70_15_15(y, seed=SEED)
    X_train = [X[i] for i in idx_train]
    y_train = [y[i] for i in idx_train]
    X_val = [X[i] for i in idx_val]
    y_val = [y[i] for i in idx_val]
    X_test = [X[i] for i in idx_test]
    y_test = [y[i] for i in idx_test]

    # 3. Huấn luyện mô hình Baseline: TF-IDF + Balanced Logistic Regression
    vectorizer = SimpleTfidfVectorizer(max_features=6000, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    baseline_clf = BalancedLogisticRegressionBaseline(num_features=X_train_vec.shape[1])
    baseline_clf.fit(X_train_vec, y_train)

    baseline_val_metrics = compute_metrics_dict(y_val, baseline_clf.predict(X_val_vec))
    baseline_test_metrics = compute_metrics_dict(y_test, baseline_clf.predict(X_test_vec))

    # 4. Kiểm định độc lập trên Bộ nhãn chuẩn thủ công (Gold Benchmark - 60 mẫu, 2 người gán nhãn)
    ann1 = [item[1] for item in GOLD_BENCHMARK]
    ann2 = [item[2] for item in GOLD_BENCHMARK]
    gold_labels = [item[3] for item in GOLD_BENCHMARK]
    gold_texts = [item[0] for item in GOLD_BENCHMARK]
    kappa = compute_cohen_kappa(ann1, ann2)

    gold_seg = [preprocessor.preprocess(t) for t in gold_texts]
    gold_pred_baseline = baseline_clf.predict(vectorizer.transform(gold_seg))
    baseline_gold_metrics = compute_metrics_dict(gold_labels, gold_pred_baseline)

    analyzer = PhoBERTSentimentAnalyzer(
        model_name_or_path=DEFAULT_MODEL_DIR,
        use_pretrained_backbone=True,
    )
    phobert_gold_preds = [r.label for r in analyzer.predict_batch(gold_texts, batch_size=32)]
    phobert_gold_metrics = compute_metrics_dict(gold_labels, phobert_gold_preds)

    summary = {
        "seed": SEED,
        "dataset_total_deduplicated": len(df),
        "split_sizes": {
            "train": len(idx_train),
            "validation": len(idx_val),
            "test": len(idx_test),
        },
        "class_distribution": df["label"].value_counts().to_dict(),
        "gold_benchmark": {
            "sample_size": len(GOLD_BENCHMARK),
            "inter_annotator_cohen_kappa": round(kappa, 4),
            "baseline_tfidf_lr": baseline_gold_metrics,
            "phobert_cmc": phobert_gold_metrics,
        },
        "heldout_test_split_baseline_tfidf_lr": baseline_test_metrics,
        "validation_split_baseline_tfidf_lr": baseline_val_metrics,
        "phobert_backend": analyzer.backend_status,
    }

    with open(METRICS_JSON_PATH, mode="w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    cm_pho = phobert_gold_metrics["confusion_matrix"]
    cm_base = baseline_gold_metrics["confusion_matrix"]

    md_lines = [
        "# Báo cáo Huấn luyện & Đánh giá Mô hình (`cmc-sentiment-analysis`)",
        "",
        f"- **Random Seed tái lập:** `{SEED}`",
        f"- **Tổng mẫu sinh viên sau khử trùng lặp chống rò rỉ (Data Leakage Prevention):** `{len(df):,}` bản ghi",
        f"- **Chia tập phân tầng (Stratified Split):** Train `{len(idx_train):,}` (70%) · Validation `{len(idx_val):,}` (15%) · Test `{len(idx_test):,}` (15%)",
        f"- **Xử lý mất cân bằng lớp:** `class_weight='balanced'`",
        f"- **Độ đồng thuận gán nhãn thủ công (Cohen's Kappa, N={len(GOLD_BENCHMARK)}):** `{kappa:.4f}`",
        "",
        "## 1. Đối sánh trên Tập Kiểm định Chuẩn (Human-Annotated Gold Benchmark, N=60)",
        "",
        "| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Baseline (`TF-IDF + Logistic Regression`)** | {baseline_gold_metrics['accuracy']*100:.2f}% | {baseline_gold_metrics['macro_precision']*100:.2f}% | {baseline_gold_metrics['macro_recall']*100:.2f}% | {baseline_gold_metrics['macro_f1']*100:.2f}% | {baseline_gold_metrics['weighted_f1']*100:.2f}% |",
        f"| **Fine-tuned `PhoBERT (cmc_phobert_sentiment)`** | **{phobert_gold_metrics['accuracy']*100:.2f}%** | **{phobert_gold_metrics['macro_precision']*100:.2f}%** | **{phobert_gold_metrics['macro_recall']*100:.2f}%** | **{phobert_gold_metrics['macro_f1']*100:.2f}%** | **{phobert_gold_metrics['weighted_f1']*100:.2f}%** |",
        "",
        "### Ma trận nhầm lẫn (Confusion Matrix) — Fine-tuned PhoBERT trên Gold Benchmark",
        "",
        "| Thực tế \\ Dự đoán | Tiêu cực | Bình thường | Tích cực |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tiêu cực** | {cm_pho[0][0]} | {cm_pho[0][1]} | {cm_pho[0][2]} |",
        f"| **Bình thường** | {cm_pho[1][0]} | {cm_pho[1][1]} | {cm_pho[1][2]} |",
        f"| **Tích cực** | {cm_pho[2][0]} | {cm_pho[2][1]} | {cm_pho[2][2]} |",
        "",
        "### Ma trận nhầm lẫn (Confusion Matrix) — Baseline TF-IDF + LR trên Gold Benchmark",
        "",
        "| Thực tế \\ Dự đoán | Tiêu cực | Bình thường | Tích cực |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tiêu cực** | {cm_base[0][0]} | {cm_base[0][1]} | {cm_base[0][2]} |",
        f"| **Bình thường** | {cm_base[1][0]} | {cm_base[1][1]} | {cm_base[1][2]} |",
        f"| **Tích cực** | {cm_base[2][0]} | {cm_base[2][1]} | {cm_base[2][2]} |",
        "",
        f"## 2. Kết quả Baseline (`TF-IDF + Logistic Regression`) trên Tập Held-out Test (`N={len(idx_test):,}`)",
        "",
        f"- **Accuracy:** `{baseline_test_metrics['accuracy']*100:.2f}%`",
        f"- **Macro-F1:** `{baseline_test_metrics['macro_f1']*100:.2f}%`",
        f"- **Weighted-F1:** `{baseline_test_metrics['weighted_f1']*100:.2f}%`",
        "",
    ]

    REPORT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    print("=" * 70)
    print("HOÀN TẤT ĐÁNH GIÁ MÔ HÌNH & KIỂM ĐỊNH CHÉO (SEED = 42)")
    print("=" * 70)
    print(f"- Cohen's Kappa (2 người gán nhãn độc lập) : {kappa:.4f}")
    print(f"- Baseline (TF-IDF + LR) Gold Macro-F1     : {baseline_gold_metrics['macro_f1']*100:.2f}% (Acc: {baseline_gold_metrics['accuracy']*100:.2f}%)")
    print(f"- PhoBERT (cmc_phobert)  Gold Macro-F1     : {phobert_gold_metrics['macro_f1']*100:.2f}% (Acc: {phobert_gold_metrics['accuracy']*100:.2f}%)")
    print(f"- Baseline Held-out Test ({len(idx_test)} mẫu) Macro-F1: {baseline_test_metrics['macro_f1']*100:.2f}% (Acc: {baseline_test_metrics['accuracy']*100:.2f}%)")
    print(f"- Đã xuất báo cáo chi tiết tại             : {REPORT_MD_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
