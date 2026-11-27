"""
Module suy luận cảm xúc (Tiêu cực, Bình thường, Tích cực) sử dụng mô hình PhoBERT
đã fine-tune lưu tại đường dẫn local `model/cmc_phobert_sentiment`, kết hợp:
1. Chuẩn hóa văn bản & teencode qua `data/teencode.json` (tuyệt đối giữ nguyên từ phủ định & chuyển ý).
2. Nối cụm phủ định + từ tích cực và tách trọng tâm mệnh đề đứng sau từ chuyển ý (`nhưng`, `cơ mà`, `tiếc là`...).
3. Tách từ tiếng Việt bằng `underthesea.word_tokenize(..., format='text')`.
4. Bộ quy tắc hậu xử lý (Post-processing) chuyên biệt bắt 3 cấp độ Tiêu cực khó:
   - Cấp độ 1: Phủ định của từ tích cực (VD: 'không hề đẹp', 'không những không nhanh mà còn vỡ nát').
   - Cấp độ 2: Khen chê lẫn lộn (VD: 'Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn').
   - Cấp độ 3: Mỉa mai châm biếm & từ khóa hậu quả nghiêm trọng (VD: 'Tuyệt vời quá cơ, đặt màu đen giao màu hồng').
"""

from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple, Union

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.preprocess import (
    CONTRAST_CONJUNCTIONS,
    NEGATION_WORDS,
    POSITIVE_POLARITY_TERMS,
    VietnameseTextPreprocessor,
)

try:
    from underthesea import word_tokenize
except ImportError:
    word_tokenize = None

DEFAULT_MODEL_DIR = BASE_DIR / "model" / "cmc_phobert_sentiment"
DEFAULT_TEENCODE_PATH = BASE_DIR / "data" / "dictionaries" / "teencode.json"

ID2LABEL: Dict[int, str] = {
    0: "Tiêu cực",
    1: "Bình thường",
    2: "Tích cực",
}
LABELS: List[str] = ["Tiêu cực", "Bình thường", "Tích cực"]

# Từ khóa tích cực thông thường
POSITIVE_KEYWORDS: List[str] = [
    "tốt", "rất tốt", "xuất_sắc", "xịn", "mượt", "nhiệt_tình", "dễ hiểu",
    "tâm_huyết", "hiện_đại", "mát", "yên_tĩnh", "thích", "yêu", "hài_lòng",
    "hợp_lý", "nhanh", "hữu_ích", "tuyệt_vời", "cháy", "đỉnh", "qua môn",
    "thực_chiến", "cơ_hội", "hỗ_trợ", "thân_thiện", "sạch_sẽ", "đẹp",
    "xinh_đẹp", "xinh", "ấn_tượng", "nhiệt_huyết", "tự_hào", "tài_năng",
    "hấp_dẫn", "vui", "cảm_ơn", "ủng_hộ", "hân_hạnh", "đam_mê", "an_toàn",
]

# Từ khóa tiêu cực thông thường (đã loại bỏ các từ đa nghĩa dễ bắt nhầm như 'nóng', 'để quên', 'thiếu', 'mất')
NEGATIVE_KEYWORDS: List[str] = [
    "chậm", "lỗi hệ_thống", "thất_vọng", "mệt_mỏi", "chập_chờn",
    "kém", "tệ", "đắt", "ồn_ào", "chật_chội", "trượt môn",
    "quá_tải", "bất_tiện", "ức_chế", "huhu",
    "mất thời_gian", "dồn_dập", "áp_lực", "than_phiền",
    "vô_duyên", "xàm", "lừa_đảo",
    "buồn", "chán", "khóc", "bực", "phốt", "hỏng",
]

# Từ khóa hậu quả nghiêm trọng (Severe Consequence Keywords) -> Bắt buộc hậu xử lý về Tiêu cực
SEVERE_NEGATIVE_KEYWORDS: List[str] = [
    "vỡ nát", "vỡ_nát", "bể nát", "bể_nát", "vỡ tan", "bị vỡ", "nứt vỡ",
    "bị rách", "rách nát", "rách_nát", "rách toạc", "áo bị rách", "rách",
    "phai màu", "phai_màu", "bạc màu", "ra màu", "loang màu",
    "lơ đẹp", "lơ_đẹp", "bơ đẹp", "bơ luôn", "im re", "không thèm trả lời",
    "quá tệ", "quá_tệ", "cực tệ", "siêu tệ", "tồi tệ", "tồi_tệ", "tệ hại", "tệ_hại",
    "bực mình", "bực_mình", "bực cả mình", "điên máu", "sôi máu", "tức điên",
    "đau đầu", "đau_đầu", "nhức đầu", "stress", "ám ảnh",
    "cục tức", "cục_tức", "mua cục tức", "rước cục tức", "ôm cục tức",
    "không lên nguồn", "bật không lên", "sập nguồn", "chết nguồn", "chết máy", "treo máy",
    "liệt cảm ứng", "loạn cảm ứng", "hỏng luôn", "hư luôn", "chập điện",
    "móp méo", "móp_méo", "biến dạng", "gãy nát", "bị gãy", "bung keo", "bung chỉ", "sứt chỉ",
    "bốc mùi", "mùi hôi", "ẩm mốc", "bị mốc", "ôi thiu", "hết hạn",
    "giao sai", "giao nhầm", "hàng giả", "hàng nhái", "hàng đểu", "kém chất lượng",
    "phí tiền", "mất tiền oan", "tiền mất tật mang", "vứt đi", "ném vào sọt rác",
    "sập web", "rớt mạng", "mất mạng", "không vào được", "trừ điểm oan",
]

# Cấp độ 4: Từ ngữ chửi thề, văng tục, xúc phạm nhân phẩm/trí tuệ & cụm không dấu tiêu cực
PROFANITY_AND_INSULT_TERMS: List[str] = [
    # Chửi thề & viết tắt văng tục phổ biến
    "địt", "đéo", "dell", "đel", "đếch", "đách",
    "đm", "dm", "đmm", "dmm", "đcmm", "dcmm", "đkm", "dkm", "đcm", "dcm",
    "cmn", "cmm", "cc", "cl", "clm", "clgt", "cdgt",
    "cặc", "lồn", "buồi", "đĩ", "cứt", "như cứt", "như hạch", "như cc", "như cl",
    "quần què", "củ chuối", "vãi cứt", "mẹ kiếp", "khốn kiếp", "tiên sư", "tổ sư",
    "chết tiệt", "chó chết", "chó đẻ", "chó má", "đồ chó", "con chó", "thằng chó", "lũ chó", "bọn chó",
    # Xúc phạm trí tuệ, nhân cách, thái độ
    "ngu", "ngu ngốc", "ngu dốt", "ngu xuẩn", "ngu si", "ngu học",
    "dốt", "dốt nát", "óc chó", "óc lợn", "óc bò",
    "não tàn", "não phẳng", "não ngắn", "não tôm", "thiểu năng", "đần", "đần độn",
    "khùng", "thần kinh", "đồ điên", "bị điên", "phát điên", "dở hơi", "ngáo", "ngáo đá",
    "hãm", "hãm tài", "hãm l", "xàm l", "nhảm nhí", "vớ vẩn", "tào lao",
    "vô học", "mất dạy", "vô văn hóa", "vô ý thức", "vô trách nhiệm", "vô liêm sỉ",
    "bố láo", "láo toét", "mặt dày", "trơ trẽn", "khốn nạn", "bỉ ổi", "đê tiện", "hèn hạ",
    "rác rưởi", "như rác", "quá rác", "rác thật", "phế vật", "ăn hại", "vô dụng", "cặn bã",
    "nhục", "nhục nhã", "cút", "biến đi", "biến mẹ", "câm mồm", "im mồm",
    "hút máu", "bào tiền", "chặt chém", "tắc trách", "quan liêu", "hách dịch", "lồi lõm", "khinh người",
    # Cụm gõ nhanh không dấu mang nghĩa chửi/tiêu cực rõ rệt
    "ngu vl", "ngu vcl", "ngu vkl", "chan vl", "met vl", "te vl", "lag vl", "dat vl", "cay vl", "buc vl",
    "uc che", "buc minh", "mat day", "vo hoc", "khon nan", "rac ruoi", "oc cho", "nao tan", "bo lao",
    "deo hieu", "deo duoc", "deo on", "nhu cut", "nhu hach", "quan que",
    "do dien", "thang dien", "con dien", "thang ngu", "con ngu", "bon ngu", "lu ngu", "do ngu", "do dot", "cam mom",
]

PROFANITY_REGEX: re.Pattern = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(t) for t in sorted(PROFANITY_AND_INSULT_TERMS, key=len, reverse=True))
    + r")(?!\w)"
)

# Từ cảm thán lóng mạnh ('vl', 'vcl', 'vkl', 'vcđ', 'vđ', 'vãi chưởng', 'vãi đái')
SLANG_INTENSIFIER_REGEX: re.Pattern = re.compile(
    r"(?<!\w)(?:vl|vcl|vkl|vcđ|vđ|vãi\s+chưởng|vãi\s+đái|vãi\s+l|vãi\s+c)(?!\w)"
)
POSITIVE_SLANG_CONTEXT_REGEX: re.Pattern = re.compile(
    r"(?<!không\s)(?<!chẳng\s)(?<!chả\s)(?<!chưa\s)\b"
    r"(?:đẹp|xịn|ngon|đỉnh|hay|mượt|vui|giỏi|nhanh|thích|mát|tốt|ổn|xinh|cháy|cuốn|mạnh|rẻ|nhiệt\s+tình)"
    r"\s+(?:vl|vcl|vkl|vcđ|vđ|vãi\s+chưởng|vãi)(?!\w)"
)

# Các mẫu cấu trúc Mỉa mai / Châm biếm (Sarcasm / Irony Regex Patterns)
SARCASM_PATTERNS: List[re.Pattern] = [
    # 1. "Tuyệt vời quá cơ", "xịn quá cơ", "nhanh quá cơ", "nhiệt tình quá cơ"...
    re.compile(
        r"\b(tuyệt\s*vời|tốt|xịn|đẹp|nhanh|hay|đỉnh|kỹ|nhiệt\s*tình|chu\s*đáo|uy\s*tín|chất\s*lượng|hiện\s*đại)\s+(quá\s+cơ|thật\s+đấy|ghê\s+cơ|quá\s+trời\s+luôn)\b"
    ),
    # 2. "Hàng xịn đến mức giặt 1 lần đã phai màu", "bền đến mức...", "nhanh đến mức..."
    re.compile(
        r"\b(xịn|tốt|bền|đẹp|nhanh|kỹ|chất\s*lượng|mượt|hiện\s*đại|mát|nhiệt\s*tình)\s+đến\s+(mức|nỗi)\b"
    ),
    # 3. "Đặt màu đen giao màu hồng", "đặt size M giao size XL", "đặt một đằng giao một nẻo"
    re.compile(
        r"\bđặt\s+(màu|size|mẫu|loại|cỡ|hàng|món|một\s+đằng)\s+([^,.;]+?)\s+(mà\s+|lại\s+)?giao\s+(màu|size|mẫu|loại|cỡ|hàng|món|một\s+nẻo)\b"
    ),
    # 4. "Giặt 1 lần đã phai màu / rách / giãn", "dùng 2 ngày đã hỏng"
    re.compile(
        r"\b(giặt|mặc|dùng|xài|đi|bật|cắm|học|ngồi)\s+(được\s+|mới\s+|có\s+)?\d+\s*(lần|ngày|hôm|bữa|tuần|tiếng|phút|buổi)\s+(đã|là|thì)\s+(phai|rách|giãn|xù|hỏng|hư|bung|vỡ|gãy|sập|tắt|chết|lag|đơ|tróc)\b"
    ),
    # 5. "Không những không <tích cực> mà còn <tiêu cực>"
    re.compile(
        r"\bkhông\s+những\s+(không|chẳng|chả|chưa)\b.*?\bmà\s+còn\b"
    ),
    # 6. Khen mỉa mai ở đầu câu đi kèm dấu phẩy và sự cố phía sau ("Tuyệt vời lắm, ...", "Cảm ơn shop đã...")
    re.compile(
        r"\b(tuyệt\s*vời|xuất\s*sắc|10\s*điểm|đỉnh\s*cao|cảm\s*ơn|uy\s*tín\s*ghê|xịn\s*sò\s*ghê)\b.*?\b(giao\s+sai|giao\s+nhầm|hỏng|rách|vỡ|lơ\s+đẹp|cục\s+tức|phai\s+màu|không\s+lên|sập|lag|chậm|mất\s+tiền|bực|đau\s+đầu|quá\s+tệ|thất\s+vọng)\b"
    ),
]


@dataclass
class SentimentResult:
    raw_text: str
    preprocessed_text: str
    label: str
    confidence: float          # Giá trị từ 0.0 -> 1.0 (ví dụ: 0.9425)
    confidence_percent: float  # Giá trị phần trăm từ 0.0 -> 100.0 (ví dụ: 94.25)
    probabilities: Dict[str, float]
    backend: str


class PhoBERTSentimentAnalyzer:
    """Bộ phân tích cảm xúc bài viết sinh viên CMC từ mô hình fine-tuned local kèm Hậu xử lý 3 cấp độ."""

    def __init__(
        self,
        model_name_or_path: Optional[Union[str, Path]] = None,
        teencode_path: Optional[Path] = None,
        use_pretrained_backbone: bool = True,
    ) -> None:
        resolved_path = Path(model_name_or_path) if model_name_or_path else DEFAULT_MODEL_DIR
        self.model_dir = resolved_path if resolved_path.exists() else DEFAULT_MODEL_DIR
        self.model_name_or_path = str(
            self.model_dir if self.model_dir.exists() else (model_name_or_path or DEFAULT_MODEL_DIR)
        )
        self.preprocessor = VietnameseTextPreprocessor(
            teencode_path=teencode_path or DEFAULT_TEENCODE_PATH
        )
        self.tokenizer = None
        self.model = None
        self.id2label: Dict[int, str] = dict(ID2LABEL)
        self.device = "cpu"
        self.backend_status = "Fallback Lexicon Mode"

        if use_pretrained_backbone:
            self._load_local_phobert()

    def _load_local_phobert(self) -> None:
        """Tải trực tiếp tokenizer và mô hình đã fine-tune từ `model/cmc_phobert_sentiment`."""
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            target_path = str(self.model_dir) if self.model_dir.exists() else self.model_name_or_path

            self.tokenizer = AutoTokenizer.from_pretrained(
                target_path, local_files_only=self.model_dir.exists()
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                target_path,
                local_files_only=self.model_dir.exists(),
            )
            self.model.to(self.device)
            self.model.eval()

            cfg_id2label = getattr(self.model.config, "id2label", None)
            if isinstance(cfg_id2label, dict) and cfg_id2label:
                self.id2label = {int(k): str(v) for k, v in cfg_id2label.items()}

            self.backend_status = (
                f"Fine-tuned PhoBERT ({Path(target_path).name}) [{self.device.upper()}] + Hard-Neg PostProcessor"
            )
        except Exception as exc:
            self.tokenizer = None
            self.model = None
            self.backend_status = (
                f"Fallback Mode + Hard-Neg PostProcessor ({type(exc).__name__})"
            )

    def preprocess_input(self, text: str) -> str:
        """
        Chuẩn hóa câu đầu vào qua `data/teencode.json`, nối cụm phủ định
        và tách từ tiếng Việt bằng `underthesea.word_tokenize(..., format='text')`.
        """
        return self.preprocessor.preprocess(text, segment=True, bind_negations=True)

    def _detect_hard_negative_signals(
        self, cleaned_plain: str, segmented_text: str
    ) -> Tuple[bool, int, List[str]]:
        """
        Kiểm tra 3 cấp độ Tiêu cực khó trên câu đã làm sạch (`cleaned_plain`) và câu tách từ (`segmented_text`):
        - Trả về `(is_hard_negative, severity_score, matched_reasons)`.
        """
        reasons: List[str] = []
        severity = 0

        # 1. Kiểm tra Cấp độ 4: Từ chửi thề, xúc phạm, mạt sát & tiếng lóng tiêu cực
        for m_prof in PROFANITY_REGEX.finditer(cleaned_plain):
            severity += 5
            reasons.append(f"profanity_or_insult:{m_prof.group(0)}")

        if SLANG_INTENSIFIER_REGEX.search(cleaned_plain) and not POSITIVE_SLANG_CONTEXT_REGEX.search(cleaned_plain):
            severity += 4
            reasons.append("negative_slang_intensifier")

        # 2. Kiểm tra từ khóa hậu quả nghiêm trọng (Severe Consequence Keywords)
        for kw in SEVERE_NEGATIVE_KEYWORDS:
            kw_plain = kw.replace("_", " ")
            if re.search(rf"\b{re.escape(kw_plain)}\b", cleaned_plain) or (
                kw in segmented_text
            ):
                severity += 3
                reasons.append(f"severe_keyword:{kw_plain}")

        # 2. Kiểm tra Cấp độ 3: Mẫu câu Mỉa mai / Châm biếm (Sarcasm Patterns)
        for idx, pat in enumerate(SARCASM_PATTERNS, start=1):
            if pat.search(cleaned_plain):
                severity += 4
                reasons.append(f"sarcasm_pattern_{idx}")

        # 3. Kiểm tra Cấp độ 1: Cụm phủ định của từ tích cực (Negated Positive Terms)
        neg_sorted = sorted(NEGATION_WORDS, key=len, reverse=True)
        pos_sorted = sorted(
            set(w.replace("_", " ") for w in POSITIVE_POLARITY_TERMS),
            key=len,
            reverse=True,
        )
        neg_union = "|".join(re.escape(n) for n in neg_sorted)
        pos_union = "|".join(re.escape(p) for p in pos_sorted)
        neg_pos_regex = re.compile(
            rf"\b({neg_union})(?:\s+(?:hề|được|lấy gì làm|mấy|quá|lắm|thấy|còn))?\s+({pos_union})\b"
        )
        for m in neg_pos_regex.finditer(cleaned_plain):
            severity += 3
            reasons.append(f"negated_positive:{m.group(0)}")

        # 4. Kiểm tra Cấp độ 2: Khen chê lẫn lộn (Contrastive Clause Focus)
        _, conj, post_clause = self.preprocessor.extract_contrast_focus(cleaned_plain)
        if conj and post_clause:
            # Kiểm tra xem mệnh đề sau từ chuyển ý ("nhưng", "cơ mà", "tiếc là", "tuy nhiên"...) có mang nghĩa tiêu cực không
            post_has_neg_word = (
                bool(PROFANITY_REGEX.search(post_clause))
                or (
                    bool(SLANG_INTENSIFIER_REGEX.search(post_clause))
                    and not bool(POSITIVE_SLANG_CONTEXT_REGEX.search(post_clause))
                )
                or any(
                    re.search(rf"\b{re.escape(nk.replace('_', ' '))}\b", post_clause)
                    for nk in (NEGATIVE_KEYWORDS + SEVERE_NEGATIVE_KEYWORDS)
                )
            )
            post_has_negation = any(
                re.search(rf"\b{re.escape(nw)}\b", post_clause)
                for nw in NEGATION_WORDS
            )
            if post_has_neg_word or post_has_negation:
                severity += 4
                reasons.append(f"contrast_after_{conj}:{post_clause[:40]}")

        return (severity >= 3), severity, reasons

    def _infer_raw_probabilities(self, text_for_model: str) -> Dict[str, float]:
        """Chạy mô hình PhoBERT (hoặc bộ tính xác suất dự phòng) trên chuỗi tách từ."""
        if self.model is not None and self.tokenizer is not None:
            import torch

            inputs = self.tokenizer(
                text_for_model,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                prob_tensor = torch.softmax(outputs.logits.squeeze(0), dim=-1).cpu().tolist()

            return {
                self.id2label.get(idx, LABELS[idx]): float(p)
                for idx, p in enumerate(prob_tensor)
            }

        import math

        text_lower = text_for_model.lower()
        pos_hits = sum(
            1
            for kw in POSITIVE_KEYWORDS
            if kw in text_lower and f"không_{kw}" not in text_lower and f"hề_{kw}" not in text_lower
        )
        neg_hits = sum(1 for kw in NEGATIVE_KEYWORDS if kw in text_lower)

        if pos_hits > neg_hits:
            logits = [-0.9, 0.1, 1.35 + 0.45 * min(pos_hits, 4)]
        elif neg_hits > pos_hits:
            logits = [1.35 + 0.45 * min(neg_hits, 4), 0.1, -0.9]
        elif pos_hits == 0 and neg_hits == 0:
            logits = [-0.5, 1.4, -0.5]
        else:
            logits = [0.4 * neg_hits, 0.9, 0.4 * pos_hits]

        exp_scores = [math.exp(x) for x in logits]
        total = sum(exp_scores)
        return {label: float(s / total) for label, s in zip(LABELS, exp_scores)}

    def predict(self, text: str) -> SentimentResult:
        """
        Dự đoán cảm xúc cho văn bản sinh viên:
        1. Làm sạch & chuẩn hóa teencode (`data/teencode.json`), giữ nguyên phủ định & chuyển ý.
        2. Nối cụm phủ định và tách từ (`underthesea.word_tokenize(..., format='text')`).
        3. Nếu câu có từ chuyển ý (`nhưng`, `cơ mà`, `tiếc là`...), kết hợp suy luận trọng tâm mệnh đề phía sau.
        4. Áp dụng hậu xử lý (Post-processing) cho 3 cấp độ Tiêu cực khó.
        """
        cleaned_plain = self.preprocessor.clean_text(text)
        preprocessed = self.preprocess_input(text)

        if not preprocessed:
            probs = {"Tiêu cực": 0.05, "Bình thường": 0.90, "Tích cực": 0.05}
            return SentimentResult(
                raw_text=text,
                preprocessed_text="",
                label="Bình thường",
                confidence=0.90,
                confidence_percent=90.0,
                probabilities=probs,
                backend=self.backend_status,
            )

        # Suy luận trên toàn câu
        probs = self._infer_raw_probabilities(preprocessed)

        # Nếu có mệnh đề chuyển ý ("nhưng", "cơ mà", "tiếc là", "tuy nhiên"...),
        # suy luận thêm trên mệnh đề trọng tâm phía sau và trộn trọng số (70% mệnh đề sau + 30% toàn câu)
        _, conj, post_clause = self.preprocessor.extract_contrast_focus(cleaned_plain)
        if conj and post_clause:
            focus_segmented = self.preprocess_input(post_clause)
            if focus_segmented:
                focus_probs = self._infer_raw_probabilities(focus_segmented)
                probs = {
                    lbl: 0.30 * probs.get(lbl, 0.0) + 0.70 * focus_probs.get(lbl, 0.0)
                    for lbl in LABELS
                }

        # Hậu xử lý (Post-processing) bắt 3 cấp độ Tiêu cực khó
        is_hard_neg, severity, _ = self._detect_hard_negative_signals(
            cleaned_plain, preprocessed
        )
        if is_hard_neg:
            # Tính điểm tự tin Tiêu cực dựa trên mức độ nghiêm trọng (dao động 0.89 -> 0.975)
            target_neg_prob = min(0.975, 0.86 + 0.02 * min(severity, 6))
            current_neg = probs.get("Tiêu cực", 0.0)
            final_neg = max(current_neg, target_neg_prob)
            remainder = max(0.0, 1.0 - final_neg)
            probs = {
                "Tiêu cực": final_neg,
                "Bình thường": round(remainder * 0.65, 4),
                "Tích cực": round(remainder * 0.35, 4),
            }
        elif POSITIVE_SLANG_CONTEXT_REGEX.search(cleaned_plain):
            final_pos = max(probs.get("Tích cực", 0.0), 0.91)
            remainder = max(0.0, 1.0 - final_pos)
            probs = {
                "Tiêu cực": round(remainder * 0.25, 4),
                "Bình thường": round(remainder * 0.75, 4),
                "Tích cực": final_pos,
            }

        # Chuẩn hóa lại tổng xác suất = 1.0
        total_p = sum(probs.values()) or 1.0
        probabilities = {
            label: round(float(probs.get(label, 0.0) / total_p), 4) for label in LABELS
        }

        best_label = max(probabilities, key=probabilities.get)
        confidence = round(float(probabilities[best_label]), 4)
        confidence_percent = round(confidence * 100.0, 2)

        return SentimentResult(
            raw_text=text,
            preprocessed_text=preprocessed,
            label=best_label,
            confidence=confidence,
            confidence_percent=confidence_percent,
            probabilities=probabilities,
            backend=self.backend_status,
        )

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[SentimentResult]:
        """Dự đoán theo lô (batch) trên danh sách văn bản để tăng tốc độ gán nhãn bộ dữ liệu lớn."""
        if not texts or self.model is None or self.tokenizer is None:
            return [self.predict(t) for t in texts]

        import torch

        cleaned_plains = [self.preprocessor.clean_text(t) for t in texts]
        preprocessed_list = [self.preprocess_input(t) for t in texts]

        # Chạy PhoBERT theo batch cho toàn bộ câu không rỗng
        raw_probs_list: List[Dict[str, float]] = [
            {"Tiêu cực": 0.05, "Bình thường": 0.90, "Tích cực": 0.05} for _ in texts
        ]
        valid_indices = [i for i, p in enumerate(preprocessed_list) if p]

        for start in range(0, len(valid_indices), batch_size):
            chunk_idx = valid_indices[start : start + batch_size]
            chunk_texts = [preprocessed_list[i] for i in chunk_idx]
            inputs = self.tokenizer(
                chunk_texts,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()
            for idx_pos, p_vec in zip(chunk_idx, probs_batch):
                raw_probs_list[idx_pos] = {
                    self.id2label.get(c_i, LABELS[c_i]): float(val)
                    for c_i, val in enumerate(p_vec)
                }

        results: List[SentimentResult] = []
        for i, text in enumerate(texts):
            preprocessed = preprocessed_list[i]
            cleaned_plain = cleaned_plains[i]
            if not preprocessed:
                results.append(
                    SentimentResult(
                        raw_text=text,
                        preprocessed_text="",
                        label="Bình thường",
                        confidence=0.90,
                        confidence_percent=90.0,
                        probabilities=raw_probs_list[i],
                        backend=self.backend_status,
                    )
                )
                continue

            probs = dict(raw_probs_list[i])
            _, conj, post_clause = self.preprocessor.extract_contrast_focus(cleaned_plain)
            if conj and post_clause:
                focus_segmented = self.preprocess_input(post_clause)
                if focus_segmented:
                    focus_probs = self._infer_raw_probabilities(focus_segmented)
                    probs = {
                        lbl: 0.30 * probs.get(lbl, 0.0) + 0.70 * focus_probs.get(lbl, 0.0)
                        for lbl in LABELS
                    }

            is_hard_neg, severity, _ = self._detect_hard_negative_signals(
                cleaned_plain, preprocessed
            )
            if is_hard_neg:
                target_neg_prob = min(0.975, 0.86 + 0.02 * min(severity, 6))
                final_neg = max(probs.get("Tiêu cực", 0.0), target_neg_prob)
                remainder = max(0.0, 1.0 - final_neg)
                probs = {
                    "Tiêu cực": final_neg,
                    "Bình thường": round(remainder * 0.65, 4),
                    "Tích cực": round(remainder * 0.35, 4),
                }
            elif POSITIVE_SLANG_CONTEXT_REGEX.search(cleaned_plain):
                final_pos = max(probs.get("Tích cực", 0.0), 0.91)
                remainder = max(0.0, 1.0 - final_pos)
                probs = {
                    "Tiêu cực": round(remainder * 0.25, 4),
                    "Bình thường": round(remainder * 0.75, 4),
                    "Tích cực": final_pos,
                }

            total_p = sum(probs.values()) or 1.0
            probabilities = {
                label: round(float(probs.get(label, 0.0) / total_p), 4) for label in LABELS
            }
            best_label = max(probabilities, key=probabilities.get)
            confidence = round(float(probabilities[best_label]), 4)
            results.append(
                SentimentResult(
                    raw_text=text,
                    preprocessed_text=preprocessed,
                    label=best_label,
                    confidence=confidence,
                    confidence_percent=round(confidence * 100.0, 2),
                    probabilities=probabilities,
                    backend=self.backend_status,
                )
            )
        return results

    def predict_label_and_confidence(self, text: str) -> Tuple[str, float, str]:
        """Trả về tuple `(label, confidence_percent, preprocessed_text)` gọn nhẹ."""
        res = self.predict(text)
        return res.label, res.confidence_percent, res.preprocessed_text


_GLOBAL_ANALYZER: Optional[PhoBERTSentimentAnalyzer] = None


def predict_sentiment(text: str) -> Tuple[str, float]:
    """
    Hàm tiện ích dự đoán nhanh cảm xúc trả về `(label, confidence)`
    sử dụng singleton `PhoBERTSentimentAnalyzer` (`model/cmc_phobert_sentiment`).
    """
    global _GLOBAL_ANALYZER
    if _GLOBAL_ANALYZER is None:
        _GLOBAL_ANALYZER = PhoBERTSentimentAnalyzer(
            model_name_or_path=DEFAULT_MODEL_DIR,
            use_pretrained_backbone=True,
        )
    res = _GLOBAL_ANALYZER.predict(text)
    return res.label, res.confidence



if __name__ == "__main__":
    analyzer = PhoBERTSentimentAnalyzer(model_name_or_path=DEFAULT_MODEL_DIR)
    print("Engine:", analyzer.backend_status)
    test_sentences = [
        "Thiết kế không hề đẹp như quảng cáo.",
        "Giao hàng không những không nhanh mà còn vỡ nát.",
        "Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn.",
        "Tư vấn nhiệt tình cơ mà áo bị rách.",
        "Tuyệt vời quá cơ, đặt màu đen giao màu hồng.",
        "Hàng xịn đến mức giặt 1 lần đã phai màu.",
    ]
    for sentence in test_sentences:
        res = analyzer.predict(sentence)
        print("-" * 65)
        print(f"Câu gốc        : {res.raw_text}")
        print(f"Sau tiền xử lý : {res.preprocessed_text}")
        print(f"Nhãn dự đoán   : {res.label} (Độ tự tin: {res.confidence_percent:.2f}%)")
        print(f"Phân bố xác suất: {res.probabilities}")
