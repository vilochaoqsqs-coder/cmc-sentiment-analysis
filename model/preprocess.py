"""
Module tiền xử lý văn bản tiếng Việt và ẩn danh thông tin cá nhân (PII) thống nhất
cho toàn bộ pipeline (làm sạch dữ liệu, cào hàng ngày và suy luận trên Web):
1. Ẩn danh PII: số điện thoại -> `[PHONE]`, email -> `[EMAIL]`, mã sinh viên -> `[MSSV]`, băm SHA-256 cho ID.
2. Chuẩn hóa bảng mã Unicode (NFC), loại bỏ URL và ký tự kéo dài bất thường.
3. Chuẩn hóa teencode/từ viết tắt sinh viên qua Regex ranh giới từ (`data/teencode.json`),
   bắt được cả từ ghép nhiều âm tiết (VD: `điều hoà` -> `điều hòa`) và giữ nguyên từ phủ định/chuyển ý.
4. Nối cụm phủ định + từ tích cực (VD: `không_hề_đẹp`, `không_nhanh`) và tách trọng tâm mệnh đề chuyển ý.
5. Tách từ tiếng Việt bằng `underthesea.word_tokenize(..., format='text')` cho PhoBERT.
"""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from underthesea import word_tokenize
except ImportError:
    word_tokenize = None

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEENCODE_PATH = BASE_DIR / "data" / "dictionaries" / "teencode.json"

# Regex nhận diện thông tin định danh cá nhân (PII)
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Số điện thoại Việt Nam (03x, 05x, 07x, 08x, 09x, +84... có thể ngăn cách bởi dấu chấm/gạch/khoảng trắng)
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)"
)
# Mã số sinh viên trường Đại học CMC / các khối ngành (VD: BIT250128, BGD250058, BBA240012...)
MSSV_REGEX = re.compile(
    r"\b(?:bit|bgd|bba|bkr|bjp|bmc|bcs|bsw|ait|bec|bds|bfi)\d{5,8}\b",
    flags=re.IGNORECASE,
)
DUP_CMC_REGEX = re.compile(r"(?:\bđại\s+học\s+){2,}cmc\b", flags=re.IGNORECASE)

NEGATION_WORDS: List[str] = [
    "không những không",
    "không bao giờ",
    "chưa bao giờ",
    "chẳng bao giờ",
    "không hề",
    "chẳng hề",
    "chưa hề",
    "chả hề",
    "đâu có",
    "không",
    "chẳng",
    "chả",
    "chưa",
    "đếch",
    "khỏi",
]

CONTRAST_CONJUNCTIONS: List[str] = [
    "nhưng mà",
    "nhưng",
    "cơ mà",
    "tiếc là",
    "chỉ tiếc là",
    "chỉ tiếc",
    "tuy nhiên",
    "có điều là",
    "có điều",
    "thế mà",
    "vậy mà",
    "ngặt nỗi",
    "mà lại",
    "bù lại",
    "song",
]

POSITIVE_POLARITY_TERMS: List[str] = [
    "đẹp", "nhanh", "tốt", "ổn", "ngon", "xịn", "mượt", "rẻ", "bền",
    "nhiệt tình", "nhiệt_tình", "hài lòng", "hài_lòng", "thích", "ưng",
    "ưng ý", "ưng_ý", "đáng tiền", "đáng", "chất lượng", "chất_lượng",
    "hiệu quả", "hiệu_quả", "dễ hiểu", "dễ_hiểu", "tiện", "tiện lợi",
    "sạch", "sạch sẽ", "sạch_sẽ", "mát", "êm", "chuẩn", "đúng hẹn",
    "thân thiện", "thân_thiện", "tận tâm", "tận_tâm", "kỹ", "cẩn thận",
    "hợp lý", "hợp_lý", "rõ ràng", "rõ_ràng", "công bằng",
    "minh bạch", "thoải mái", "thoải_mái", "yên tĩnh", "yên_tĩnh",
]


def anonymize_pii(text: str) -> str:
    """Ẩn danh email, số điện thoại, MSSV và sửa lỗi lặp cụm 'đại học đại học cmc'."""
    if not text:
        return ""
    res = unicodedata.normalize("NFC", str(text))
    res = EMAIL_REGEX.sub("[EMAIL]", res)
    res = PHONE_REGEX.sub("[PHONE]", res)
    res = MSSV_REGEX.sub("[MSSV]", res)
    res = DUP_CMC_REGEX.sub("Đại học CMC", res)
    return re.sub(r"\s+", " ", res).strip()


def hash_record_id(raw_id: str, prefix: str = "rec") -> str:
    """Băm một chiều SHA-256 cho ID bài viết/bình luận để bảo vệ danh tính người đăng."""
    clean_raw = str(raw_id or "").strip()
    if not clean_raw:
        return ""
    # Nếu đã được băm trước đó theo chuẩn prefix_<12-hex> thì giữ nguyên
    if re.fullmatch(r"(?:post|cmt|rec|hn)_[0-9a-f]{12}", clean_raw):
        return clean_raw
    digest = hashlib.sha256(f"cmc_salt::{clean_raw}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


class VietnameseTextPreprocessor:
    """Bộ tiền xử lý văn bản tiếng Việt thống nhất cho cả làm sạch dữ liệu và suy luận PhoBERT."""

    PROTECTED_WORDS = {"không", "chẳng", "chả", "chưa", "nhưng", "tuy", "nhiên", "tiếc"}

    def __init__(self, teencode_path: Optional[Path] = None) -> None:
        self.teencode_path = teencode_path or DEFAULT_TEENCODE_PATH
        self.teencode_dict: Dict[str, str] = self._load_teencode(self.teencode_path)
        self._teencode_regex: Optional[re.Pattern] = self._compile_teencode_regex(self.teencode_dict)

    @classmethod
    def _load_teencode(cls, path: Path) -> Dict[str, str]:
        if path.exists():
            with open(path, mode="r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    str(k).strip().lower(): str(v).strip().lower()
                    for k, v in data.items()
                    if str(k).strip() and str(k).strip().lower() not in cls.PROTECTED_WORDS
                }
        return {}

    @staticmethod
    def _compile_teencode_regex(teencode_dict: Dict[str, str]) -> Optional[re.Pattern]:
        if not teencode_dict:
            return None
        sorted_keys = sorted(teencode_dict.keys(), key=len, reverse=True)
        return re.compile(
            r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted_keys) + r")(?!\w)",
            flags=re.IGNORECASE,
        )

    def normalize_teencode(self, text: str) -> str:
        """
        Thay thế teencode/từ viết tắt theo ranh giới từ (hỗ trợ cả cụm nhiều âm tiết như 'điều hoà').
        Tuyệt đối bảo toàn từ phủ định và từ chuyển ý.
        """
        if not text or self._teencode_regex is None:
            return text

        def _replace(match: re.Match) -> str:
            word = match.group(0)
            lower = word.lower()
            if lower in self.PROTECTED_WORDS:
                return word
            return self.teencode_dict.get(lower, word)

        replaced = self._teencode_regex.sub(_replace, text)
        replaced = DUP_CMC_REGEX.sub("đại học cmc", replaced)
        return re.sub(r"\s+", " ", replaced).strip()

    def clean_display_content(self, text: str) -> str:
        """
        Chuẩn hóa nội dung bài đăng/bình luận để lưu vào cột `content` của CSV:
        ẩn danh PII, xóa URL rác, chuẩn hóa khoảng trắng và giải mã teencode.
        """
        if not text:
            return ""
        res = anonymize_pii(text)
        res = URL_REGEX.sub(" ", res)
        res = self.normalize_teencode(res)
        return re.sub(r"\s+", " ", res).strip()

    @staticmethod
    def _normalize_obfuscated_profanity(text: str) -> str:
        """Giải mã các kiểu viết lách dấu sao/dấu chấm hoặc kéo dài âm của từ chửi thề tiếng Việt."""
        rules = [
            (r"\b[đd][\*\.\-_]+o\b", "đéo"),
            (r"\b[đd][\*\.\-_]+t\b", "địt"),
            (r"\bl[\*\.\-_]+n\b", "lồn"),
            (r"\bc[\*\.\-_]+c\b", "cặc"),
            (r"\b[đd][\*\.\-_]+m+\b", "đm"),
            (r"\bv[\*\.\-_]+l+\b", "vl"),
            (r"\bv[\*\.\-_]*c[\*\.\-_]*l+\b", "vcl"),
            (r"\bng+u+\b", "ngu"),
            (r"\bdố+t+\b", "dốt"),
            (r"\bv+l{2,}\b", "vl"),
            (r"\bvcl+\b", "vcl"),
            (r"\bvkl+\b", "vkl"),
            (r"\bđéo+\b", "đéo"),
        ]
        res = text
        for pat, rep in rules:
            res = re.sub(pat, rep, res)
        return res

    def clean_text(self, text: str) -> str:
        """Làm sạch văn bản thô để đưa vào bộ phân tích mô hình (chữ thường, loại bỏ ký tự nhiễu & PII)."""
        if not text:
            return ""
        text = anonymize_pii(text)
        text = URL_REGEX.sub(" ", text)
        text = text.lower().strip()
        text = self._normalize_obfuscated_profanity(text)
        # Giảm các ký tự kéo dài liên tiếp (vd: "quáaaaa" -> "quá")
        text = re.sub(
            r"([a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ])\1{2,}",
            r"\1",
            text,
        )
        text = self._normalize_obfuscated_profanity(text)
        # Xóa các placeholder PII để không gây nhiễu token của PhoBERT
        text = re.sub(r"\[(phone|email|mssv)\]", " ", text)
        text = re.sub(
            r"[^0-9a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\s]",
            " ",
            text,
        )
        text = re.sub(r"\s+", " ", text).strip()
        text = self.normalize_teencode(text)
        return re.sub(r"\s+", " ", text).strip()

    def bind_negation_phrases(self, cleaned_text: str) -> str:
        """Nối cụm phủ định đi kèm từ tích cực thành một token ghép bằng dấu gạch dưới `_`."""
        if not cleaned_text:
            return ""

        neg_sorted = sorted(NEGATION_WORDS, key=len, reverse=True)
        pos_sorted = sorted(set(w.replace("_", " ") for w in POSITIVE_POLARITY_TERMS), key=len, reverse=True)

        neg_pattern = "|".join(re.escape(n) for n in neg_sorted)
        pos_pattern = "|".join(re.escape(p) for p in pos_sorted)

        pattern = re.compile(
            rf"\b({neg_pattern})(?:\s+(hề|được|lấy gì làm|mấy|quá|lắm|thấy|còn))?\s+({pos_pattern})\b"
        )

        def _replacer(match: re.Match) -> str:
            return re.sub(r"\s+", "_", match.group(0).strip())

        return pattern.sub(_replacer, cleaned_text)

    def extract_contrast_focus(self, cleaned_text: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Tách câu theo từ chuyển ý (`nhưng`, `cơ mà`, `tiếc là`, `tuy nhiên`...)."""
        if not cleaned_text:
            return "", None, None

        conj_sorted = sorted(CONTRAST_CONJUNCTIONS, key=len, reverse=True)
        for conj in conj_sorted:
            pattern = re.compile(rf"\b{re.escape(conj)}\b")
            match = pattern.search(cleaned_text)
            if match:
                post_clause = cleaned_text[match.end():].strip()
                if len(post_clause.split()) >= 2:
                    return cleaned_text, conj, post_clause
        return cleaned_text, None, None

    def segment_words(self, text: str) -> str:
        """Tách từ tiếng Việt bằng underthesea."""
        if not text:
            return ""
        if word_tokenize is not None:
            return word_tokenize(text, format="text")
        return text

    def preprocess(self, text: str, segment: bool = True, bind_negations: bool = True) -> str:
        """Thực hiện toàn bộ pipeline tiền xử lý văn bản đầu vào cho PhoBERT."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
        if bind_negations:
            cleaned = self.bind_negation_phrases(cleaned)
        if segment:
            segmented = self.segment_words(cleaned)
            if bind_negations:
                segmented = self.bind_negation_phrases(segmented)
            return segmented
        return cleaned
