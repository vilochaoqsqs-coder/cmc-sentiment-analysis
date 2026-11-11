"""
Module tiền xử lý văn bản tiếng Việt chuyên sâu cho bài toán phân tích quan điểm:
1. Chuẩn hóa bảng mã Unicode (NFC) và chữ thường.
2. Loại bỏ URL, email, ký tự lặp bất thường.
3. Chuẩn hóa teencode/từ viết tắt sinh viên từ file `data/teencode.json`.
4. Tuyệt đối GIỮ NGUYÊN các từ phủ định (`không`, `chẳng`, `chả`, `chưa`...)
   và từ chuyển ý (`nhưng`, `cơ mà`, `tiếc là`, `tuy nhiên`...).
5. Nối cụm phủ định + từ tích cực (VD: `không_hề_đẹp`, `không_nhanh`) và
   hỗ trợ tách trọng tâm mệnh đề đứng sau từ chuyển ý.
6. Tách từ tiếng Việt (word segmentation) bằng `underthesea` để đưa vào PhoBERT.
"""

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
DEFAULT_TEENCODE_PATH = BASE_DIR / "data" / "teencode.json"

# Danh sách từ phủ định và từ chuyển ý tuyệt đối KHÔNG được xóa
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

# Các từ mang sắc thái tích cực khi bị phủ định sẽ đảo chiều thành Tiêu cực
POSITIVE_POLARITY_TERMS: List[str] = [
    "đẹp", "nhanh", "tốt", "ổn", "ngon", "xịn", "mượt", "rẻ", "bền",
    "nhiệt tình", "nhiệt_tình", "hài lòng", "hài_lòng", "thích", "ưng",
    "ưng ý", "ưng_ý", "đáng tiền", "đáng", "chất lượng", "chất_lượng",
    "hiệu quả", "hiệu_quả", "dễ hiểu", "dễ_hiểu", "tiện", "tiện lợi",
    "sạch", "sạch sẽ", "sạch_sẽ", "mát", "êm", "chuẩn", "đúng hẹn",
    "thân thiện", "thân_thiện", "tận tâm", "tận_tâm", "kỹ", "cẩn thận",
    "hợp lý", "hợp_lý", "rõ ràng", "rõ_ràng", "공 bằng", "công bằng",
    "minh bạch", "thoải mái", "thoải_mái", "yên tĩnh", "yên_tĩnh",
]


class VietnameseTextPreprocessor:
    """Bộ tiền xử lý văn bản tiếng Việt tích hợp Teencode, Xử lý Phủ định/Chuyển ý và Underthesea."""

    def __init__(self, teencode_path: Optional[Path] = None) -> None:
        self.teencode_path = teencode_path or DEFAULT_TEENCODE_PATH
        self.teencode_dict: Dict[str, str] = self._load_teencode(self.teencode_path)

    @staticmethod
    def _load_teencode(path: Path) -> Dict[str, str]:
        if path.exists():
            with open(path, mode="r", encoding="utf-8") as f:
                data = json.load(f)
                return {str(k).strip().lower(): str(v).strip().lower() for k, v in data.items()}
        return {}

    def normalize_teencode(self, text: str) -> str:
        """
        Thay thế các từ teencode/viết tắt bằng từ tiếng Việt chuẩn.
        Đảm bảo giữ nguyên 100% các từ phủ định và từ chuyển ý.
        """
        tokens = text.split()
        protected = {"không", "chẳng", "chả", "chưa", "nhưng", "tuy", "nhiên", "tiếc"}
        normalized_tokens = [
            tok if tok in protected else self.teencode_dict.get(tok, tok)
            for tok in tokens
        ]
        return " ".join(normalized_tokens)

    def clean_text(self, text: str) -> str:
        """Làm sạch văn bản thô và chuẩn hóa teencode (giữ nguyên từ phủ định & chuyển ý)."""
        if not text:
            return ""
        # 1. Chuẩn hóa Unicode dựng sẵn (NFC) và chuyển về chữ thường
        text = unicodedata.normalize("NFC", str(text)).lower().strip()
        # 2. Xóa đường dẫn URL và email
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"\S+@\S+", " ", text)
        # 3. Giảm các ký tự kéo dài liên tiếp (vd: "quáaaaa" -> "quá")
        text = re.sub(
            r"([a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ])\1{2,}",
            r"\1",
            text,
        )
        # 4. Giữ lại chữ cái, chữ số và khoảng trắng
        text = re.sub(
            r"[^0-9a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\s]",
            " ",
            text,
        )
        text = re.sub(r"\s+", " ", text).strip()
        # 5. Chuẩn hóa teencode
        text = self.normalize_teencode(text)
        return re.sub(r"\s+", " ", text).strip()

    def bind_negation_phrases(self, cleaned_text: str) -> str:
        """
        Nối các cụm phủ định đi kèm từ tích cực thành một token ghép bằng dấu gạch dưới `_`
        (Ví dụ: 'không hề đẹp' -> 'không_hề_đẹp', 'không những không nhanh' -> 'không_những_không_nhanh')
        để PhoBERT và bộ suy luận không bị đánh lừa bởi từ tích cực đơn lẻ.
        """
        if not cleaned_text:
            return ""

        result = cleaned_text
        # Sắp xếp cụm phủ định và từ tích cực theo độ dài giảm dần để ưu tiên cụm dài trước
        neg_sorted = sorted(NEGATION_WORDS, key=len, reverse=True)
        pos_sorted = sorted(set(w.replace("_", " ") for w in POSITIVE_POLARITY_TERMS), key=len, reverse=True)

        neg_pattern = "|".join(re.escape(n) for n in neg_sorted)
        pos_pattern = "|".join(re.escape(p) for p in pos_sorted)

        # Cho phép có tối đa 1 phó từ đệm ở giữa (vd: "không lấy gì làm đẹp", "chẳng mấy nhanh", "không được tốt")
        pattern = re.compile(
            rf"\b({neg_pattern})(?:\s+(hề|được|lấy gì làm|mấy|quá|lắm|thấy|còn))?\s+({pos_pattern})\b"
        )

        def _replacer(match: re.Match) -> str:
            full_phrase = match.group(0).strip()
            return re.sub(r"\s+", "_", full_phrase)

        return pattern.sub(_replacer, result)

    def extract_contrast_focus(self, cleaned_text: str) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Tách câu theo từ chuyển ý (`nhưng`, `cơ mà`, `tiếc là`, `tuy nhiên`...).
        Trả về tuple: `(full_text, conjunction_used, post_contrast_clause)`.
        Mệnh đề đứng sau từ chuyển ý (`post_contrast_clause`) là trọng tâm cảm xúc của câu.
        """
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
        """Tách từ tiếng Việt bằng underthesea (ví dụ: 'sinh viên' -> 'sinh_viên')."""
        if not text:
            return ""
        if word_tokenize is not None:
            return word_tokenize(text, format="text")
        return text

    def preprocess(self, text: str, segment: bool = True, bind_negations: bool = True) -> str:
        """
        Thực hiện toàn bộ pipeline tiền xử lý văn bản đầu vào cho PhoBERT:
        1. Làm sạch & chuẩn hóa teencode (giữ nguyên từ phủ định và chuyển ý).
        2. Tách từ tiếng Việt bằng `underthesea.word_tokenize(..., format='text')`.
        3. Nối cụm phủ định với từ tích cực (nếu `bind_negations=True`).
        """
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
        if bind_negations:
            cleaned = self.bind_negation_phrases(cleaned)
        if segment:
            segmented = self.segment_words(cleaned)
            # Đảm bảo các cụm phủ định vẫn được nối liền sau khi qua underthesea
            if bind_negations:
                segmented = self.bind_negation_phrases(segmented)
            return segmented
        return cleaned


if __name__ == "__main__":
    preprocessor = VietnameseTextPreprocessor()
    samples = [
        "Thiết kế nhìn trên ảnh thì lung linh mà bên ngoài không hề đẹp chút nào",
        "Giao hàng không những không nhanh mà còn vỡ nát hết hộp",
        "Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn",
        "Tư vấn nhiệt tình cơ mà áo bị rách một đường dài",
    ]
    for s in samples:
        full, conj, focus = preprocessor.extract_contrast_focus(preprocessor.clean_text(s))
        print("Câu gốc        :", s)
        print("Sau preprocess :", preprocessor.preprocess(s))
        if conj:
            print(f"Trọng tâm sau '{conj}': {focus}")
        print("-" * 60)
