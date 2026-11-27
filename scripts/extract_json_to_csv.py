"""
Script đọc các file `dataset_*.json` trong thư mục `data/raw/`, kết hợp dữ liệu mới cào từ Group,
thực hiện:
1. Loại bỏ các bài đăng PR/thông báo chính thức từ Fanpage nhà trường (`TruongDaiHocCMC`, `ctsv.cmcuni`),
   chỉ giữ lại thảo luận của sinh viên (bài đăng trên Group SV + toàn bộ bình luận của SV).
2. Băm ẩn danh ID (`hash_record_id`) và che thông tin cá nhân PII (`[PHONE]`, `[EMAIL]`, `[MSSV]`).
3. Chuẩn hóa teencode đồng bộ qua `VietnameseTextPreprocessor` (`model/preprocess.py`).
4. Xuất ra `data/processed/cmc_dataset_clean.csv`.

Cách chạy:
    python scripts/extract_json_to_csv.py
"""

import csv
import json
import re
from pathlib import Path
import sys
from typing import Any, Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.preprocess import VietnameseTextPreprocessor, hash_record_id

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TEENCODE_PATH = DATA_DIR / "dictionaries" / "teencode.json"
OUTPUT_CSV_PATH = DATA_DIR / "processed" / "cmc_dataset_clean.csv"
EXISTING_LABELED_PATH = DATA_DIR / "processed" / "cmc_dataset_labeled.csv"

OFFICIAL_FANPAGES = {"truongdaihoccmc", "ctsv.cmcuni", "trường đại học cmc"}


def load_teencode_normalizer(teencode_path: Path = TEENCODE_PATH):
    """Hàm tương thích ngược trả về hàm chuẩn hóa nội dung hiển thị đồng bộ với `model/preprocess.py`."""
    preprocessor = VietnameseTextPreprocessor(teencode_path=teencode_path)
    return preprocessor.clean_display_content


def clean_whitespace(text: Any) -> str:
    """Chuẩn hóa khoảng trắng và xuống dòng thành chuỗi gọn gàng."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def is_valid_text(text: str, min_words: int = 3) -> bool:
    """Kiểm tra văn bản không trống và có ít nhất `min_words` từ."""
    if not text:
        return False
    return len(text.split()) >= min_words


def parse_likes(val: Any) -> int:
    """Chuyển đổi giá trị likes sang số nguyên an toàn."""
    if val is None:
        return 0
    try:
        return int(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return 0


def is_official_fanpage_post(post: Dict[str, Any]) -> bool:
    """Kiểm tra xem bài đăng có phải bài truyền thông chính thức từ Fanpage nhà trường hay không."""
    page_name = str(post.get("pageName") or "").strip().lower()
    if page_name in OFFICIAL_FANPAGES:
        return True
    fb_url = str(post.get("facebookUrl") or post.get("url") or "").lower()
    if "truongdaihoccmc" in fb_url or "ctsv.cmcuni" in fb_url:
        return True
    user = post.get("user")
    if isinstance(user, dict):
        u_name = str(user.get("name") or "").strip().lower()
        if u_name in OFFICIAL_FANPAGES:
            return True
    return False


def extract_comments_from_post(post: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Lấy toàn bộ bình luận và phản hồi lồng nhau từ bài đăng."""
    raw_comments: List[Dict[str, Any]] = []
    for key in ("comments", "topComments"):
        items = post.get(key)
        if isinstance(items, list):
            raw_comments.extend(items)

    shared = post.get("sharedPost")
    if isinstance(shared, dict):
        for key in ("comments", "topComments"):
            items = shared.get(key)
            if isinstance(items, list):
                raw_comments.extend(items)

    all_comments: List[Dict[str, Any]] = []
    queue = list(raw_comments)
    while queue:
        c = queue.pop(0)
        if not isinstance(c, dict):
            continue
        all_comments.append(c)
        for reply_key in ("comments", "replies", "topComments"):
            replies = c.get(reply_key)
            if isinstance(replies, list):
                queue.extend(replies)

    return all_comments


def main() -> None:
    preprocessor = VietnameseTextPreprocessor(teencode_path=TEENCODE_PATH)
    rows: List[Dict[str, Any]] = []
    seen_contents: Set[str] = set()
    skipped_fanpage_posts = 0

    # 1. Giữ lại các bài mới cào từ Group qua `daily_pipeline.py` (vd: từ 2026-11-09 trở đi) nếu có
    if EXISTING_LABELED_PATH.exists():
        with open(EXISTING_LABELED_PATH, mode="r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rid = str(r.get("id") or "")
                rtime = str(r.get("time") or "")
                if rid.startswith("hard_neg_") or rid.startswith("hn_"):
                    continue
                if rtime >= "2026-11-09":
                    raw_c = clean_whitespace(r.get("content") or "")
                    # Sửa lại lỗi cũ 'không bình thường' -> 'không biết' nếu có
                    raw_c = re.sub(r"\bkhông bình thường\b", "không biết", raw_c, flags=re.IGNORECASE)
                    cleaned_c = preprocessor.clean_display_content(raw_c)
                    key = cleaned_c.lower()
                    if is_valid_text(cleaned_c, min_words=2) and key not in seen_contents:
                        seen_contents.add(key)
                        rtype = r.get("type") if r.get("type") in ("post", "comment") else "post"
                        prefix = "post" if rtype == "post" else "cmt"
                        rows.append(
                            {
                                "id": hash_record_id(rid or cleaned_c, prefix=prefix),
                                "type": rtype,
                                "time": rtime,
                                "content": cleaned_c,
                                "likes": parse_likes(r.get("likes", 0)),
                                "label": "",
                            }
                        )

    # 2. Đọc từ các file JSON thô trong data/raw/ (nếu tồn tại trên máy local)
    json_files = sorted(RAW_DATA_DIR.glob("dataset_*.json"))
    for json_path in json_files:
        with open(json_path, mode="r", encoding="utf-8") as f:
            posts_data = json.load(f)

        for post_idx, post in enumerate(posts_data, start=1):
            if not isinstance(post, dict):
                continue

            # Bỏ qua bài viết PR từ Fanpage nhà trường, chỉ giữ bài viết trên Group sinh viên
            if is_official_fanpage_post(post):
                skipped_fanpage_posts += 1
            else:
                post_content = clean_whitespace(post.get("text") or post.get("message") or "")
                shared = post.get("sharedPost")
                if isinstance(shared, dict) and not is_official_fanpage_post(shared):
                    shared_text = clean_whitespace(shared.get("text") or shared.get("message") or "")
                    if shared_text and shared_text not in post_content:
                        post_content = f"{post_content} {shared_text}".strip() if post_content else shared_text

                cleaned_post = preprocessor.clean_display_content(post_content)
                post_key = cleaned_post.lower()

                if is_valid_text(cleaned_post, min_words=3) and post_key not in seen_contents:
                    seen_contents.add(post_key)
                    raw_pid = str(
                        post.get("legacyId")
                        or post.get("postId")
                        or post.get("id")
                        or f"{json_path.stem}_{post_idx}"
                    )
                    rows.append(
                        {
                            "id": hash_record_id(raw_pid, prefix="post"),
                            "type": "post",
                            "time": str(post.get("time") or post.get("date") or ""),
                            "content": cleaned_post,
                            "likes": parse_likes(
                                post.get("likesCount", post.get("likes", post.get("reactionLikeCount", 0)))
                            ),
                            "label": "",
                        }
                    )

            # Trích xuất bình luận của sinh viên
            for c_idx, comment in enumerate(extract_comments_from_post(post), start=1):
                # Bỏ qua bình luận phản hồi từ chính tài khoản Fanpage admin
                c_author = comment.get("user") or {}
                if isinstance(c_author, dict) and str(c_author.get("name") or "").strip().lower() in OFFICIAL_FANPAGES:
                    continue

                c_raw = clean_whitespace(comment.get("text") or comment.get("message") or "")
                cleaned_comment = preprocessor.clean_display_content(c_raw)
                c_key = cleaned_comment.lower()

                if is_valid_text(cleaned_comment, min_words=3) and c_key not in seen_contents:
                    seen_contents.add(c_key)
                    raw_cid = str(
                        comment.get("commentId")
                        or comment.get("id")
                        or f"{json_path.stem}_{post_idx}_{c_idx}"
                    )
                    rows.append(
                        {
                            "id": hash_record_id(raw_cid, prefix="cmt"),
                            "type": "comment",
                            "time": str(comment.get("date") or comment.get("time") or post.get("time") or ""),
                            "content": cleaned_comment,
                            "likes": parse_likes(
                                comment.get("likesCount", comment.get("likes", comment.get("reactionLikeCount", 0)))
                            ),
                            "label": "",
                        }
                    )

    fieldnames = ["id", "type", "time", "content", "likes", "label"]
    with open(OUTPUT_CSV_PATH, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    post_cnt = sum(1 for r in rows if r["type"] == "post")
    cmt_cnt = sum(1 for r in rows if r["type"] == "comment")
    print("=" * 65)
    print("HOÀN TẤT LÀM SẠCH & ẨN DANH DỮ LIỆU SINH VIÊN CMC")
    print("=" * 65)
    print(f"- Đã loại bỏ bài PR Fanpage trường : {skipped_fanpage_posts:,} bài")
    print(f"- Tổng bản ghi SV sau làm sạch     : {len(rows):,} dòng ({post_cnt:,} post, {cmt_cnt:,} comment)")
    print(f"- File xuất ra                     : {OUTPUT_CSV_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()
