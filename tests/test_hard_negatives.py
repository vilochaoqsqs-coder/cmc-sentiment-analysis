"""
Script kiểm thử nhanh 11 câu Tiêu cực khó ở 3 cấp độ:
- Cấp độ 1: Phủ định của từ tích cực
- Cấp độ 2: Khen chê lẫn lộn (chuyển ý với 'nhưng', 'cơ mà', 'tiếc là', 'tuy nhiên')
- Cấp độ 3: Mỉa mai châm biếm & từ khóa hậu quả nghiêm trọng

Cách chạy:
    python test_hard_negatives.py
"""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.sentiment import PhoBERTSentimentAnalyzer

HARD_NEGATIVE_TEST_CASES = [
    # Cấp độ 1: Phủ định của từ tích cực
    (
        "Cấp độ 1 - Phủ định từ tích cực",
        "Sản phẩm nhìn ngoài đời không hề đẹp như trên ảnh quảng cáo.",
    ),
    (
        "Cấp độ 1 - Phủ định kép & hậu quả",
        "Giao hàng không những không nhanh mà còn vỡ nát hết cả hộp bên trong.",
    ),
    (
        "Cấp độ 1 - Phủ định từ tích cực (SV CMC)",
        "Cổng đăng ký môn học kỳ này chẳng hề mượt, trải nghiệm thực sự chưa ổn chút nào.",
    ),
    # Cấp độ 2: Khen chê lẫn lộn (chuyển ý)
    (
        "Cấp độ 2 - Khen chê lẫn lộn (nhưng)",
        "Đóng gói kỹ nhưng máy quá tệ bật không lên nguồn.",
    ),
    (
        "Cấp độ 2 - Khen chê lẫn lộn (cơ mà)",
        "Tư vấn nhiệt tình cơ mà áo bị rách một đường dài ở cổ.",
    ),
    (
        "Cấp độ 2 - Khen chê lẫn lộn (tiếc là)",
        "Phòng học nhìn hiện đại tiếc là wifi chập chờn làm mình rất đau đầu.",
    ),
    (
        "Cấp độ 2 - Khen chê lẫn lộn (tuy nhiên)",
        "Giảng viên giảng bài khá hay tuy nhiên lúc sinh viên nhắn hỏi lại bị lơ đẹp.",
    ),
    # Cấp độ 3: Mỉa mai châm biếm & hậu quả nghiêm trọng
    (
        "Cấp độ 3 - Mỉa mai châm biếm (quá cơ)",
        "Tuyệt vời quá cơ, đặt màu đen giao màu hồng.",
    ),
    (
        "Cấp độ 3 - Mỉa mai châm biếm (đến mức)",
        "Hàng xịn đến mức giặt 1 lần đã phai màu loang lổ.",
    ),
    (
        "Cấp độ 3 - Mỉa mai & từ khóa 'cục tức'",
        "Cảm ơn dịch vụ chăm sóc khách hàng tuyệt vời đã bán cho mình thêm một cục tức vào người.",
    ),
    (
        "Cấp độ 3 - Mỉa mai & từ khóa 'bực mình'",
        "Hệ thống xịn quá cơ, mới vào đăng ký tín chỉ 5 phút đã sập làm ai cũng bực mình.",
    ),
]


def main() -> None:
    analyzer = PhoBERTSentimentAnalyzer()
    print("=" * 85)
    print(f"KIỂM THỬ 11 CÂU TIÊU CỰC KHÓ (3 CẤP ĐỘ) | ENGINE: {analyzer.backend_status}")
    print("=" * 85)

    passed = 0
    for idx, (category, sentence) in enumerate(HARD_NEGATIVE_TEST_CASES, start=1):
        res = analyzer.predict(sentence)
        is_ok = res.label == "Tiêu cực"
        if is_ok:
            passed += 1
        status_icon = "✅ PASS" if is_ok else "❌ FAIL"

        print(f"[{idx:02d}/11] {status_icon} | {category}")
        print(f"   - Câu gốc        : {res.raw_text}")
        print(f"   - Sau tiền xử lý : {res.preprocessed_text}")
        print(f"   - Dự đoán        : {res.label} (Độ tự tin: {res.confidence_percent:.2f}%) | {res.probabilities}")
        print("-" * 85)

    print(f"\n🎯 TỔNG KẾT: {passed}/{len(HARD_NEGATIVE_TEST_CASES)} câu dự đoán đúng nhãn 'Tiêu cực'!")
    if passed != len(HARD_NEGATIVE_TEST_CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
