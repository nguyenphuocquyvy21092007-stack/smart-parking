from pathlib import Path

from datetime import datetime

import argparse

import re

import math


import cv2

import numpy as np

import easyocr

from ultralytics import YOLO

from openpyxl import Workbook, load_workbook

from openpyxl.styles import Font, PatternFill, Alignment

from openpyxl.utils import get_column_letter





# =========================================================

# 1. CẤU HÌNH

# =========================================================



BASE_DIR = Path(__file__).resolve().parent



VEHICLE_MODEL = BASE_DIR / "model" / "phanloai.pt"
PLATE_MODEL = BASE_DIR / "model" / "best.pt"

OUTPUT_DIR = BASE_DIR / "parking_test_output"

EXCEL_FILE = BASE_DIR / "parking_records.xlsx"



RATES = {

    "Xe máy": 5000,

    "Ô tô": 15000

}



HEADERS = [

    "Biển số xe",

    "Loại xe",

    "Thời gian vào",

    "Thời gian ra",

    "Thời lượng gửi (giờ)",

    "Phí giữ xe (VND)",

    "Trạng thái"

]



OUTPUT_DIR.mkdir(parents=True, exist_ok=True)





# =========================================================

# 2. ĐỌC VÀ LƯU ẢNH

# =========================================================



def read_image(image_path):

    image_path = Path(image_path)



    if not image_path.exists():

        raise FileNotFoundError(

            f"Không tìm thấy ảnh: {image_path}"

        )



    data = np.fromfile(

        str(image_path),

        dtype=np.uint8

    )



    image = cv2.imdecode(

        data,

        cv2.IMREAD_COLOR

    )



    if image is None:

        raise ValueError(

            f"Không thể đọc ảnh: {image_path}"

        )



    return image





def save_image(image_path, image):

    image_path = Path(image_path)

    image_path.parent.mkdir(

        parents=True,

        exist_ok=True

    )



    extension = image_path.suffix or ".jpg"



    success, encoded = cv2.imencode(

        extension,

        image

    )



    if not success:

        raise ValueError(

            f"Không thể lưu ảnh: {image_path}"

        )



    encoded.tofile(str(image_path))





# =========================================================

# 3. CHUẨN HÓA BIỂN SỐ

# =========================================================



def normalize_plate(text):
    """Bỏ dấu phân cách và ký tự không thuộc chữ/số để xử lý nội bộ."""
    if not text:
        return ""
    text = str(text).upper().strip()
    return re.sub(r"[^A-Z0-9]", "", text)


def plate_comparison_key(text):
    """Giữ nguyên cả chữ seri để phân biệt chính xác từng biển số."""
    return normalize_plate(text)


def format_plate_display(text):
    """Hiển thị đầy đủ biển số Việt Nam, ví dụ 29A56725."""
    return normalize_plate(text)


# =========================================================

# 4. ÁNH XẠ NHÃN LOẠI XE

# =========================================================



def convert_vehicle_type(label):

    """

    Chuyển nhãn của model xe sang Xe máy hoặc Ô tô.

    """



    label = str(label).strip().lower()

    label = label.replace("_", " ").replace("-", " ")

    label = " ".join(label.split())



    motorcycle_labels = {

        "motorcycle",

        "motorbike",

        "motor bike",

        "motor cycle",

        "bike",

        "scooter",

        "xe máy",

        "xemay"

    }



    car_labels = {

        "car",

        "auto",

        "automobile",

        "oto",

        "ô tô",

        "xe hơi",

        "xe con"

    }



    if label in motorcycle_labels:

        return "Xe máy"



    if label in car_labels:

        return "Ô tô"



    # Hỗ trợ một số biến thể tên lớp

    if any(

        word in label

        for word in [

            "motorcycle",

            "motorbike",

            "scooter"

        ]

    ):

        return "Xe máy"



    if (

        "automobile" in label

        or label.startswith("car ")

        or label.endswith(" car")

    ):

        return "Ô tô"



    # Không đoán loại xe khi chưa biết nhãn

    return None





def get_class_name(names, class_id):

    if isinstance(names, dict):

        return str(names.get(class_id, class_id))



    if isinstance(names, list):

        if 0 <= class_id < len(names):

            return str(names[class_id])



    return str(class_id)





# =========================================================

# 5. PHÁT HIỆN XE HOẶC BIỂN SỐ BẰNG YOLO

# =========================================================



def detect_objects(model, image, conf=0.25):

    results = model.predict(

        source=image,

        conf=conf,

        device="cpu",

        verbose=False

    )



    detections = []



    if not results or results[0].boxes is None:

        return detections



    result = results[0]

    height, width = image.shape[:2]



    for box in result.boxes:

        coords = (

            box.xyxy[0]

            .cpu()

            .numpy()

            .astype(int)

        )



        x1, y1, x2, y2 = coords



        x1 = max(0, min(x1, width - 1))

        y1 = max(0, min(y1, height - 1))

        x2 = max(0, min(x2, width))

        y2 = max(0, min(y2, height))



        if x2 <= x1 or y2 <= y1:

            continue



        class_id = int(box.cls[0].item())

        confidence = float(box.conf[0].item())



        label = get_class_name(

            result.names,

            class_id

        )



        crop = image[y1:y2, x1:x2].copy()



        if crop.size == 0:

            continue



        detections.append({

            "box": (x1, y1, x2, y2),

            "label": label,

            "confidence": confidence,

            "crop": crop

        })



    return detections





# =========================================================

# 6. PHÂN LOẠI XE TRƯỚC

# =========================================================



def classify_vehicles(vehicle_detections):

    """

    Lấy các đối tượng mà YOLO nhận diện được là xe máy/ô tô.

    """



    classified = []



    print("\n========== BƯỚC 1: PHÂN LOẠI XE ==========")



    for item in vehicle_detections:

        vehicle_type = convert_vehicle_type(

            item["label"]

        )



        print(

            f"Nhãn YOLO: {item['label']!r} | "

            f"Confidence: {item['confidence']:.3f} | "

            f"Loại xe: {vehicle_type}"

        )



        if vehicle_type:

            classified.append({

                **item,

                "vehicle_type": vehicle_type

            })



    if not classified:

        print(

            "Chưa phân loại được xe nào. "

            "Cần kiểm tra nhãn model và ảnh đầu vào."

        )



    return classified





# =========================================================

# 7. GHÉP BIỂN SỐ VỚI XE

# =========================================================





def match_vehicle(plate_detection, vehicles):

    """

    Ghép biển số với xe:

    1. Ưu tiên xe có vùng chứa tâm biển số.

    2. Nếu không có, chọn xe có tâm gần biển số nhất.

    3. Không yêu cầu biển số phải nằm hoàn toàn trong vùng xe.

    """



    if not vehicles:

        return None



    px1, py1, px2, py2 = plate_detection["box"]

    plate_cx = (px1 + px2) / 2

    plate_cy = (py1 + py2) / 2



    # Ưu tiên xe có vùng chứa tâm biển số

    candidates = []



    for vehicle in vehicles:

        x1, y1, x2, y2 = vehicle["box"]



        if x1 <= plate_cx <= x2 and y1 <= plate_cy <= y2:

            area = max(1, (x2 - x1) * (y2 - y1))

            candidates.append((area, vehicle))



    if candidates:

        candidates.sort(key=lambda item: item[0])

        return candidates[0][1]



    # Nếu không chứa tâm biển số, chọn xe gần nhất.

    # Chuẩn hóa khoảng cách theo kích thước ảnh để tránh phụ thuộc độ phân giải.

    nearest_vehicle = None

    min_distance = float("inf")



    for vehicle in vehicles:

        x1, y1, x2, y2 = vehicle["box"]

        vehicle_cx = (x1 + x2) / 2

        vehicle_cy = (y1 + y2) / 2



        distance = (

            (plate_cx - vehicle_cx) ** 2

            + (plate_cy - vehicle_cy) ** 2

        ) ** 0.5



        if distance < min_distance:

            min_distance = distance

            nearest_vehicle = vehicle



    return nearest_vehicle







# =========================================================

# 8. ĐỌC BIỂN SỐ BẰNG EASYOCR

# =========================================================

# =========================================================
#
# CÁCH LÀM (3 bước, đọc từ trên xuống):
#
#   Bước A - LÀM RÕ ẢNH:  từ 1 ảnh biển số, tạo ra 5 phiên bản ảnh khác nhau
#            (phóng to, tăng tương phản, làm nét, đen-trắng...).
#
#   Bước B - ĐỌC:  EasyOCR đọc từng phiên bản -> được 5 kết quả.
#            Mỗi kết quả được "ép" cho giống dáng biển số Việt Nam
#            (ví dụ ký tự thứ 3 phải là CHỮ, mấy ký tự cuối phải là SỐ).
#
#   Bước C - BỎ PHIẾU:  5 kết quả "bầu" cho từng vị trí ký tự,
#            ký tự nào nhiều phiếu nhất thì được chọn.
#
# Cuối cùng, hàm plate_is_reliable() quyết định kết quả có đủ tin cậy để ghi Excel không.

ALLOW_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"   # EasyOCR chỉ được phép đọc ra 36 ký tự này

# Tham số EasyOCR (giữ nguyên các giá trị bạn đã chỉnh).
EASYOCR_PARAMS = dict(
    text_threshold=0.45,
    low_text=0.25,
    link_threshold=0.25,
    contrast_ths=0.08,
    adjust_contrast=0.8
)

TARGET_PLATE_WIDTH = 800     # phóng ảnh biển số cho rộng khoảng 800 px

# ---- Ngưỡng quyết định có ghi Excel hay không. Chỉnh ở đây nếu thấy chặn nhầm / ghi sai.
MAX_FIT_COST = 1.3           # sửa nhiều quá mức này thì coi là "không giống biển số"
MIN_PLATE_CONF = 0.50        # độ tin cậy tối thiểu khi ít lần đọc đồng ý với nhau
MIN_AGREE_COUNT = 2          # tối thiểu 2 phiên bản ảnh cùng ra một kết quả
STRONG_AGREE_COUNT = 3       # từ 3 phiên bản đồng ý trở lên thì yêu cầu độ tin cậy thấp hơn
MIN_PLATE_CONF_STRONG = 0.30
REQUIRE_VALID_FORMAT = True  # True: chỉ ghi Excel khi đúng dáng biển số Việt Nam

# ---- "Dáng" biển số: D = chữ số, L = chữ cái. Số bên phải = điểm phạt nhẹ.
#   DDLDDDDD  (8 ký tự): 29A-123.45 (ô tô)  hoặc  59-X1 1234 (xe máy 4 số)
#   DDLDDDDDD (9 ký tự): 59-X1 123.45 (xe máy 5 số)
#   DDLDDDD   (7 ký tự): 30A-1234 (ô tô đời cũ 4 số)
TEMPLATES = {
    "DDLDDDDD": 0.0,
    "DDLDDDDDD": 0.0,
    "DDLDDDD": 0.2,
}

# Mã tỉnh/thành. Chỉ dùng để phạt nhẹ khi gặp mã lạ, KHÔNG loại hẳn (mã có thể thay đổi).
VALID_PROVINCE_CODES = set(
    "11 12 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 "
    "37 38 39 40 41 43 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 "
    "66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 88 89 90 92 "
    "93 94 95 97 98 99".split()
)
# Chữ cái dùng làm seri biển số dân sự (không dùng I, J, O, Q, W).
SERIES_LETTERS = set("ABCDEFGHKLMNPRSTUVXYZ")

# Những cặp ký tự EasyOCR hay đọc nhầm với nhau.
LETTER_TO_DIGIT = {      # chỗ đáng lẽ là SỐ mà đọc ra CHỮ -> đổi lại thành số
    "O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "J": "1",
    "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"
}
DIGIT_TO_LETTER = {      # chỗ đáng lẽ là CHỮ mà đọc ra SỐ -> đổi lại thành chữ
    "0": "D", "1": "A", "8": "B", "5": "S", "6": "G", "2": "Z", "4": "A", "7": "T"
}
CONFUSABLE_PAIRS = (     # dùng khi so khớp biển số lúc xe ra
    {frozenset((k, v)) for k, v in LETTER_TO_DIGIT.items()}
    | {frozenset((k, v)) for k, v in DIGIT_TO_LETTER.items()}
)
THIN_CHARS = set("I1LJ")  # ký tự mảnh, hay bị sinh thừa do dấu gạch/viền biển


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------
# 8.1 BƯỚC A - LÀM RÕ ẢNH BIỂN SỐ
# ---------------------------------------------------------

def plate_needs_inversion(gray):
    """True nếu biển là CHỮ SÁNG trên NỀN TỐI (ví dụ biển xanh) -> cần đảo màu.

    Chỉ nhìn PHẦN GIỮA ảnh, vì phần rìa thường dính thân xe tối màu. Nếu nhìn cả ảnh,
    biển trắng nhỏ trên xe đen rất dễ bị nhận nhầm thành biển tối.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    height, width = binary.shape
    center = binary[int(height * 0.25):int(height * 0.75),
                    int(width * 0.25):int(width * 0.75)]
    return float(np.mean(center == 255)) < 0.5


def preprocess_plate(plate_image):
    """Phóng to ảnh biển số và tạo 5 phiên bản ảnh (chữ tối trên nền sáng)."""
    h0, w0 = plate_image.shape[:2]
    scale = min(8.0, max(1.5, TARGET_PLATE_WIDTH / max(1, w0)))

    enlarged = cv2.resize(
        plate_image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    )
    enlarged = cv2.copyMakeBorder(
        enlarged, 12, 12, 16, 16, cv2.BORDER_REPLICATE
    )
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    inverted = plate_needs_inversion(gray)
    if inverted:
        gray = 255 - gray
        enlarged = 255 - enlarged

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)                        # tăng tương phản cục bộ
    denoised = cv2.bilateralFilter(enhanced, 5, 35, 35)  # giảm hạt nhiễu
    blurred = cv2.GaussianBlur(denoised, (0, 0), 1.0)
    sharpened = cv2.addWeighted(denoised, 1.7, blurred, -0.7, 0)  # làm nét

    adaptive_src = cv2.medianBlur(sharpened, 3)
    _, binary = cv2.threshold(                          # đen-trắng, ngưỡng tự chọn (Otsu)
        sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    block = max(31, (gray.shape[0] // 8) | 1)           # cỡ cửa sổ tỉ lệ theo ảnh, luôn là số lẻ
    adaptive = cv2.adaptiveThreshold(                   # đen-trắng, ngưỡng thay đổi theo vùng
        adaptive_src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, 11
    )

    return {
        "versions": [
            ("color", enlarged),
            ("gray", gray),
            ("clahe_sharp", sharpened),
            ("binary", binary),
            ("adaptive", adaptive)
        ],
        "scale": scale,
        "inverted": inverted
    }


# ---------------------------------------------------------
# 8.2 BƯỚC B - ĐỌC BẰNG EASYOCR VÀ ÉP VỀ DÁNG BIỂN SỐ
# ---------------------------------------------------------

def readtext_boxes(reader, image):
    """Cho EasyOCR đọc ảnh. Trả về danh sách các 'hộp chữ' (chữ đọc được + vị trí)."""
    results = reader.readtext(
        image, detail=1, paragraph=False, allowlist=ALLOW_ALNUM,
        decoder="greedy", **EASYOCR_PARAMS
    )
    boxes = []
    for bbox, raw_text, confidence in results:
        text = normalize_plate(raw_text)
        if not text:
            continue
        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]
        boxes.append({
            "text": text,
            "confidence": float(confidence),
            "center_x": (min(xs) + max(xs)) / 2,
            "center_y": (min(ys) + max(ys)) / 2,
            "height": max(1.0, max(ys) - min(ys))
        })
    return boxes


def group_boxes_into_lines(boxes):
    """Sắp các hộp chữ theo thứ tự đọc: hàng trên trước, trong mỗi hàng từ trái sang phải.

    - Bỏ các hộp quá thấp (thường là dấu gạch, dấu chấm hoặc nhiễu).
    - Nếu giữa các hộp có một khoảng cách dọc lớn thì đó là biển 2 hàng.
    """
    if not boxes:
        return []
    ref_h = float(np.median([b["height"] for b in boxes]))
    kept = [b for b in boxes if b["height"] >= 0.45 * ref_h] or boxes
    kept.sort(key=lambda b: b["center_y"])

    lines = [kept]
    if len(kept) >= 2:
        gaps = [kept[i + 1]["center_y"] - kept[i]["center_y"]
                for i in range(len(kept) - 1)]
        index = int(np.argmax(gaps))
        if gaps[index] > 0.5 * ref_h:             # có khoảng trống giữa 2 hàng
            lines = [kept[:index + 1], kept[index + 1:]]
    return [sorted(line, key=lambda b: b["center_x"]) for line in lines]


def fit_to_templates(raw_text):
    """Ép chuỗi EasyOCR đọc được cho khớp dáng biển số Việt Nam.

    Thử từng "dáng" trong TEMPLATES. Với mỗi dáng, đi qua từng vị trí:
      - đúng loại (chữ/số) -> giữ nguyên, không tốn điểm;
      - sai loại nhưng là cặp hay nhầm (vd chữ O ở chỗ cần số) -> đổi lại, phạt 0.4;
      - sai loại và không đổi được -> dáng này không dùng được.
    Cũng thử xóa 1 ký tự thừa (phạt 0.5 nếu là ký tự mảnh như I/1, còn lại phạt 1.0).
    Chọn cách ít bị phạt nhất. Phạt nhiều hơn MAX_FIT_COST thì coi là không hợp lệ.

    Trả về dict: plate (chuỗi sau khi sửa), valid, cost, province_ok, series_ok.
    """
    raw = normalize_plate(raw_text)
    result = {
        "plate": raw, "valid": False, "cost": None,
        "province_ok": False, "series_ok": False
    }
    if len(raw) < 2:
        return result

    options = [(raw, 0.0)]                                  # giữ nguyên
    for i, ch in enumerate(raw):                            # hoặc xóa đúng 1 ký tự
        options.append((raw[:i] + raw[i + 1:], 0.5 if ch in THIN_CHARS else 1.0))

    best = None
    for text, delete_cost in options:
        for template, prior in TEMPLATES.items():
            if len(text) != len(template):
                continue
            chars = []
            cost = delete_cost + prior
            ok = True
            for ch, kind in zip(text, template):
                if kind == "D":                             # vị trí này cần SỐ
                    if ch.isdigit():
                        chars.append(ch)
                    elif ch in LETTER_TO_DIGIT:
                        chars.append(LETTER_TO_DIGIT[ch])
                        cost += 0.4
                    else:
                        ok = False
                        break
                else:                                       # vị trí này cần CHỮ
                    if ch.isalpha():
                        chars.append(ch)
                    elif ch in DIGIT_TO_LETTER:
                        chars.append(DIGIT_TO_LETTER[ch])
                        cost += 0.4
                    else:
                        ok = False
                        break
            if not ok:
                continue

            plate = "".join(chars)
            province_ok = plate[:2] in VALID_PROVINCE_CODES
            series_ok = plate[2] in SERIES_LETTERS
            if not province_ok:
                cost += 0.6
            if not series_ok:
                cost += 0.8
            if best is None or cost < best["cost"]:
                best = {
                    "plate": plate, "cost": cost,
                    "province_ok": province_ok, "series_ok": series_ok
                }

    if best is not None and best["cost"] <= MAX_FIT_COST:
        result.update(best)
        result["valid"] = True
    return result


def make_candidate(version, raw, confidence):
    """Gói một kết quả đọc (của một phiên bản ảnh) kèm kết quả ép dáng biển số."""
    fit = fit_to_templates(raw)
    return {
        "name": version,
        "raw": normalize_plate(raw),
        "plate": fit["plate"],
        "confidence": float(confidence),
        "cost": fit["cost"],
        "valid": fit["valid"],
        "province_ok": fit["province_ok"],
        "series_ok": fit["series_ok"]
    }


# ---------------------------------------------------------
# 8.3 BƯỚC C - BỎ PHIẾU
# ---------------------------------------------------------

def _vote_weight(candidate):
    """Sức nặng của một phiếu: đọc tự tin và ít phải sửa thì phiếu nặng hơn."""
    return max(0.05, candidate["confidence"] - 0.15 * (candidate["cost"] or 0.0))


def vote_on_candidates(candidates):
    """Chọn kết quả cuối cùng bằng cách bỏ phiếu TỪNG VỊ TRÍ ký tự."""
    empty = {
        "plate": "", "confidence": 0.0, "valid": False, "province_ok": False,
        "agree_count": 0, "n_valid": 0, "n_total": len(candidates)
    }
    if not candidates:
        return empty

    valid = [c for c in candidates if c["valid"]]
    if not valid:                       # không kết quả nào giống biển số: lấy cái tự tin nhất
        best = max(candidates, key=lambda c: c["confidence"])
        return {**empty, "plate": best["plate"], "confidence": best["confidence"]}

    # Chỉ bầu giữa các kết quả cùng độ dài (cùng dáng biển số)
    weight_by_len = {}
    for c in valid:
        weight_by_len[len(c["plate"])] = (
            weight_by_len.get(len(c["plate"]), 0.0) + _vote_weight(c)
        )
    best_len = max(weight_by_len, key=weight_by_len.get)
    pool = [c for c in valid if len(c["plate"]) == best_len]

    chars = []
    for position in range(best_len):
        votes = {}
        for c in pool:
            ch = c["plate"][position]
            votes[ch] = votes.get(ch, 0.0) + _vote_weight(c)
        chars.append(max(votes, key=votes.get))   # ký tự nhiều phiếu nhất ở vị trí này
    voted = "".join(chars)

    agree = [c for c in pool if c["plate"] == voted]   # bao nhiêu phiên bản ra đúng kết quả này
    fit = fit_to_templates(voted)
    return {
        "plate": voted,
        "confidence": _mean(c["confidence"] for c in (agree or pool)),
        "valid": fit["valid"],
        "province_ok": fit["province_ok"],
        "agree_count": len(agree),
        "n_valid": len(valid),
        "n_total": len(candidates)
    }


# ---------------------------------------------------------
# 8.4 HÀM CHÍNH
# ---------------------------------------------------------

def read_plate(reader, plate_image, debug_dir=None, image_stem="plate"):
    """Đọc biển số. Trả về dict: plate, confidence, valid, agree_count, candidates..."""
    if plate_image is None or plate_image.size == 0:
        return {**vote_on_candidates([]), "candidates": []}

    h0, w0 = plate_image.shape[:2]
    print(f"\nKích thước ảnh biển: {w0}x{h0} px")
    if w0 < 130:
        print("  Cảnh báo: ảnh biển rất nhỏ (<130 px), OCR thường kém. "
              "Nên dùng ảnh chụp gần/rõ hơn.")

    prep = preprocess_plate(plate_image)                       # Bước A
    print(f"Phóng ảnh x{prep['scale']:.1f}"
          f"{' | ĐÃ ĐẢO MÀU (biển chữ sáng, nền tối)' if prep['inverted'] else ''}")

    candidates = []
    for name, image in prep["versions"]:                       # Bước B
        if debug_dir:
            save_image(Path(debug_dir) / f"{image_stem}_{name}.jpg", image)

        lines = group_boxes_into_lines(readtext_boxes(reader, image))
        boxes = [b for line in lines for b in line]
        raw = "".join(b["text"] for b in boxes)
        if not raw:
            print(f"  [{name}] không đọc được")
            continue

        cand = make_candidate(name, raw, _mean(b["confidence"] for b in boxes))
        candidates.append(cand)
        cost = f"{cand['cost']:.1f}" if cand["cost"] is not None else "-"
        print(
            f"  [{name}] đọc được={cand['raw']!r} -> sau khi định dạng ={cand['plate']!r} "
            f"| tin cậy={cand['confidence']:.2f} | điểm phạt={cost} "
            f"| {'OK' if cand['valid'] else 'KHÔNG GIỐNG BIỂN SỐ'}"
        )

    result = vote_on_candidates(candidates)                    # Bước C
    result["candidates"] = candidates
    result["plate"] = format_plate_display(result["plate"])

    print("\n--- KẾT QUẢ SAU KHI BỎ PHIẾU ---")
    print("Biển số:", result["plate"] or "Không đọc được")
    print(
        f"Số phiên bản ra cùng kết quả này: {result['agree_count']}/{result['n_total']}"
    )
    print(f"Độ tin cậy OCR: {result['confidence']:.3f}")
    print("Đúng dáng biển số VN:", result["valid"])
    if result["valid"] and not result["province_ok"]:
        print("Cảnh báo: mã tỉnh không nằm trong danh sách đã biết, nên kiểm tra lại.")
    return result


def plate_is_reliable(result):
    """Quyết định có đủ tin cậy để ghi Excel không. Trả về (đạt?, [lý do nếu không đạt])."""
    reasons = []
    if not result["plate"]:
        reasons.append("không đọc được biển số")
    else:
        # Nhiều phiên bản ảnh độc lập cùng ra một kết quả đáng tin hơn một con số confidence.
        strong = result["valid"] and result["agree_count"] >= STRONG_AGREE_COUNT
        min_conf = MIN_PLATE_CONF_STRONG if strong else MIN_PLATE_CONF
        
        # Kiểm tra confidence theo ngưỡng chung hiện tại
        if result["confidence"] < min_conf:
            reasons.append(
                f"độ tin cậy thấp ({result['confidence']:.2f} < {min_conf})"
            )

        # Kiểm tra định dạng biển số
        if REQUIRE_VALID_FORMAT and not result["valid"]:
            reasons.append("chuỗi đọc được không đúng dáng biển số Việt Nam")

        # Kiểm tra số phiên bản đồng thuận
        if result["valid"] and result["agree_count"] < MIN_AGREE_COUNT:
            reasons.append(
                f"chỉ có {result['agree_count']} phiên bản ra kết quả này "
                f"(cần ít nhất {MIN_AGREE_COUNT})"
            )
    return (not reasons), reasons


def crop_plate_region(image, selected_plate):
    """Cắt vùng biển số kèm lề (8% ngang, 12% dọc) để không mất ký tự ở mép."""
    x1, y1, x2, y2 = selected_plate["box"]
    height, width = image.shape[:2]
    pad_x = max(4, int((x2 - x1) * 0.08))
    pad_y = max(4, int((y2 - y1) * 0.12))
    return image[
        max(0, y1 - pad_y):min(height, y2 + pad_y),
        max(0, x1 - pad_x):min(width, x2 + pad_x)
    ].copy()



# =========================================================

# 9. EXCEL

# =========================================================



def open_excel():

    if EXCEL_FILE.exists():

        workbook = load_workbook(EXCEL_FILE)

        worksheet = workbook.active



        existing_headers = [

            worksheet.cell(1, col).value

            for col in range(1, len(HEADERS) + 1)

        ]



        if existing_headers != HEADERS:

            workbook.close()



            raise ValueError(

                "Tiêu đề Excel không đúng cấu trúc dự kiến. "

                "Hãy sao lưu và kiểm tra file parking_records.xlsx."

            )



    else:

        workbook = Workbook()

        worksheet = workbook.active

        worksheet.title = "LichSuGuiXe"

        worksheet.append(HEADERS)



    for cell in worksheet[1]:

        cell.font = Font(

            bold=True,

            color="FFFFFF"

        )

        cell.fill = PatternFill(

            fill_type="solid",

            fgColor="1F4E78"

        )

        cell.alignment = Alignment(

            horizontal="center",

            vertical="center"

        )



    widths = [20, 15, 22, 22, 22, 22, 18]



    for col, width in enumerate(widths, start=1):

        worksheet.column_dimensions[

            get_column_letter(col)

        ].width = width



    worksheet.freeze_panes = "A2"



    return workbook, worksheet





# =========================================================
# 10. TÍNH PHÍ THEO BLOCK GIỜ
# =========================================================

def calculate_fee(vehicle_type, entry_time, exit_time):
    if vehicle_type not in RATES:
        return 0, 0.0

    seconds = max(0, (exit_time - entry_time).total_seconds())
    total_minutes = seconds / 60.0

    # 1. Miễn phí 15 phút đầu
    if total_minutes <= 15:
        return 0, 0.0

    # 2. Trừ 5 phút dung sai mỗi block, sau đó làm tròn lên theo giờ
    effective_minutes = max(1.0, total_minutes - 5.0)
    billable_hours = math.ceil(effective_minutes / 60.0)

    fee = int(billable_hours * RATES[vehicle_type])
    return fee, float(billable_hours)

#=========================================================
# 10b. TÌM PHIÊN GỬI ĐANG MỞ (CÓ SO KHỚP GẦN ĐÚNG)
# =========================================================

FUZZY_MATCH_MAX_COST = 1.0   # khoảng cách tối đa để coi là cùng một biển số
FUZZY_MATCH_MARGIN = 0.5     # biển gần nhất phải hơn biển gần nhì ít nhất mức này


def plate_distance(a, b):
    """Khoảng cách chỉnh sửa có trọng số: nhầm ký tự dễ lẫn (0/O, 1/I...) chỉ tính 0.5."""
    previous = [float(j) for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        current = [float(i)] + [0.0] * len(b)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                substitute = 0.0
            elif frozenset((a[i - 1], b[j - 1])) in CONFUSABLE_PAIRS:
                substitute = 0.5
            else:
                substitute = 1.0
            current[j] = min(
                previous[j] + 1.0,
                current[j - 1] + 1.0,
                previous[j - 1] + substitute
            )
        previous = current
    return previous[len(b)]


def find_open_session_row(worksheet, plate_key):
    """Tìm dòng 'Đang gửi' của biển số. Ưu tiên khớp chính xác, sau đó khớp gần đúng.

    Danh sách xe có thể dùng chính Excel làm 'đáp án' để sửa
    lỗi OCR 1 ký tự. Trả về (số dòng, khoảng cách, biển số trong Excel, danh sách xe đang gửi).
    """
    open_sessions = []
    for row in range(worksheet.max_row, 1, -1):
        old_plate = plate_comparison_key(str(worksheet.cell(row, 1).value or ""))
        old_exit = worksheet.cell(row, 4).value
        old_status = worksheet.cell(row, 7).value
        if old_status == "Đang gửi" and not old_exit:
            open_sessions.append((row, old_plate))

    open_plates = [plate for _, plate in open_sessions]

    for row, old_plate in open_sessions:
        if old_plate == plate_key:
            return row, 0.0, old_plate, open_plates

    scored = sorted(
        (plate_distance(plate_key, old_plate), row, old_plate)
        for row, old_plate in open_sessions
    )
    if scored and scored[0][0] <= FUZZY_MATCH_MAX_COST:
        if len(scored) == 1 or scored[1][0] - scored[0][0] >= FUZZY_MATCH_MARGIN:
            distance, row, old_plate = scored[0]
            return row, distance, old_plate, open_plates

    return None, None, None, open_plates



# =========================================================

# 11. GHI XE VÀO / XE RA

# =========================================================



def save_parking_record(plate, vehicle_type, mode, now):

    plate = format_plate_display(plate)
    plate_key = plate_comparison_key(plate)



    if not plate_key:

        print("Biển số rỗng, không thể ghi Excel.")

        return



    if vehicle_type not in RATES:

        print("Loại xe chưa xác định, không ghi Excel.")

        return



    workbook, worksheet = open_excel()



    try:

        # ---------------- XE VÀO ----------------

        if mode == "in":



            for row in range(worksheet.max_row, 1, -1):

                old_plate = plate_comparison_key(

                    str(worksheet.cell(row, 1).value or "")

                )



                old_exit = worksheet.cell(row, 4).value

                old_status = worksheet.cell(row, 7).value



                if (

                    old_plate == plate_key

                    and old_status == "Đang gửi"

                    and not old_exit

                ):

                    print(

                        f"Xe {plate} đang có phiên gửi mở. "

                        "Không tạo bản ghi trùng."

                    )

                    return



            worksheet.append([

                plate,

                vehicle_type,

                now.strftime("%Y-%m-%d %H:%M:%S"),

                None,

                None,

                None,

                "Đang gửi"

            ])



            workbook.save(EXCEL_FILE)



            print("\n========== GHI NHẬN XE VÀO ==========")

            print("Biển số:", plate)

            print("Loại xe:", vehicle_type)

            print("Thời gian vào:", now.strftime("%Y-%m-%d %H:%M:%S"))

            print("Đã lưu:", EXCEL_FILE)



        # ---------------- XE RA ----------------

        elif mode == "out":

            matched_row, distance, matched_plate, open_plates = (
                    find_open_session_row(worksheet, plate_key)
                )
            if matched_row is None:
                    print(
                        f"Không tìm thấy phiên gửi đang mở "
                        f"của biển số {plate}."
                    )
                    if open_plates:
                        print("Các xe đang gửi:", ", ".join(open_plates[:10]))
                    return
            if distance > 0:
                    print(
                        f"Biển số đọc được ({plate}) không trùng khít; "
                        f"khớp gần đúng với biển số đang gửi {matched_plate} "
                        f"(khoảng cách {distance:.1f})."
                    )
                    plate = matched_plate



            saved_type = worksheet.cell(matched_row, 2).value

            entry_value = worksheet.cell(matched_row, 3).value



            if isinstance(entry_value, datetime):

                entry_time = entry_value

            else:

                entry_time = datetime.strptime(

                    str(entry_value),

                    "%Y-%m-%d %H:%M:%S"

                )



            fee, duration_hours = calculate_fee(

                saved_type,

                entry_time,

                now

            )



            worksheet.cell(matched_row, 4).value = (

                now.strftime("%Y-%m-%d %H:%M:%S")

            )



            worksheet.cell(matched_row, 5).value = round(

                duration_hours, 4

            )



            worksheet.cell(matched_row, 6).value = fee

            worksheet.cell(matched_row, 7).value = "Đã ra"



            workbook.save(EXCEL_FILE)



            print("\n========== GHI NHẬN XE RA ==========")

            print("Biển số:", plate)

            print("Loại xe:", saved_type)

            print("Thời gian vào:", entry_time.strftime("%Y-%m-%d %H:%M:%S"))

            print("Thời gian ra:", now.strftime("%Y-%m-%d %H:%M:%S"))

            print(f"Thời lượng: {duration_hours:.4f} giờ")

            print(f"Phí giữ xe: {fee:,} VND")

            print("Đã cập nhật:", EXCEL_FILE)



    finally:

        workbook.close()





# =========================================================

# 12. CHƯƠNG TRÌNH CHÍNH

# =========================================================



def main():

    parser = argparse.ArgumentParser(

        description="Hệ thống quản lý bãi giữ xe bằng YOLO và OCR"

    )



    parser.add_argument(

        "image",

        help="Đường dẫn ảnh xe"

    )



    parser.add_argument(

        "--mode",

        choices=["in", "out"],

        required=True,

        help="in = xe vào, out = xe ra"

    )



    args = parser.parse_args()

    # Kiểm tra ảnh trước khi tải YOLO/EasyOCR để tránh chờ lâu nếu gõ sai đường dẫn.
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh: {image_path}\n"
            "Hãy kiểm tra lại tên file và thư mục ảnh. "
            "Có thể dùng lệnh PowerShell: dir *.jpg; dir *.png"
        )

    # Kiểm tra model

    if not VEHICLE_MODEL.exists():

        raise FileNotFoundError(

            f"Không tìm thấy model xe: {VEHICLE_MODEL}"

        )



    if not PLATE_MODEL.exists():

        raise FileNotFoundError(

            f"Không tìm thấy model biển số: {PLATE_MODEL}"

        )



    # Tải model

    print("Đang tải model nhận diện xe...")

    vehicle_model = YOLO(str(VEHICLE_MODEL))



    print("Đang tải model phát hiện biển số...")

    plate_model = YOLO(str(PLATE_MODEL))



    print("Tên lớp model xe:", vehicle_model.names)



    print("Đang khởi tạo EasyOCR...")

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)



    # Đọc ảnh (đường dẫn đã được kiểm tra trước khi tải model)
    image = read_image(image_path)

    annotated = image.copy()



    # -----------------------------------------------------

    # BƯỚC 1: PHÂN LOẠI XE

    # -----------------------------------------------------

    print("\nĐang chạy YOLO phân loại xe...")





    vehicle_detections = detect_objects(

        vehicle_model, image, conf=0.15

    )



    print("\n========== DEBUG YOLO XE ==========")

    print("Tên lớp model:", vehicle_model.names)

    print("Số đối tượng phát hiện:", len(vehicle_detections))



    for i, item in enumerate(vehicle_detections, start=1):

        print(

            f"Đối tượng {i}: "

            f"label={item['label']!r}, "

            f"confidence={item['confidence']:.3f}, "

            f"box={item['box']}"

        )



    vehicles = classify_vehicles(vehicle_detections)



    print("Số xe sau phân loại:", len(vehicles))





    # Vẽ box xe

    for vehicle in vehicles:

        x1, y1, x2, y2 = vehicle["box"]



        label = (

            f"{vehicle['vehicle_type']} "

            f"{vehicle['confidence']:.2f}"

        )



        cv2.rectangle(

            annotated,

            (x1, y1),

            (x2, y2),

            (0, 255, 0),

            2

        )



        cv2.putText(

            annotated,

            label,

            (x1, max(25, y1 - 10)),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2

        )



    # -----------------------------------------------------

    # BƯỚC 2: PHÁT HIỆN BIỂN SỐ

    # -----------------------------------------------------

    print("\n========== BƯỚC 2: PHÁT HIỆN BIỂN SỐ ==========")



    plate_detections = detect_objects(

        plate_model,

        image,

        conf=0.25

    )



    print(

        "Số vùng biển số phát hiện:",

        len(plate_detections)

    )



    if not plate_detections:

        result_path = (

            OUTPUT_DIR / f"{image_path.stem}_result.jpg"

        )



        save_image(result_path, annotated)



        print("Không phát hiện được biển số.")

        print("Ảnh kết quả:", result_path)

        return



    # Chọn vùng biển số có confidence cao nhất

    selected_plate = max(

        plate_detections,

        key=lambda item: item["confidence"]

    )



    # Lấy vùng biển số có thêm lề để tránh cắt mất ký tự

    x1, y1, x2, y2 = selected_plate["box"]



    height, width = image.shape[:2]



    pad_x = max(4, int((x2 - x1) * 0.08))

    pad_y = max(4, int((y2 - y1) * 0.12))



    x1_crop = max(0, x1 - pad_x)

    y1_crop = max(0, y1 - pad_y)

    x2_crop = min(width, x2 + pad_x)

    y2_crop = min(height, y2 + pad_y)



    plate_crop = image[

        y1_crop:y2_crop,

        x1_crop:x2_crop

    ].copy()



    save_image(

        OUTPUT_DIR / f"{image_path.stem}_plate.jpg",

        plate_crop

    )



    # Ghép biển số với xe đã phân loại

    matched_vehicle = match_vehicle(

        selected_plate,

        vehicles

    )



    selected_vehicle_type = (

        matched_vehicle["vehicle_type"]

        if matched_vehicle

        else None

    )



    # -----------------------------------------------------

    # # BƯỚC 3: ĐỌC BIỂN SỐ

    # # -----------------------------------------------------

    # print("\n========== BƯỚC 3: ĐỌC BIỂN SỐ ==========")



    ocr_result = read_plate(
        reader,
        plate_crop,
        debug_dir=OUTPUT_DIR,
        image_stem=image_path.stem
    )
    detected_plate = ocr_result.get("plate", "")
    plate_confidence = float(ocr_result.get("confidence", 0.0))



    # print("Biển số OCR:", detected_plate or "Không đọc được")

    # print(f"Độ tin cậy OCR: {plate_confidence:.2f}")



    # print(

    #     "Xe ghép với biển số:",

    #     matched_vehicle["label"] if matched_vehicle else "Không ghép được"

    # )



    # print(

    #     "Loại xe:",

    #     selected_vehicle_type or "Chưa xác định"

    # )



    # Vẽ box biển số

    x1, y1, x2, y2 = selected_plate["box"]



    cv2.rectangle(

        annotated,

        (x1, y1),

        (x2, y2),

        (0, 0, 255),

        2

    )



    cv2.putText(

        annotated,

        detected_plate or "Khong doc duoc",

        (x1, max(25, y1 - 10)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 0, 255),

        2

    )



    # Lưu ảnh kết quả

    result_path = (

        OUTPUT_DIR / f"{image_path.stem}_result.jpg"

    )



    save_image(result_path, annotated)



    print("\nẢnh kết quả:", result_path)



    # -----------------------------------------------------

    # BƯỚC 4: GHI EXCEL

    # -----------------------------------------------------

    print("\n========== BƯỚC 3: GHI NHẬN EXCEL ==========")



    if not detected_plate:

        print("OCR không đọc được biển số. Không ghi Excel.")

        return



    if plate_confidence < 0.50:

        print(

            f"OCR có độ tin cậy thấp ({plate_confidence:.2f}). "

            "Không ghi nhận biển số này vào Excel."

        )

        print("Ảnh crop được lưu để kiểm tra:", OUTPUT_DIR / f"{image_path.stem}_plate.jpg")

        return



    if selected_vehicle_type not in RATES:

        print(

            "Không ghép được biển số với xe đã phân loại. "

            "Không ghi Excel để tránh sai loại xe."

        )

        print(

            "Kiểm tra nhãn model và bounding box ở ảnh kết quả."

        )

        return



    now = datetime.now()



    save_parking_record(

        plate=detected_plate,

        vehicle_type=selected_vehicle_type,

        mode=args.mode,

        now=now

    )





if __name__ == "__main__":

    main()
