from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import html
import math
from io import StringIO

import cv2
import easyocr
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import parking as backend

from zoneinfo import ZoneInfo

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
# =========================================================
# 1. CẤU HÌNH STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Smart Parking",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Be Vietnam Pro', sans-serif !important;
}

/* Nền tổng thể */
.stApp {
    background-color: #f4f7fb;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Sidebar tối màu hiện đại */
section[data-testid="stSidebar"] {
    background-color: #0f172a;
}
section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #1e293b;
}
.sidebar-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

/* Header chính */
.header-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    padding: 20px 26px;
    border-radius: 14px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
}
.main-title {
    font-size: 26px;
    font-weight: 700;
    margin: 0;
    color: #ffffff;
}
.sub-title {
    color: #cbd5e1;
    font-size: 13.5px;
    margin-top: 4px;
}

/* KPI Cards */
.kpi-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.kpi-blue { border-left: 5px solid #2563eb; }
.kpi-amber { border-left: 5px solid #f59e0b; }
.kpi-green { border-left: 5px solid #10b981; }
.kpi-label {
    font-size: 13px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}
.kpi-value {
    font-size: 30px;
    font-weight: 800;
    color: #0f172a;
    margin-top: 2px;
}
.kpi-icon {
    font-size: 28px;
    background: #f1f5f9;
    width: 48px;
    height: 48px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.section-header {
    font-size: 16px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Bảng dữ liệu hiện đại */
.custom-table-wrap {
    overflow-x: auto;
    width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    background: #ffffff;
}
.custom-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    white-space: nowrap;
}
.custom-table thead tr {
    background-color: #f8fafc;
    color: #334155;
    text-align: left;
    border-bottom: 2px solid #e2e8f0;
}
.custom-table th {
    padding: 12px 14px;
    font-weight: 700;
}
.custom-table td {
    padding: 11px 14px;
    border-bottom: 1px solid #f1f5f9;
    color: #1e293b;
}
.custom-table tbody tr:hover {
    background-color: #f8fafc;
}
.badge-active {
    background-color: #dcfce7;
    color: #15803d;
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 12px;
}
.badge-done {
    background-color: #f1f5f9;
    color: #475569;
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 12px;
}
.plate-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-weight: 700;
    background: #eff6ff;
    color: #1d4ed8;
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid #bfdbfe;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. CẤU HÌNH ĐƠN GIÁ
# =========================================================

backend.RATES["Xe máy"] = 5000
backend.RATES["Ô tô"] = 15000


# =========================================================
# 3. TẢI MÔ HÌNH
# =========================================================

@st.cache_resource(show_spinner="Đang tải mô hình YOLO và EasyOCR...")
def load_models():
    if not backend.VEHICLE_MODEL.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình xe: {backend.VEHICLE_MODEL}"
        )

    if not backend.PLATE_MODEL.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình biển số: {backend.PLATE_MODEL}"
        )

    vehicle_model = YOLO(str(backend.VEHICLE_MODEL))
    plate_model = YOLO(str(backend.PLATE_MODEL))

    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )

    return vehicle_model, plate_model, reader


# =========================================================
# 4. ĐỌC ẢNH ĐẦU VÀO
# =========================================================

def decode_image(file):
    image_bytes = np.frombuffer(
        file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Không thể đọc ảnh. Vui lòng chọn ảnh JPG hoặc PNG."
        )

    return image


def convert_rgb(image):
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


# =========================================================
# 5. NHẬN DIỆN XE VÀ BIỂN SỐ
# =========================================================

def analyze_image(
    image,
    vehicle_model,
    plate_model,
    reader
):
    annotated = image.copy()

    # -----------------------------------------------------
    # BƯỚC 1: PHÁT HIỆN VÀ PHÂN LOẠI PHƯƠNG TIỆN
    # -----------------------------------------------------
    vehicle_detections = backend.detect_objects(
        vehicle_model,
        image,
        conf=0.15
    )

    with redirect_stdout(StringIO()):
        vehicles = backend.classify_vehicles(
            vehicle_detections
        )

    # -----------------------------------------------------
    # BƯỚC 2: PHÁT HIỆN BIỂN SỐ
    # -----------------------------------------------------
    plate_detections = backend.detect_objects(
        plate_model,
        image,
        conf=0.25
    )

    if not plate_detections:
        return {
            "plate": "",
            "confidence": 0.0,
            "vehicle_type": None,
            "valid": False,
            "agree_count": 0,
            "annotated": annotated,
            "crop": None,
            "message": "Không phát hiện được biển số xe."
        }

    # Chọn biển số có confidence cao nhất
    selected_plate = max(
        plate_detections,
        key=lambda item: item["confidence"]
    )

    x1, y1, x2, y2 = selected_plate["box"]

    # -----------------------------------------------------
    # BƯỚC 3: CẮT VÙNG BIỂN SỐ
    # -----------------------------------------------------
    plate_crop = backend.crop_plate_region(
        image,
        selected_plate
    )

    if plate_crop.size == 0:
        return {
            "plate": "",
            "confidence": 0.0,
            "vehicle_type": None,
            "valid": False,
            "agree_count": 0,
            "annotated": annotated,
            "crop": None,
            "message": "Không thể cắt vùng biển số."
        }

    # -----------------------------------------------------
    # BƯỚC 4: GHÉP BIỂN SỐ VỚI PHƯƠNG TIỆN
    # -----------------------------------------------------
    matched_vehicle = backend.match_vehicle(
        selected_plate,
        vehicles
    )

    vehicle_type = (
        matched_vehicle["vehicle_type"]
        if matched_vehicle
        else None
    )

    # -----------------------------------------------------
    # BƯỚC 5: NHẬN DIỆN KÝ TỰ BẰNG EASYOCR
    # -----------------------------------------------------
    # Tên file debug
    debug_name = f"web_{datetime.now(VN_TZ):%Y%m%d_%H%M%S_%f}"

    ocr_log = StringIO()
    with redirect_stdout(StringIO()):
        ocr_result = backend.read_plate(
            reader,
            plate_crop,
            debug_dir=backend.OUTPUT_DIR,
            image_stem=debug_name
        )
    st.write("DEBUG ocr_result:", ocr_result)
    st.code(ocr_log.getvalue() or "(read_plate không in gì)")
    if isinstance(ocr_result, dict):
        plate = backend.format_plate_display(ocr_result.get("plate", "") or "")
        confidence = float(ocr_result.get("confidence", 0.0) or 0.0)
        valid = bool(ocr_result.get("valid", False))
        agree_count = int(ocr_result.get("agree_count", 0) or 0)
    else:
        raw_plate, raw_conf = ocr_result
        plate = backend.format_plate_display(raw_plate or "")
        confidence = float(raw_conf or 0.0)
        valid = False
        agree_count = 0

    # -----------------------------------------------------
    # BƯỚC 6: VẼ KHUNG NHẬN DIỆN
    # -----------------------------------------------------
    for vehicle in vehicles:
        vx1, vy1, vx2, vy2 = vehicle["box"]

        cv2.rectangle(
            annotated,
            (vx1, vy1),
            (vx2, vy2),
            (16, 185, 129),
            2
        )

        cv2.putText(
            annotated,
            vehicle["vehicle_type"],
            (vx1, max(24, vy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (16, 185, 129),
            2
        )

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (239, 68, 68),
        2
    )

    cv2.putText(
        annotated,
        plate if plate else "Khong doc duoc",
        (x1, max(24, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (239, 68, 68),
        2
    )

    return {
        "plate": plate,
        "confidence": confidence,
        "vehicle_type": vehicle_type,
        "valid": valid,
        "agree_count": agree_count,
        "annotated": annotated,
        "crop": plate_crop,
        "message": ""
    }


# =========================================================
# 6. ĐỌC DỮ LIỆU EXCEL
# =========================================================

def read_parking_excel():
    excel_path = backend.EXCEL_FILE

    if not excel_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_excel(excel_path)
    except Exception as exc:
        st.warning(
            f"Không đọc được file Excel: {exc}"
        )
        return pd.DataFrame()


# =========================================================
# 7. HIỂN THỊ BẢNG HTML
# Không sử dụng st.dataframe để tránh lỗi PyArrow
# =========================================================

def display_html_table(dataframe):
    if dataframe.empty:
        st.info("Không có dữ liệu phù hợp để hiển thị.")
        return

    headers = "".join(
        f"<th>{html.escape(str(col))}</th>" for col in dataframe.columns
    )

    rows = ""
    for _, row in dataframe.iterrows():
        cells = ""
        for col_name, value in row.items():
            val_str = "" if pd.isna(value) else html.escape(str(value))

            if col_name == "Trạng thái":
                if val_str == "Đang gửi":
                    cells += f'<td><span class="badge-active">● {val_str}</span></td>'
                elif val_str == "Đã ra":
                    cells += f'<td><span class="badge-done">✓ {val_str}</span></td>'
                else:
                    cells += f"<td>{val_str}</td>"
            elif col_name == "Biển số xe" and val_str:
                cells += f'<td><span class="plate-tag">{val_str}</span></td>'
            else:
                cells += f"<td>{val_str}</td>"

        rows += f"<tr>{cells}</tr>"

    table_html = f"""
    <div class="custom-table-wrap">
        <table class="custom-table">
            <thead><tr>{headers}</tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:
    st.title("🚗 Smart Parking")
    st.caption("Hệ thống quản lý bãi giữ xe thông minh")
    st.divider()

    st.markdown("**⚙️ Nghiệp vụ vận hành**")
    mode_label = st.radio(
        "Chọn nghiệp vụ",
        [
            "Xe vào bãi",
            "Xe ra bãi"
        ],
        label_visibility="collapsed"
    )

    mode = (
        "in"
        if mode_label == "Xe vào bãi"
        else "out"
    )

    st.divider()

    st.markdown("""
    <div class="sidebar-card">
        <div style="font-weight:700; margin-bottom:8px; font-size:15px;">💳 Biểu phí giữ xe</div>
        <div style="font-size:14px; margin-bottom:6px;">🛵 Xe máy: <b>5.000 VND/giờ</b></div>
        <div style="font-size:14px; margin-bottom:8px;">🚗 Ô tô: <b>15.000 VND/giờ</b></div>
        <div style="border-top:1px solid #334155; padding-top:8px; font-size:12px; color:#94a3b8; line-height:1.55;">
            • Miễn phí lưu bãi dưới 15 phút<br>
            • Áp dụng đơn giá theo block giờ (05 phút gia hạn mỗi lượt)
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🛠️ Thông tin cấu hình hệ thống"):
        st.caption(f"**Excel:** `{backend.EXCEL_FILE.name}`")
        st.caption(f"**Model xe:** `{backend.VEHICLE_MODEL.name}`")
        st.caption(f"**Model biển số:** `{backend.PLATE_MODEL.name}`")


# =========================================================
# 9. GIAO DIỆN CHÍNH VÀ THỐNG KÊ
# =========================================================

st.markdown("""
<div class="header-banner">
    <div class="main-title">Hệ thống quản lý bãi giữ xe thông minh</div>
    <div class="sub-title">YOLOv8 nhận diện phương tiện · EasyOCR đọc biển số tự động · Quản lý dữ liệu tập trung</div>
</div>
""", unsafe_allow_html=True)

df = read_parking_excel()
if not df.empty and "Trạng thái" in df.columns:
    active_count = int((df["Trạng thái"] == "Đang gửi").sum())
    exited_count = int((df["Trạng thái"] == "Đã ra").sum())
else:
    active_count = 0
    exited_count = 0
total_count = len(df)

k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(f"""
    <div class="kpi-card kpi-blue">
        <div>
            <div class="kpi-label">Xe đang gửi</div>
            <div class="kpi-value">{active_count}</div>
        </div>
        <div class="kpi-icon">🅿️</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card kpi-amber">
        <div>
            <div class="kpi-label">Tổng lượt ghi nhận</div>
            <div class="kpi-value">{total_count}</div>
        </div>
        <div class="kpi-icon">📊</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card kpi-green">
        <div>
            <div class="kpi-label">Lượt đã ra</div>
            <div class="kpi-value">{exited_count}</div>
        </div>
        <div class="kpi-icon">✅</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)


# =========================================================
# 10. KHU VỰC NHẬP ẢNH, CAMERA & NHẬN DIỆN (3 CỘT ĐỒNG BỘ)
# =========================================================

with st.container(border=True):
    st.markdown(
        f'<div class="section-header">📸 Trạm kiểm soát phương tiện — Đang chọn: '
        f'<span style="color:#2563eb;">{mode_label}</span></div>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # 10.1. CAMERA VÀ TẢI ẢNH
    # -----------------------------------------------------
    camera_tab, upload_tab = st.tabs(
        [
            "📷 Chụp bằng camera",
            "📁 Tải ảnh từ máy tính"
        ]
    )

    with camera_tab:
        camera_file = st.camera_input(
            "Chụp ảnh phương tiện và biển số",
            label_visibility="collapsed"
        )

    with upload_tab:
        upload_file = st.file_uploader(
            "Chọn ảnh phương tiện",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed"
        )

    # Ưu tiên ảnh chụp bằng camera nếu có.
    # Nếu không có ảnh camera thì sử dụng ảnh tải lên.
    source = (
        camera_file
        if camera_file is not None
        else upload_file
    )

    # -----------------------------------------------------
    # 10.2. KIỂM TRA ẢNH ĐẦU VÀO
    # -----------------------------------------------------
    if source is None:
        st.info(
            "💡 Vui lòng chụp ảnh bằng camera hoặc "
            "tải ảnh phương tiện lên để bắt đầu nhận diện."
        )
    else:
        try:
            source_bytes = source.getvalue()
            current_source_key = hashlib.sha256(
                source_bytes
            ).hexdigest()

            # Xóa kết quả nhận diện cũ nếu người dùng đổi ảnh
            if (
                st.session_state.get("parking_source")
                != current_source_key
            ):
                st.session_state.pop("parking_result", None)
                st.session_state.pop("parking_source", None)

            image = decode_image(source)

            col_in, col_det, col_form = st.columns(
                [1, 1.1, 0.95],
                gap="medium"
            )

            # =================================================
            # CỘT 1: ẢNH ĐẦU VÀO + NÚT NHẬN DIỆN
            # =================================================
            with col_in:
                st.markdown("**1. Ảnh đầu vào**")
                st.image(
                    convert_rgb(image),
                    use_container_width=True
                )

                run_analysis = st.button(
                    "🔍 Nhận diện xe và biển số",
                    type="primary",
                    use_container_width=True,
                    key="run_parking_analysis"
                )

                if run_analysis:
                    try:
                        vehicle_model, plate_model, reader = load_models()

                        with st.spinner("Đang chạy YOLOv8 và EasyOCR..."):
                            result = analyze_image(
                                image,
                                vehicle_model,
                                plate_model,
                                reader
                            )

                        st.session_state["parking_result"] = result
                        st.session_state["parking_source"] = current_source_key

                    except Exception as exc:
                        st.error(f"Lỗi khi nhận diện: {exc}")

            # =================================================
            # LẤY KẾT QUẢ NHẬN DIỆN ĐÃ LƯU
            # =================================================
            result = st.session_state.get("parking_result")
            has_valid_result = (
                result is not None
                and st.session_state.get("parking_source") == current_source_key
            )

            # =================================================
            # CỘT 2: KẾT QUẢ YOLO + ẢNH BIỂN SỐ
            # =================================================
            with col_det:
                st.markdown("**2. Kết quả dự đoán**")

                if not has_valid_result:
                    st.caption(
                        "Nhấn nút **Nhận diện xe và biển số** "
                        "ở cột bên trái để xem kết quả."
                    )
                else:
                    st.image(
                        convert_rgb(result["annotated"]),
                        caption="Khung nhận diện phương tiện & biển số",
                        use_container_width=True
                    )

                    if result.get("crop") is not None:
                        st.caption("Vùng biển số đã cắt:")
                        st.image(
                            convert_rgb(result["crop"]),
                            width=220
                        )

            # =================================================
            # CỘT 3: KIỂM TRA THÔNG TIN VÀ XÁC NHẬN
            # =================================================
            with col_form:
                st.markdown("**3. Xác nhận & Ghi nhận**")

                if not has_valid_result:
                    st.caption(
                        "Thông tin biển số và loại xe "
                        "sẽ hiển thị tại đây sau khi nhận diện."
                    )
                else:
                    if result.get("message"):
                        st.warning(result["message"])

                    confirmed_plate = st.text_input(
                        "Biển số xe (có thể sửa tay)",
                        value=result.get("plate") or "",
                        key=f"confirmed_plate_{current_source_key}"
                    )

                    confirmed_plate = backend.format_plate_display(
                        confirmed_plate
                    )

                    vehicle_options = [
                        "Xe máy",
                        "Ô tô"
                    ]

                    detected_type = result.get("vehicle_type")
                    default_index = (
                        vehicle_options.index(detected_type)
                        if detected_type in vehicle_options
                        else 0
                    )

                    confirmed_type = st.selectbox(
                        "Loại phương tiện",
                        vehicle_options,
                        index=default_index,
                        key=f"confirmed_type_{current_source_key}"
                    )

                    # if result.get("confidence") is not None:
                    #     try:
                    #         confidence = float(result["confidence"])
                    #         st.metric(
                    #             "Độ tin cậy OCR",
                    #             f"{confidence * 100:.1f}%"
                    #         )

                    #         is_reliable, reasons = backend.plate_is_reliable(result)
                    #         if not is_reliable and reasons:
                    #             st.warning(
                    #                 "Cảnh báo OCR: "
                    #                 + "; ".join(reasons)
                    #                 + ". Vui lòng kiểm tra kỹ trước khi xác nhận."
                    #             )
                    #     except (TypeError, ValueError):
                    #         pass

                    save_disabled = (
                        not confirmed_plate
                        or result.get("crop") is None
                    )

                    if st.button(
                        f"💾 Xác nhận {mode_label.lower()}",
                        type="primary",
                        disabled=save_disabled,
                        use_container_width=True,
                        key=f"save_parking_{mode}_{current_source_key}"
                    ):
                        try:
                            log_buffer = StringIO()

                            with redirect_stdout(log_buffer):
                                # Khi lưu bản ghi
                                backend.save_parking_record(
                                    plate=confirmed_plate,
                                    vehicle_type=confirmed_type,
                                    mode=mode,
                                    now=datetime.now(VN_TZ).replace(tzinfo=None)
                                )

                                

                            log_text = log_buffer.getvalue()

                            if (
                                "Đã lưu:" in log_text
                                or "Đã cập nhật:" in log_text
                            ):
                                st.success("Đã ghi nhận thành công vào Excel.")
                            elif "đang có phiên gửi mở" in log_text.lower():
                                st.warning(log_text.strip())
                            elif "không tìm thấy phiên gửi đang mở" in log_text.lower():
                                st.error(log_text.strip())
                            else:
                                st.info(log_text.strip() or "Đã xử lý yêu cầu.")

                            if log_text:
                                st.code(log_text)

                            st.rerun()

                        except Exception as exc:
                            st.error(f"Lỗi ghi nhận Excel: {exc}")

        except Exception as exc:
            st.error(f"Không xử lý được ảnh: {exc}")


# =========================================================
# 13. LỊCH SỬ GỬI XE
# =========================================================

with st.container(border=True):
    st.markdown('<div class="section-header">📋 Lịch sử gửi xe</div>', unsafe_allow_html=True)

    df = read_parking_excel()
    if df.empty:
        st.info("Chưa có dữ liệu gửi xe.")
    else:
        f1, f2, f3 = st.columns([1.2, 1.8, 1])
        with f1:
            status_filter = st.selectbox(
                "Lọc trạng thái",
                ["Tất cả", "Đang gửi", "Đã ra"],
                label_visibility="collapsed"
            )
        with f2:
            search_plate = st.text_input(
                "Tìm theo biển số",
                placeholder="🔍 Nhập biển số cần tìm...",
                label_visibility="collapsed"
            )
        with f3:
            if backend.EXCEL_FILE.exists():
                st.download_button(
                    "⬇️ Tải file Excel",
                    data=backend.EXCEL_FILE.read_bytes(),
                    file_name=backend.EXCEL_FILE.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

        view_df = df.copy()
        if status_filter != "Tất cả" and "Trạng thái" in view_df.columns:
            view_df = view_df[view_df["Trạng thái"] == status_filter]
        if search_plate and "Biển số xe" in view_df.columns:
            view_df = view_df[
                view_df["Biển số xe"].astype(str).str.contains(
                    search_plate.strip(), case=False, na=False
                )
            ]

        display_html_table(view_df)


# =========================================================
# 14. GHI CHÚ
# =========================================================

st.divider()

st.caption(
    "Lưu ý: Camera hiện tại chụp từng ảnh (snapshot), "
    "Vui lòng kiểm tra biển số trước khi xác nhận ghi nhận."
)

