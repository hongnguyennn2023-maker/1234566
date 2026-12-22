import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Khung & Vì kèo 2D (MVP)", layout="wide")
st.title("Tính sơ bộ khung, vì kèo & mái sảnh Consol 2D")
st.caption("Bản MVP hỗ trợ tính toán nội bộ; liên kết bán cứng/khớp chỉ là mô hình hóa độ cứng xoay tương đương.")

ROOF_TYPES = {
    "Tôn thép thường (1 lớp)": 78.5,
    "Tôn PU cách nhiệt (ước tính kèm xốp)": 0.12,
    "Kính cường lực / Kính dán": 25.0,
    "Tấm Polycarbonate": 12.0,
}

BASE_JOINT_PRESETS = {
    "Ngàm - Hàn kín / Chôn BTCT": ("fixed", 1.0),
    "Ngàm - Bản đế dày + bu lông neo nhiều hàng": ("fixed", 1.0),
    "Bán cứng - Bản đế + bu lông neo": ("semi", 0.30),
    "Khớp - Bản đế + bu lông neo cụm sát tim": ("pinned", 0.0),
}

EAVE_JOINT_PRESETS = {
    "Cứng (Hàn kín / Mặt bích bu lông dày)": 1.0,
    "Bán cứng (Bu lông bản mã)": 0.25,
    "Khớp (Tai treo / Bu lông 1 hàng)": 1e-4,
}

WEB_JOINT_PRESETS = {
    "Khớp 2 đầu (bu lông / bản mã)": 1e-5,
    "Bán cứng (hàn / bu lông có độ cứng xoay)": 0.15,
    "Hàn cứng (liên kết nút kín)": 1.0,
}

def calc_section_props(kind, **params):
    if kind == "Ống tròn (D x t)":
        D = float(params["D_mm"])
        t = min(float(params["t_mm"]), D / 2.01)
        d_in = max(0.0, D - 2.0 * t)
        A_mm2 = math.pi / 4.0 * (D**2 - d_in**2)
        I_mm4 = math.pi / 64.0 * (D**4 - d_in**4)
        W_mm3 = I_mm4 / max(D / 2.0, 1e-6)
        return {"name": f"D{D:g}x{t:g}", "area_cm2": A_mm2/100, "ix_cm4": I_mm4/1e4, "wx_cm3": W_mm3/1e3}
    if kind == "Hộp chữ nhật (B x H x t)":
        B = float(params["B_mm"])
        H = float(params["H_mm"])
        t = min(float(params["t_mm"]), B / 2.01, H / 2.01)
        b_in = max(0.0, B - 2*t)
        h_in = max(0.0, H - 2*t)
        A_mm2 = B*H - b_in*h_in
        I_mm4 = (B*H**3 - b_in*h_in**3) / 12.0
        W_mm3 = I_mm4 / max(H / 2.0, 1e-6)
        return {"name": f"{B:g}x{H:g}x{t:g}", "area_cm2": A_mm2/100, "ix_cm4": I_mm4/1e4, "wx_cm3": W_mm3/1e3}
    if kind == "Thép góc đều cạnh (V b x t)":
        b = float(params["b_mm"])
        t = min(float(params["t_mm"]), b * 0.45)
        A_mm2 = max((2*b - t) * t, 1e-6)
        y_bar = (b**2 * t + t**2 * (b - t)) / (2 * A_mm2)
        I_mm4 = (t * (b - y_bar)**3 + b * y_bar**3 - (b - t) * (y_bar - t)**3) / 3.0
        W_mm3 = I_mm4 / max(y_bar, b - y_bar, 1e-6)
        return {"name": f"V{b:g}x{t:g}", "area_cm2": A_mm2/100, "ix_cm4": I_mm4/1e4, "wx_cm3": W_mm3/1e3}
    return {
        "name": params.get("custom_name") or "Custom",
        "area_cm2": float(params["area_cm2"]),
        "ix_cm4": float(params["ix_cm4"]),
        "wx_cm3": float(params["wx_cm3"]),
    }

def section_ui(title, default_kind, default_vals, prefix, expanded=False):
    with st.expander(title, expanded=expanded):
        opts = ["Ống tròn (D x t)", "Hộp chữ nhật (B x H x t)", "Thép góc đều cạnh (V b x t)", "Nhập tay A, Ix, Wx"]
        kind = st.selectbox("Dạng tiết diện", opts, index=opts.index(default_kind), key=f"{prefix}_k")
        if kind == "Ống tròn (D x t)":
            c1, c2 = st.columns(2)
            D = c1.number_input("D (mm)", 10.0, 1200.0, float(default_vals.get("D_mm", 219.0)), 1.0, key=f"{prefix}_D")
            t = c2.number_input("t (mm)", 0.5, 100.0, float(default_vals.get("t_mm", 5.0)), 0.1, key=f"{prefix}_t1")
            sec = calc_section_props(kind, D_mm=D, t_mm=t)
        elif kind == "Hộp chữ nhật (B x H x t)":
            c1, c2, c3 = st.columns(3)
            B = c1.number_input("B (mm)", 10.0, 1000.0, float(default_vals.get("B_mm", 200.0)), 5.0, key=f"{prefix}_B")
            H = c2.number_input("H (mm)", 10.0, 1200.0, float(default_vals.get("H_mm", 300.0)), 5.0, key=f"{prefix}_H")
            t = c3.number_input("t (mm)", 0.5, 80.0, float(default_vals.get("t_mm", 4.0)), 0.2, key=f"{prefix}_t2")
            sec = calc_section_props(kind, B_mm=B, H_mm=H, t_mm=t)
        elif kind == "Thép góc đều cạnh (V b x t)":
            c1, c2 = st.columns(2)
            b = c1.number_input("Cạnh V (mm)", 20.0, 250.0, float(default_vals.get("b_mm", 63.0)), 1.0, key=f"{prefix}_b")
            t = c2.number_input("Dày t (mm)", 2.0, 30.0, float(default_vals.get("t_mm", 6.0)), 0.5, key=f"{prefix}_t3")
            sec = calc_section_props(kind, b_mm=b, t_mm=t)
        else:
            name = st.text_input("Tên", default_vals.get("name", "Custom"), key=f"{prefix}_n")
            c1, c2, c3 = st.columns(3)
            A = c1.number_input("A (cm²)", 0.1, 5000.0, float(default_vals.get("area_cm2", 20.0)), key=f"{prefix}_A")
            Ix = c2.number_input("Ix (cm⁴)", 0.1, 500000.0, float(default_vals.get("ix_cm4", 500.0)), key=f"{prefix}_Ix")
            Wx = c3.number_input("Wx (cm³)", 0.1, 50000.0, float(default_vals.get("wx_cm3", 50.0)), key=f"{prefix}_Wx")
            sec = calc_section_props(kind, custom_name=name, area_cm2=A, ix_cm4=Ix, wx_cm3=Wx)
        st.caption(f"**{sec['name']}** | A={sec['area_cm2']:.2f} cm² | Ix={sec['ix_cm4']:.1f} cm⁴")
        return sec

with st.sidebar:
    st.header("1. Loại kết cấu & Hình học")
    struct_type = st.selectbox(
        "Loại kết cấu",
        [
            "Dầm / Khung 1 thanh (nhà xưởng nhỏ)",
            "Mái sảnh Consol (có thanh chống)",
            "Vì kèo chữ A (tam giác)",
            "Vì kèo vòm giàn (cung)",
        ],
    )
    height_H = st.number_input("Chiều cao cột H (m)", 1.5, 15.0, 2.90, 0.1)
    frame_spacing_B = st.number_input("Bước khung B (m)", 0.5, 15.0, 4.0, 0.5)
    fy_mpa = st.number_input("Cường độ thép Ry/fy (MPa)", 180.0, 450.0, 240.0, 5.0)

    # Tham số riêng theo từng loại kết cấu (chỉ hiện đúng thứ cần)
    if struct_type == "Dầm / Khung 1 thanh (nhà xưởng nhỏ)":
        span_L = st.number_input("Nhịp L (m)", 1.5, 40.0, 6.0, 0.5)
        ridge_rise = 0.0
        n_panels_half = 1
        has_strut = False
        has_truss_webs = False
        strut_drop, strut_reach = 0.0, 0.0

    elif struct_type == "Mái sảnh Consol (có thanh chống)":
        span_L = st.number_input("Tầm vươn Consol L (m)", 0.8, 12.0, 4.80, 0.2)
        ridge_rise = st.number_input("Độ vồng đầu vươn f (m)", 0.0, 4.0, 0.60, 0.1)
        n_panels_half = st.slider("Số đốt dầm vươn", 2, 8, 4)
        has_strut = st.checkbox("Có thanh chống xiên", value=True)
        if has_strut:
            strut_drop = st.number_input("Chân chống hạ xuống cột (m)", 0.4, max(0.5, height_H - 0.3), min(1.2, height_H * 0.4), 0.1)
            strut_reach = st.slider("Đầu chống bám ra (% tầm vươn)", 0.25, 0.85, 0.55, 0.05)
        else:
            strut_drop, strut_reach = 0.0, 0.0
        has_truss_webs = False

    else:  # Vì kèo chữ A hoặc Vòm giàn
        span_L = st.number_input("Nhịp L (m)", 2.0, 40.0, 8.78, 0.2)
        ridge_rise = st.number_input("Chiều cao đỉnh / độ vồng f (m)", 0.3, 10.0, 1.70, 0.1)
        n_panels_half = st.slider("Số khoang mỗi nửa nhịp", 1, 6, 2)
        has_strut = False
        has_truss_webs = True
        strut_drop, strut_reach = 0.0, 0.0

    st.header("2. Liên kết")
    base_joint_name = st.selectbox("Liên kết chân cột", list(BASE_JOINT_PRESETS.keys()), index=0)
    base_mode, base_ratio = BASE_JOINT_PRESETS[base_joint_name]
    if base_mode == "semi":
        base_ratio = st.slider("Độ cứng xoay chân cột (hệ số * EI/H)", 0.05, 2.0, 0.30, 0.05)

    eave_joint_name = st.selectbox("Liên kết đỉnh cột – kèo/dầm", list(EAVE_JOINT_PRESETS.keys()), index=0)
    eave_factor = EAVE_JOINT_PRESETS[eave_joint_name]

    if has_strut or has_truss_webs:
        web_joint_name = st.selectbox("Liên kết thanh chống / bụng", list(WEB_JOINT_PRESETS.keys()), index=0)
        web_factor = WEB_JOINT_PRESETS[web_joint_name]
    else:
        web_factor = 1.0

    st.header("3. Tải trọng (tự tính)")
    roof_name = st.selectbox("Loại mái", list(ROOF_TYPES.keys()))
    roof_thick_mm = st.number_input("Độ dày mái (mm)", 0.2, 50.0, 0.45, 0.05)
    g_roof_m2 = (0.08 + 0.0004*roof_thick_mm) if "PU" in roof_name else (roof_thick_mm/1000)*ROOF_TYPES[roof_name]
    purlin_spacing = st.number_input("Bước xà gồ (m)", 0.3, 3.0, 1.0, 0.1)
    purlin_sec = section_ui("Xà gồ", "Hộp chữ nhật (B x H x t)", {"B_mm": 40, "H_mm": 80, "t_mm": 1.8}, "pur")
    g_purlin_m2 = ((purlin_sec["area_cm2"]*1e-4)*78.5) / purlin_spacing
    live_m2 = st.number_input("Hoạt tải mái (kN/m²)", 0.0, 2.0, 0.30, 0.05)
    q_beam = (1.05*(g_roof_m2 + g_purlin_m2) + 1.30*live_m2) * frame_spacing_B

    w0 = st.number_input("Áp lực gió W0 (kN/m²)", 0.2, 3.0, 0.95, 0.05)
    h_wind = 1.20 * w0 * 0.85 * 0.80 * frame_spacing_B
    st.caption(f"q mái = **{q_beam:.2f} kN/m** | Gió cột = **{h_wind:.2f} kN/m**")

    st.header("4. Tiết diện cấu kiện")
    col_sec = section_ui("Cột", "Ống tròn (D x t)", {"D_mm": 219, "t_mm": 6.0}, "col", expanded=True)

    if struct_type == "Dầm / Khung 1 thanh (nhà xưởng nhỏ)":
        top_sec = section_ui("Dầm ngang (I/H/Hộp)", "Hộp chữ nhật (B x H x t)", {"B_mm": 200, "H_mm": 300, "t_mm": 4.0}, "top", expanded=True)
        bot_sec = top_sec
        web_sec = top_sec
    elif struct_type == "Mái sảnh Consol (có thanh chống)":
        top_sec = section_ui("Dầm Consol", "Hộp chữ nhật (B x H x t)", {"B_mm": 120, "H_mm": 200, "t_mm": 4.0}, "top", expanded=True)
        bot_sec = top_sec
        web_sec = section_ui("Thanh chống xiên", "Ống tròn (D x t)", {"D_mm": 90, "t_mm": 3.0}, "web", expanded=has_strut) if has_strut else top_sec
    else:
        top_sec = section_ui("Cánh thượng", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "top", expanded=True)
        bot_sec = section_ui("Cánh hạ", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "bot")
        web_sec = section_ui("Thanh bụng (đứng/chéo)", "Thép góc đều cạnh (V b x t)", {"b_mm": 50, "t_mm": 5.0}, "web")

def build_model():
    elems = []
    if struct_type == "Mái sảnh Consol (có thanh chống)":
        z_brace = max(0.3, min(height_H - 0.2, height_H - strut_drop)) if has_strut else height_H * 0.5
        nodes = [[0.0, 0.0], [0.0, z_brace], [0.0, height_H]]
        elems.append((0, 1, col_sec, "Cột dưới", 1.0, 0.0, -h_wind*1e3))
        elems.append((1, 2, col_sec, "Cột trên", 1.0, 0.0, -h_wind*1e3))

        n = n_panels_half
        beam_ids = [2]
        for i in range(1, n + 1):
            t_ratio = i / n
            nodes.append([span_L * t_ratio, height_H + ridge_rise * math.sin(0.5 * math.pi * t_ratio)])
            beam_ids.append(len(nodes) - 1)

        for i in range(n):
            n_a, n_b = beam_ids[i], beam_ids[i + 1]
            dx = nodes[n_b][0] - nodes[n_a][0]
            dz = nodes[n_b][1] - nodes[n_a][1]
            seg_len = max(math.hypot(dx, dz), 1e-6)
            q_seg = -q_beam * (dx / seg_len) * 1e3
            elems.append((n_a, n_b, top_sec, "Dầm Consol", eave_factor if i == 0 else 1.0, 0.0, q_seg))

        if has_strut:
            brace_idx = max(1, min(n - 1, int(round(n * strut_reach))))
            elems.append((1, beam_ids[brace_idx], web_sec, "Thanh chống", web_factor, 0.0, 0.0))
        return np.array(nodes), elems, [0], beam_ids[-1]

    nodes = [[0.0, 0.0], [0.0, height_H], [span_L, 0.0], [span_L, height_H]]
    elems.append((0, 1, col_sec, "Cột trái", 1.0, 0.0, -h_wind*1e3))
    elems.append((2, 3, col_sec, "Cột phải", 1.0, 0.0, 0.0))

    if struct_type == "Dầm / Khung 1 thanh (nhà xưởng nhỏ)":
        elems.append((1, 3, top_sec, "Dầm ngang", eave_factor, 0.0, -q_beam*1e3))
        return np.array(nodes), elems, [0, 2], 1

    n = n_panels_half
    top_ids, bot_ids = [], []
    for i in range(2*n + 1):
        x = span_L * i / (2*n)
        t_ratio = abs(i - n) / n
        z_top = height_H + ridge_rise * (1.0 - t_ratio if "chữ A" in struct_type else math.sqrt(max(0.0, 1.0 - t_ratio**2)))
        nodes.append([x, z_top])
        top_ids.append(len(nodes) - 1)

    for i in range(2*n + 1):
        nodes.append([span_L * i / (2*n), height_H])
        bot_ids.append(len(nodes) - 1)

    elems.append((1, top_ids[0], top_sec, "Nút cột-kèo trái", eave_factor, 0.0, 0.0))
    elems.append((3, top_ids[-1], top_sec, "Nút cột-kèo phải", eave_factor, 0.0, 0.0))

    for i in range
