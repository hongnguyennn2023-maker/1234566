import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Khung & Vì kèo 2D (MVP)", layout="wide")
st.title("Tính sơ bộ khung & vì kèo 2D (Python + Streamlit)")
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
    "Bán cứng - Bản đế + bu lông neo (30% EI cột)": ("semi", 0.30),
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
        d_in = D - 2.0 * t
        A_mm2 = math.pi / 4.0 * (D**2 - d_in**2)
        I_mm4 = math.pi / 64.0 * (D**4 - d_in**4)
        W_mm3 = I_mm4 / (D / 2.0)
        return {"name": f"D{D:g}x{t:g}", "area_cm2": A_mm2/100, "ix_cm4": I_mm4/1e4, "wx_cm3": W_mm3/1e3}
    if kind == "Hộp chữ nhật (B x H x t)":
        B = float(params["B_mm"])
        H = float(params["H_mm"])
        t = min(float(params["t_mm"]), B / 2.01, H / 2.01)
        b_in, h_in = B - 2*t, H - 2*t
        A_mm2 = B*H - b_in*h_in
        I_mm4 = (B*H**3 - b_in*h_in**3) / 12.0
        W_mm3 = I_mm4 / (H / 2.0)
        return {"name": f"{B:g}x{H:g}x{t:g}", "area_cm2": A_mm2/100, "ix_cm4": I_mm4/1e4, "wx_cm3": W_mm3/1e3}
    if kind == "Thép góc đều cạnh (V b x t)":
        b = float(params["b_mm"])
        t = min(float(params["t_mm"]), b * 0.45)
        A_mm2 = (2*b - t) * t
        y_bar = (b**2 * t + t**2 * (b - t)) / (2 * A_mm2)
        I_mm4 = (t * (b - y_bar)**3 + b * y_bar**3 - (b - t) * (y_bar - t)**3) / 3.0
        W_mm3 = I_mm4 / max(y_bar, b - y_bar)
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
    st.header("1. Dạng hệ kết cấu")
    truss_type = st.selectbox(
        "Loại kết cấu",
        ["Khung dầm đặc (1 thanh)", "Vì kèo chữ A (tam giác)", "Vì kèo vòm giàn (cung)"],
    )
    span_L = st.number_input("Nhịp L (m)", 2.0, 40.0, 8.78, 0.2)
    height_H = st.number_input("Chiều cao cột H (m)", 1.5, 15.0, 2.86, 0.1)
    ridge_rise = st.number_input("Chiều cao đỉnh / độ vồng kèo f (m)", 0.2, 10.0, 1.70, 0.1)
    n_panels_half = st.slider("Số khoang mỗi nửa nhịp", 1, 6, 2)
    frame_spacing_B = st.number_input("Bước khung B (m)", 0.5, 15.0, 4.0, 0.5)
    fy_mpa = st.number_input("Cường độ thép Ry/fy (MPa)", 180.0, 450.0, 240.0, 5.0)

    st.header("2. Liên kết cấu kiện")
    base_joint_name = st.selectbox("Liên kết chân cột", list(BASE_JOINT_PRESETS.keys()), index=0)
    base_mode, base_ratio = BASE_JOINT_PRESETS[base_joint_name]
    if base_mode == "semi":
        base_ratio = st.slider("Độ cứng xoay chân cột (hệ số * EI/H)", 0.05, 2.0, 0.30, 0.05)

    eave_joint_name = st.selectbox("Liên kết đỉnh cột – kèo/dầm", list(EAVE_JOINT_PRESETS.keys()), index=0)
    eave_factor = EAVE_JOINT_PRESETS[eave_joint_name]

    web_joint_name = st.selectbox("Liên kết thanh bụng vì kèo", list(WEB_JOINT_PRESETS.keys()), index=0)
    web_factor = WEB_JOINT_PRESETS[web_joint_name]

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
    top_sec = section_ui("Cánh thượng / Dầm", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "top", expanded=True)
    bot_sec = section_ui("Cánh hạ / Giằng dưới", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "bot")
    web_sec = section_ui("Thanh bụng (chéo/đứng)", "Thép góc đều cạnh (V b x t)", {"b_mm": 50, "t_mm": 5.0}, "web")

def build_model():
    nodes = [[0.0, 0.0], [0.0, height_H], [span_L, 0.0], [span_L, height_H]]
    elems = [
        (0, 1, col_sec, "Cột trái", 1.0, 0.0, -h_wind*1e3),
        (2, 3, col_sec, "Cột phải", 1.0, 0.0, 0.0),
    ]

    if truss_type == "Khung dầm đặc (1 thanh)":
        elems.append((1, 3, top_sec, "Dầm ngang", eave_factor, 0.0, -q_beam*1e3))
        return np.array(nodes), elems

    n = n_panels_half
    top_ids, bot_ids = [], []
    for i in range(2*n + 1):
        x = span_L * i / (2*n)
        t_ratio = abs(i - n) / n
        if truss_type == "Vì kèo chữ A (tam giác)":
            z_top = height_H + ridge_rise * (1.0 - t_ratio)
        else:
            z_top = height_H + ridge_rise * math.sqrt(max(0.0, 1.0 - t_ratio**2))
        nodes.append([x, z_top])
        top_ids.append(len(nodes) - 1)

    for i in range(2*n + 1):
        x = span_L * i / (2*n)
        nodes.append([x, height_H])
        bot_ids.append(len(nodes) - 1)

    elems.append((1, top_ids[0], top_sec, "Liên kết cột-kèo", eave_factor, 0.0, 0.0))
    elems.append((3, top_ids[-1], top_sec, "Liên kết cột-kèo", eave_factor, 0.0, 0.0))

    for i in range(2*n):
        dx = nodes[top_ids[i+1]][0] - nodes[top_ids[i]][0]
        dz = nodes[top_ids[i+1]][1] - nodes[top_ids[i]][1]
        seg_len = math.hypot(dx, dz)
        q_seg = -q_beam * (dx / max(seg_len, 1e-6)) * 1e3
        elems.append((top_ids[i], top_ids[i+1], top_sec, "Cánh thượng", 1.0, 0.0, q_seg))

    for i in range(2*n):
        elems.append((bot_ids[i], bot_ids[i+1], bot_sec, "Cánh hạ", 1.0, 0.0, 0.0))

    for i in range(2*n + 1):
        elems.append((bot_ids[i], top_ids[i], web_sec, "Thanh đứng", web_factor, 0.0, 0.0))
    for i in range(n):
        elems.append((bot_ids[i], top_ids[i+1], web_sec, "Thanh chéo", web_factor, 0.0, 0.0))
    for i in range(n, 2*n):
        elems.append((bot_ids[i+1], top_ids[i], web_sec, "Thanh chéo", web_factor, 0.0, 0.0))

    return np.array(nodes), elems

def solve_frame(nodes, elems):
    E = 2.1e11
    dof = 3 * len(nodes)
    K = np.zeros((dof, dof))
    F = np.zeros(dof)
    cache = []

    for n1, n2, sec, role, stiff_factor, q_ax, q_perp in elems:
        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]
        dx, dy = x2 - x1, y2 - y1
        Le = math.hypot(dx, dy)
        c, s = dx / Le, dy / Le
        A = sec["area_cm2"] * 1e-4
        I = sec["ix_cm4"] * 1e-8

        k1 = E * A / Le
        I_eff = I * stiff_factor
        k2, k3, k4, k5 = 12*E*I_eff/Le**3, 6*E*I_eff/Le**2, 4*E*I_eff/Le, 2*E*I_eff/Le

        kl = np.array([
            [ k1,  0,   0, -k1,  0,   0],
            [  0, k2,  k3,   0, -k2,  k3],
            [  0, k3,  k4,   0, -k3,  k5],
            [-k1,  0,   0,  k1,  0,   0],
            [  0,-k2, -k3,   0, k2, -k3],
            [  0, k3,  k5,   0, -k3,  k4],
        ])
        T = np.array([
            [ c, s, 0, 0, 0, 0],
            [-s, c, 0, 0, 0, 0],
            [ 0, 0, 1, 0, 0, 0],
            [ 0, 0, 0, c, s, 0],
            [ 0, 0, 0,-s, c, 0],
            [ 0, 0, 0, 0, 0, 1],
        ])
        fe_l = np.array([q_ax*Le/2, q_perp*Le/2, q_perp*Le**2/12, q_ax*Le/2, q_perp*Le/2, -q_perp*Le**2/12])
        kg = T.T @ kl @ T
        fg = T.T @ fe_l
        idx = [3*n1, 3*n1+1, 3*n1+2, 3*n2, 3*n2+1, 3*n2+2]
        for i in range(6):
            F[idx[i]] -= fg[i]
            for j in range(6):
                K[idx[i], idx[j]] += kg[i, j]
        cache.append((role, sec, Le, kl, T, fe_l, idx))

    # Gối chân cột trái (nút 0) và phải (nút 2)
    fixed_dofs = [0, 1, 6, 7]
    if base_mode == "fixed":
        fixed_dofs += [2, 8]
    elif base_mode == "semi":
        I_col = col_sec["ix_cm4"] * 1e-8
        k_rot = base_ratio * E * I_col / max(height_H, 0.5)
        K[2, 2] += k_rot
        K[8, 8] += k_rot

    free_dofs = [i for i in range(dof) if i not in fixed_dofs]
    u = np.zeros(dof)
    u[free_dofs] = np.linalg.solve(K[np.ix_(free_dofs, free_dofs)], F[free_dofs])
    R = K @ u + F

    rows = []
    for role, sec, Le, kl, T, fe_l, idx in cache:
        fl = kl @ (T @ u[idx]) + fe_l
        N_kN = max(abs(fl[0]), abs(fl[3])) / 1e3
        M_kNm = max(abs(fl[2]), abs(fl[5])) / 1e3
        A = sec["area_cm2"] * 1e-4
        W = max(sec["wx_cm3"] * 1e-6, 1e-9)
        sigma_mpa = (N_kN*1e3/A + M_kNm*1e3/W) / 1e6
        ratio = sigma_mpa / (0.9 * fy_mpa)
        rows.append({
            "Nhóm": role,
            "Tiết diện": sec["name"],
            "L (m)": round(Le, 2),
            "N_max (kN)": round(N_kN, 2),
            "M_max (kN.m)": round(M_kNm, 2),
            "Tỷ số": round(ratio, 2),
            "Trạng thái": "ĐẠT" if ratio <= 1.0 else "KHÔNG ĐẠT",
        })
    return u, R, pd.DataFrame(rows)

nodes, elems = build_model()
u, R, df_res = solve_frame(nodes, elems)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Chuyển vị ngang đỉnh cột (mm)", f"{max(abs(u[3]), abs(u[9]))*1e3:.1f}")
c2.metric("Phản lực đứng chân cột (kN)", f"{abs(R[1])/1e3:.1f} / {abs(R[7])/1e3:.1f}")
c3.metric("Mô-men chân cột (kN.m)", f"{abs(R[2])/1e3:.1f} / {abs(R[8])/1e3:.1f}")
c4.metric("Tỷ số lớn nhất", f"{df_res['Tỷ số'].max():.2f}")

scale = st.slider("Hệ số phóng đại biến dạng", 5, 200, 40)
fig, ax = plt.subplots(figsize=(10, 4.5))
for n1, n2, *_ in elems:
    ax.plot([nodes[n1,0], nodes[n2,0]], [nodes[n1,1], nodes[n2,1]], "--", color="gray", lw=1)
    x1d, y1d = nodes[n1,0] + u[3*n1]*scale, nodes[n1,1] + u[3*n1+1]*scale
    x2d, y2d = nodes[n2,0] + u[3*n2]*scale, nodes[n2,1] + u[3*n2+1]*scale
    ax.plot([x1d, x2d], [y1d, y2d], "-", color="#1f77b4", lw=2)
ax.set_aspect("equal", adjustable="datalim")
ax.grid(True, linestyle=":")
ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)")
st.pyplot(fig)

st.dataframe(df_res, use_container_width=True)

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as w:
    df_res.to_excel(w, sheet_name="Ket_qua", index=False)
st.download_button("Tải Excel (.xlsx)", buf.getvalue(), "ket_qua_vi_keo.xlsx")
