import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Khung thép 2D - TCVN 5575:2024 (MVP)", layout="wide")
st.title("Tính sơ bộ khung cổng / mái che 2D (Python + Streamlit)")
st.caption("Lưu ý: Bản MVP hỗ trợ tính toán nội bộ, chưa thay thế hồ sơ pháp lý ký duyệt.")

@st.cache_data
def load_catalog():
    return pd.read_csv("steel_catalog.csv")

catalog = load_catalog()

# Khối lượng riêng vật liệu mái (kN/m3)
ROOF_TYPES = {
    "Tôn thép thường (1 lớp)": 78.5,
    "Tôn PU cách nhiệt (ước tính kèm xốp)": 0.12,   # sẽ xử lý riêng theo dạng kN/m2
    "Kính cường lực / Kính dán": 25.0,
    "Tấm Polycarbonate": 12.0,
}

with st.sidebar:
    st.header("1. Thông số hình học")
    span_L = st.number_input("Nhịp khung L (m)", min_value=1.0, max_value=40.0, value=4.0, step=0.5)
    height_H = st.number_input("Chiều cao cột H (m)", min_value=1.5, max_value=15.0, value=3.1, step=0.2)
    frame_spacing_B = st.number_input("Bước khung B (m) - khoảng cách 2 khung", min_value=0.5, max_value=15.0, value=4.0, step=0.5)
    support_type = st.selectbox("Liên kết chân cột", ["Ngàm (Fixed)", "Khớp (Pinned)"])
    fy_mpa = st.number_input("Cường độ chảy thép Ry/fy (MPa)", value=240.0, step=5.0)

    st.header("2. Tải trọng lên dầm (tự tính)")
    with st.expander("Cấu tạo mái & Xà gồ", expanded=True):
        roof_name = st.selectbox("Loại mái", list(ROOF_TYPES.keys()), index=0)
        roof_thick_mm = st.number_input("Độ dày mái (mm)", min_value=0.2, max_value=50.0, value=0.45, step=0.05)

        if roof_name == "Tôn PU cách nhiệt (ước tính kèm xốp)":
            # Ước tính tôn 2 lớp + lớp PU theo bề dày
            g_roof_m2 = 0.08 + 0.0004 * roof_thick_mm  # kN/m2
        else:
            g_roof_m2 = (roof_thick_mm / 1000.0) * ROOF_TYPES[roof_name]  # kN/m2

        purlin_sec_name = st.selectbox("Tiết diện xà gồ", catalog["name"].tolist(), index=0)
        purlin_spacing = st.number_input("Bước xà gồ a (m)", min_value=0.3, max_value=3.0, value=1.0, step=0.1)

        # Trọng lượng bản thân xà gồ từ diện tích catalog (7850 kg/m3 ~ 78.5 kN/m3)
        purlin_row = catalog[catalog["name"] == purlin_sec_name].iloc[0]
        g_purlin_per_m = (purlin_row["area_cm2"] * 1e-4) * 78.5  # kN/m
        g_purlin_m2 = g_purlin_per_m / purlin_spacing  # kN/m2

        live_load_m2 = st.number_input("Hoạt tải sửa chữa mái (kN/m²)", min_value=0.0, max_value=2.0, value=0.30, step=0.05)
        gamma_g = st.number_input("Hệ số tin cậy tĩnh tải (γg)", value=1.05, step=0.05)
        gamma_p = st.number_input("Hệ số tin cậy hoạt tải (γp)", value=1.30, step=0.05)

        q_dead_m2 = g_roof_m2 + g_purlin_m2
        q_beam = (gamma_g * q_dead_m2 + gamma_p * live_load_m2) * frame_spacing_B  # kN/m

        st.caption(
            f"• Mái: **{g_roof_m2:.3f}** kN/m²  \n"
            f"• Xà gồ ({purlin_sec_name}): **{g_purlin_m2:.3f}** kN/m²  \n"
            f"• Tổng tĩnh tải: **{q_dead_m2:.3f}** kN/m²  \n"
            f"👉 **Tải phân bố lên dầm q = {q_beam:.2f} kN/m**"
        )

    st.header("3. Tải gió ngang (tự tính)")
    with st.expander("Thông số gió", expanded=True):
        w0 = st.number_input("Áp lực gió vùng W0 (kN/m²)", min_value=0.2, max_value=3.0, value=0.95, step=0.05)
        k_z = st.number_input("Hệ số chiều cao & địa hình k(z)", value=0.85, step=0.05)
        c_wind = st.number_input("Hệ số khí động c (đón gió ~0.8)", value=0.80, step=0.05)
        gamma_w = st.number_input("Hệ số tin cậy gió (γf)", value=1.20, step=0.05)

        h_wind = gamma_w * w0 * k_z * c_wind * frame_spacing_B  # kN/m
        st.caption(f"👉 **Tải gió ngang lên cột = {h_wind:.2f} kN/m**")

    st.header("4. Chọn tiết diện khung (Catalog)")
    col_sec_name = st.selectbox("Tiết diện cột", catalog["name"].tolist(), index=7)
    beam_sec_name = st.selectbox("Tiết diện dầm", catalog["name"].tolist(), index=2)

col_row = catalog[catalog["name"] == col_sec_name].iloc[0]
beam_row = catalog[catalog["name"] == beam_sec_name].iloc[0]

# Quy đổi sang hệ SI chuẩn nội bộ: m, kN, Pa
E = 2.1e11  # Pa

def frame_2d_solve(L, H, q, hw, sec_col, sec_beam, fixed_base=True):
    nodes = np.array([[0.0, 0.0], [0.0, H], [L, H], [L, 0.0]])
    elements = [
        (0, 1, sec_col, 0.0, hw),     # Cột trái (tải ngang hw)
        (1, 2, sec_beam, q, 0.0),     # Dầm ngang (tải đứng q)
        (2, 3, sec_col, 0.0, 0.0),    # Cột phải
    ]
    dof = 3 * len(nodes)
    K = np.zeros((dof, dof))
    F = np.zeros(dof)

    elem_cache = []
    for n1, n2, row, q_local, q_perp in elements:
        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]
        dx, dy = x2 - x1, y2 - y1
        Le = np.hypot(dx, dy)
        c, s = dx / Le, dy / Le

        A = row["area_cm2"] * 1e-4
        I = row["ix_cm4"] * 1e-8

        k1 = E * A / Le
        k2 = 12 * E * I / (Le**3)
        k3 = 6 * E * I / (Le**2)
        k4 = 4 * E * I / Le
        k5 = 2 * E * I / Le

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

        fe_l = np.array([
            q_local * Le / 2,
            q_perp * Le / 2,
            q_perp * (Le**2) / 12,
            q_local * Le / 2,
            q_perp * Le / 2,
            -q_perp * (Le**2) / 12,
        ])

        kg = T.T @ kl @ T
        fg = T.T @ fe_l

        idx = [3*n1, 3*n1+1, 3*n1+2, 3*n2, 3*n2+1, 3*n2+2]
        for i in range(6):
            F[idx[i]] -= fg[i]
            for j in range(6):
                K[idx[i], idx[j]] += kg[i, j]

        elem_cache.append((n1, n2, Le, c, s, kl, T, fe_l, idx))

    fixed_dofs = [0, 1, 9, 10]  # ux, uy ở nút 0 (chân trái) và nút 3 (chân phải)
    if fixed_base:
        fixed_dofs += [2, 11]   # rz ở nút 0 và nút 3

    free_dofs = [i for i in range(dof) if i not in fixed_dofs]
    u = np.zeros(dof)
    u[free_dofs] = np.linalg.solve(K[np.ix_(free_dofs, free_dofs)], F[free_dofs])
    R = K @ u + F

    results = []
    names = ["Cột trái", "Dầm ngang", "Cột phải"]
    for idx_e, (n1, n2, Le, c, s, kl, T, fe_l, idx) in enumerate(elem_cache):
        ug = u[idx]
        fl = kl @ (T @ ug) + fe_l
        results.append({
            "Cấu kiện": names[idx_e],
            "L (m)": round(Le, 2),
            "N_max (kN)": round(max(abs(fl[0]), abs(fl[3])) / 1e3, 2),
            "V_max (kN)": round(max(abs(fl[1]), abs(fl[4])) / 1e3, 2),
            "M_max (kN.m)": round(max(abs(fl[2]), abs(fl[5])) / 1e3, 2),
        })

    return nodes, u, R, pd.DataFrame(results)

fixed_base = support_type.startswith("Ngàm")
nodes, u, R, df_forces = frame_2d_solve(
    span_L, height_H, -q_beam * 1e3, -h_wind * 1e3, col_row, beam_row, fixed_base
)

def check_ratio(df_f, sec_col_r, sec_beam_r, fy):
    ratios = []
    secs = [sec_col_r, sec_beam_r, sec_col_r]
    for i, row in df_f.iterrows():
        A = secs[i]["area_cm2"] * 1e-4
        W = secs[i]["wx_cm3"] * 1e-6
        N = row["N_max (kN)"] * 1e3
        M = row["M_max (kN.m)"] * 1e3
        sigma = (N / A + M / W) / 1e6
        ratio = sigma / (0.9 * fy)
        ratios.append(round(ratio, 2))
    df_f["Tỷ số kiểm tra sơ bộ"] = ratios
    df_f["Trạng thái"] = np.where(df_f["Tỷ số kiểm tra sơ bộ"] <= 1.0, "ĐẠT", "KHÔNG ĐẠT")
    return df_f

df_out = check_ratio(df_forces.copy(), col_row, beam_row, fy_mpa)

c1, c2, c3, c4 = st.columns(4)
ux_top = max(abs(u[3]), abs(u[6])) * 1e3
uy_mid = abs(u[4]) * 1e3
c1.metric("Tải dầm q (kN/m)", f"{q_beam:.2f}")
c2.metric("Tải gió cột (kN/m)", f"{h_wind:.2f}")
c3.metric("Chuyển vị ngang đỉnh (mm)", f"{ux_top:.1f}")
c4.metric("Phản lực đứng chân cột (kN)", f"{abs(R[1])/1e3:.1f} / {abs(R[10])/1e3:.1f}")

scale = st.slider("Hệ số phóng đại chuyển vị", min_value=5, max_value=200, value=40)
fig, ax = plt.subplots(figsize=(8, 4))
orig_x = [nodes[0,0], nodes[1,0], nodes[2,0], nodes[3,0]]
orig_y = [nodes[0,1], nodes[1,1], nodes[2,1], nodes[3,1]]
def_x = [nodes[i,0] + u[3*i]*scale for i in [0, 1, 2, 3]]
def_y = [nodes[i,1] + u[3*i+1]*scale for i in [0, 1, 2, 3]]

ax.plot(orig_x, orig_y, "--", color="gray", label="Hình dạng ban đầu")
ax.plot(def_x, def_y, "-o", color="#1f77b4", linewidth=2, label="Biến dạng (phóng đại)")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(True, linestyle=":")
ax.legend()
ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
st.pyplot(fig)

st.subheader("Bảng nội lực & kiểm tra sơ bộ")
st.dataframe(df_out, use_container_width=True)

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as writer:
    df_out.to_excel(writer, sheet_name="Ket_qua", index=False)
st.download_button(
    label="Tải bảng kết quả (.xlsx)",
    data=buf.getvalue(),
    file_name="ket_qua_khung_2d.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
