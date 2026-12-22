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

with st.sidebar:
    st.header("1. Thông số hình học & tải")
    span_L = st.number_input("Nhịp khung L (m)", min_value=1.0, max_value=40.0, value=8.5, step=0.5)
    height_H = st.number_input("Chiều cao cột H (m)", min_value=1.5, max_value=15.0, value=3.6, step=0.2)
    q_beam = st.number_input("Tải phân bố đều lên dầm q (kN/m, hướng xuống)", value=8.0, step=0.5)
    h_wind = st.number_input("Tải gió ngang tác dụng lên cột H_wind (kN/m)", value=1.5, step=0.2)
    support_type = st.selectbox("Liên kết chân cột", ["Ngàm (Fixed)", "Khớp (Pinned)"])
    fy_mpa = st.number_input("Cường độ chảy thép Ry/fy (MPa)", value=235.0, step=5.0)

    st.header("2. Chọn tiết diện (Catalog)")
    col_sec_name = st.selectbox("Tiết diện cột", catalog["name"].tolist(), index=7)
    beam_sec_name = st.selectbox("Tiết diện dầm", catalog["name"].tolist(), index=2)

col_row = catalog[catalog["name"] == col_sec_name].iloc[0]
beam_row = catalog[catalog["name"] == beam_sec_name].iloc[0]

# Quy đổi sang hệ SI chuẩn nội bộ: m, kN, Pa
E = 2.1e11  # Pa

def frame_2d_solve(L, H, q, hw, sec_col, sec_beam, fixed_base=True):
    # Nút: 0=(0,0), 1=(0,H), 2=(L,H), 3=(L,0)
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

        # Tải tương đương nút trong hệ cục bộ
        # q_local dọc trục, q_perp vuông góc trục (hướng +y cục bộ)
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
            F[idx[i]] -= fg[i]  # chuyển vế sang RHS
            for j in range(6):
                K[idx[i], idx[j]] += kg[i, j]

        elem_cache.append((n1, n2, Le, c, s, kl, T, fe_l, idx))

    # Gối tựa
    fixed_dofs = [0, 1, 3, 4]  # ux, uy ở nút 0 và nút 3
    if fixed_base:
        fixed_dofs += [2, 5]  # ngàm xoay

    free_dofs = [i for i in range(dof) if i not in fixed_dofs]
    u = np.zeros(dof)
    u[free_dofs] = np.linalg.solve(K[np.ix_(free_dofs, free_dofs)], F[free_dofs])
    R = K @ u + F

    # Nội lực đầu/cuối (kN, kN.m)
    results = []
    names = ["Cột trái", "Dầm ngang", "Cột phải"]
    for idx_e, (n1, n2, Le, c, s, kl, T, fe_l, idx) in enumerate(elem_cache):
        ug = u[idx]
        fl = kl @ (T @ ug) + fe_l
        # fl: [N1, V1, M1, N2, V2, M2]
        results.append({
            "Cấu kiện": names[idx_e],
            "L (m)": round(Le, 2),
            "N_max (kN)": round(max(abs(fl[0]), abs(fl[3])) / 1e3, 2),
            "V_max (kN)": round(max(abs(fl[1]), abs(fl[4])) / 1e3, 2),
            "M_max (kN.m)": round(max(abs(fl[2]), abs(fl[5])) / 1e3, 2),
        })

    return nodes, u, R, pd.DataFrame(results)

fixed_base = support_type.startswith("Ngàm")
# Lưu ý chiều q_perp: trên dầm (n1=1 -> n2=2), trục y cục bộ hướng lên nên tải xuống là -q*1e3
# Trên cột trái (n1=0 -> n2=1), trục y cục bộ hướng sang trái nên gió +X là -hw*1e3
nodes, u, R, df_forces = frame_2d_solve(
    span_L, height_H, -q_beam * 1e3, -h_wind * 1e3, col_row, beam_row, fixed_base
)

# Kiểm tra sơ bộ uốn (đơn giản hóa để demo)
def check_ratio(df_f, sec_col_r, sec_beam_r, fy):
    ratios = []
    secs = [sec_col_r, sec_beam_r, sec_col_r]
    for i, row in df_f.iterrows():
        A = secs[i]["area_cm2"] * 1e-4
        W = secs[i]["wx_cm3"] * 1e-6
        N = row["N_max (kN)"] * 1e3
        M = row["M_max (kN.m)"] * 1e3
        sigma = (N / A + M / W) / 1e6  # MPa
        ratio = sigma / (0.9 * fy)
        ratios.append(round(ratio, 2))
    df_f["Tỷ số kiểm tra sơ bộ"] = ratios
    df_f["Trạng thái"] = np.where(df_f["Tỷ số kiểm tra sơ bộ"] <= 1.0, "ĐẠT", "KHÔNG ĐẠT")
    return df_f

df_out = check_ratio(df_forces.copy(), col_row, beam_row, fy_mpa)

c1, c2, c3 = st.columns(3)
ux_top = max(abs(u[3]), abs(u[6])) * 1e3
uy_mid = abs(u[4]) * 1e3
c1.metric("Chuyển vị ngang đỉnh (mm)", f"{ux_top:.1f}")
c2.metric("Chuyển vị đứng nút dầm (mm)", f"{uy_mid:.1f}")
c3.metric("Phản lực đứng chân cột (kN)", f"{abs(R[1])/1e3:.1f} / {abs(R[10])/1e3:.1f}")

# Vẽ sơ đồ biến dạng phóng đại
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

# Xuất Excel
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as writer:
    df_out.to_excel(writer, sheet_name="Ket_qua", index=False)
st.download_button(
    label="Tải bảng kết quả (.xlsx)",
    data=buf.getvalue(),
    file_name="ket_qua_khung_2d.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
