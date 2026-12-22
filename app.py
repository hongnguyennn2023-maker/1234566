import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

E = 2.1e11          # Pa
GAMMA_C = 0.9       # hệ số điều kiện làm việc
STEEL = 78.5        # kN/m3

CONSOL = "Mái sảnh Consol (có thanh chống)"
FRAME = "Dầm / Khung 1 thanh (nhà xưởng nhỏ)"
TRUSS_A = "Vì kèo chữ A (tam giác)"
TRUSS_ARC = "Vì kèo vòm giàn (cung)"

# ("kg", giá trị) = khối lượng kN/m3 ; ("area", giá trị) = tải kN/m2
ROOF_TYPES = {
    "Tôn thép thường (1 lớp)": 78.5,
    "Tôn PU cách nhiệt (ước tính kèm xốp)": None,
    "Kính cường lực / Kính dán": 25.0,
    "Tấm Polycarbonate": 12.0,
}
BASE_JOINTS = {
    "Ngàm - Hàn kín / Chôn BTCT": "fixed",
    "Ngàm - Bản đế dày + bu lông neo nhiều hàng": "fixed",
    "Bán cứng - Bản đế + bu lông neo": "semi",
    "Khớp - Bản đế + bu lông neo cụm sát tim": "pinned",
}
# None = cứng tuyệt đối; số = độ cứng lò xo xoay k = số * EI/L ; 0 = khớp
EAVE_JOINTS = {
    "Cứng (Hàn kín / Mặt bích bu lông dày)": None,
    "Bán cứng (Bu lông bản mã)": 4.0,
    "Khớp (Tai treo / Bu lông 1 hàng)": 0.0,
}
WEB_JOINTS = {
    "Khớp 2 đầu (bu lông / bản mã)": 0.0,
    "Bán cứng (hàn / bu lông có độ cứng xoay)": 2.0,
    "Hàn cứng (liên kết nút kín)": None,
}


# ---------------------------------------------------------------- Tiết diện
def calc_section_props(kind, **p):
    if kind == "Ống tròn (D x t)":
        D = float(p["D_mm"]); t = min(float(p["t_mm"]), D / 2.01); d = D - 2 * t
        A = math.pi / 4 * (D**2 - d**2); I = math.pi / 64 * (D**4 - d**4)
        name, W, imin, Av = f"D{D:g}x{t:g}", I / (D / 2), math.sqrt(I / A), A / 2
    elif kind == "Hộp chữ nhật (B x H x t)":
        B, H = float(p["B_mm"]), float(p["H_mm"]); t = min(float(p["t_mm"]), B / 2.01, H / 2.01)
        b, h = B - 2 * t, H - 2 * t
        A = B * H - b * h; I = (B * H**3 - b * h**3) / 12; Iy = (H * B**3 - h * b**3) / 12
        name, W, imin, Av = f"{B:g}x{H:g}x{t:g}", I / (H / 2), math.sqrt(min(I, Iy) / A), 2 * H * t
    elif kind == "Thép góc đều cạnh (V b x t)":
        b = float(p["b_mm"]); t = min(float(p["t_mm"]), b * 0.45)
        A = (2 * b - t) * t
        y = (b**2 * t + t**2 * (b - t)) / (2 * A)
        I = (t * (b - y)**3 + b * y**3 - (b - t) * (y - t)**3) / 3
        # bán kính quán tính nhỏ nhất (trục chính xiên) ~ 0.195b
        name, W, imin, Av = f"V{b:g}x{t:g}", I / max(y, b - y), 0.195 * b, b * t
    else:
        return {"name": p.get("custom_name") or "Custom", "area_cm2": float(p["area_cm2"]),
                "ix_cm4": float(p["ix_cm4"]), "wx_cm3": float(p["wx_cm3"]),
                "imin_cm": float(p["imin_cm"]), "av_cm2": float(p["area_cm2"]) / 2}
    return {"name": name, "area_cm2": A / 100, "ix_cm4": I / 1e4, "wx_cm3": W / 1e3,
            "imin_cm": imin / 10, "av_cm2": Av / 100}


def phi_buckling(lam, fy_mpa):
    """Hệ số uốn dọc nén đúng tâm (công thức TCVN 5575:2012)."""
    r = fy_mpa * 1e6 / E
    lb = lam * math.sqrt(r)
    if lb <= 0:
        return 1.0
    if lb <= 2.5:
        phi = 1 - (0.073 - 5.53 * r) * lb * math.sqrt(lb)
    elif lb <= 4.5:
        phi = 1.47 - 13 * r - (0.371 - 27.3 * r) * lb + (0.0275 - 5.53 * r) * lb**2
    else:
        phi = 332 / (lb**2 * (51 - lb))
    return min(1.0, max(phi, 0.01))


# ---------------------------------------------------------------- Mô hình
def add_member(nodes, elems, n1, n2, sec, role, k1=None, k2=None, nseg=4):
    """Thêm cấu kiện, chia nseg đoạn (để lấy độ võng giữa nhịp)."""
    p1, p2 = np.array(nodes[n1], float), np.array(nodes[n2], float)
    Lm = float(np.linalg.norm(p2 - p1))
    ids = [n1]
    for i in range(1, nseg):
        nodes.append(list(p1 + (p2 - p1) * i / nseg))
        ids.append(len(nodes) - 1)
    ids.append(n2)
    for i in range(nseg):
        elems.append({"n1": ids[i], "n2": ids[i + 1], "sec": sec, "role": role, "Lm": Lm,
                      "k1": k1 if i == 0 else None, "k2": k2 if i == nseg - 1 else None})


def build_model(g):
    """g: dict hình học, tiết diện, liên kết."""
    H, L, f, n = g["H"], g["L"], g["f"], g["n"]
    col, top, bot, web = g["col"], g["top"], g["bot"], g["web"]
    ke, kw = g["k_eave"], g["k_web"]
    elems = []

    if g["type"] == CONSOL:
        nodes = [[0.0, 0.0], [0.0, H]]
        xs = [i / n for i in range(n + 1)]
        brace_t = None
        if g["has_strut"]:
            brace_t = g["reach"]
            # đặt nút đúng vị trí đầu chống
            xs = sorted([t for t in xs if abs(t - brace_t) > 0.03 or t in (0, 1)] + [brace_t])
            nodes.append([0.0, max(0.1, H - g["drop"])])
            z_id = len(nodes) - 1
            add_member(nodes, elems, 0, z_id, col, "Cột dưới")
            add_member(nodes, elems, z_id, 1, col, "Cột trên")
        else:
            add_member(nodes, elems, 0, 1, col, "Cột")
        ids = [1]
        for t in xs[1:]:
            nodes.append([L * t, H + f * math.sin(0.5 * math.pi * t)])
            ids.append(len(nodes) - 1)
        for i in range(len(ids) - 1):
            add_member(nodes, elems, ids[i], ids[i + 1], top, "Dầm Consol", k1=ke if i == 0 else None)
        if g["has_strut"]:
            add_member(nodes, elems, z_id, ids[xs.index(brace_t)], web, "Thanh chống", kw, kw)
        return nodes, elems, [0]

    nodes = [[0.0, 0.0], [0.0, H], [L, 0.0], [L, H]]
    add_member(nodes, elems, 0, 1, col, "Cột trái")
    add_member(nodes, elems, 2, 3, col, "Cột phải")
    if g["type"] == FRAME:
        add_member(nodes, elems, 1, 3, top, "Dầm ngang", ke, ke, nseg=8)
        return nodes, elems, [0, 2]

    # Vì kèo: hai đầu giàn DÙNG CHUNG nút đỉnh cột
    top_ids, bot_ids = [1], [1]
    for i in range(1, 2 * n):
        x = L * i / (2 * n)
        t = abs(i - n) / n
        rise = f * (1 - t if g["type"] == TRUSS_A else math.sqrt(max(0.0, 1 - t * t)))
        nodes.append([x, H + rise]); top_ids.append(len(nodes) - 1)
        nodes.append([x, H]); bot_ids.append(len(nodes) - 1)
    top_ids.append(3); bot_ids.append(3)

    for i in range(2 * n):
        for ids, sec, role in ((top_ids, top, "Cánh thượng"), (bot_ids, bot, "Cánh hạ")):
            add_member(nodes, elems, ids[i], ids[i + 1], sec, role,
                       k1=ke if i == 0 else None, k2=ke if i == 2 * n - 1 else None)
    for i in range(1, 2 * n):
        add_member(nodes, elems, bot_ids[i], top_ids[i], web, "Thanh đứng", kw, kw)
    for i in range(1, n):
        add_member(nodes, elems, bot_ids[i], top_ids[i + 1], web, "Thanh chéo", kw, kw)
    for i in range(n, 2 * n - 1):
        add_member(nodes, elems, bot_ids[i + 1], top_ids[i], web, "Thanh chéo", kw, kw)
    return nodes, elems, [0, 2]


# ---------------------------------------------------------------- Tải trọng (N/m theo chiều dài thanh, hệ trục tổng thể)
def load_cases(nodes, elems, p):
    cases = {k: [] for k in ("G", "Q", "H+", "H-", "U")}
    for e in elems:
        d = np.array(nodes[e["n2"]]) - np.array(nodes[e["n1"]])
        c, s = d / np.linalg.norm(d)
        role = e["role"]
        roof = role in ("Dầm Consol", "Dầm ngang", "Cánh thượng")
        g = e["sec"]["area_cm2"] * 1e-4 * STEEL + (p["g_roof"] if roof else 0.0)
        cases["G"].append((0.0, -g * 1e3))
        cases["Q"].append((0.0, -p["q_live"] * abs(c) * 1e3 if roof else 0.0))
        for name, sign in (("H+", 1), ("H-", -1)):
            coef = 0.0
            if role.startswith("Cột"):
                if role == "Cột trái":
                    coef = p["c_front"] if sign > 0 else p["c_back"]
                elif role == "Cột phải":
                    coef = p["c_back"] if sign > 0 else p["c_front"]
                else:
                    coef = p["c_front"]
            cases[name].append((sign * coef * p["w_line"] * 1e3, 0.0))
        up = p["c_up"] * p["w_line"] * 1e3 if roof else 0.0
        if c < 0:
            c, s = -c, -s
        cases["U"].append((-s * up, c * up))   # pháp tuyến hướng lên
    return cases


ULS = {
    "TH1: 1.05G+1.3Q": {"G": 1.05, "Q": 1.3},
    "TH2: 1.05G+1.2W trái": {"G": 1.05, "H+": 1.2},
    "TH3: 1.05G+1.2W phải": {"G": 1.05, "H-": 1.2},
    "TH4: 1.05G+0.9(1.3Q+1.2W trái)": {"G": 1.05, "Q": 1.17, "H+": 1.08},
    "TH5: 1.05G+0.9(1.3Q+1.2W phải)": {"G": 1.05, "Q": 1.17, "H-": 1.08},
    "TH6: 0.9G+1.2(W trái+bốc)": {"G": 0.9, "H+": 1.2, "U": 1.2},
    "TH7: 0.9G+1.2(W phải+bốc)": {"G": 0.9, "H-": 1.2, "U": 1.2},
}
SLS = {
    "SD1: G+Q": {"G": 1, "Q": 1},
    "SD2: G+W trái": {"G": 1, "H+": 1},
    "SD3: G+W phải": {"G": 1, "H-": 1},
    "SD4: G+W trái+bốc": {"G": 1, "H+": 1, "U": 1},
    "SD5: G+W phải+bốc": {"G": 1, "H-": 1, "U": 1},
}


# ---------------------------------------------------------------- Giải
def element_matrices(e, nodes):
    x1, y1 = nodes[e["n1"]]; x2, y2 = nodes[e["n2"]]
    L = math.hypot(x2 - x1, y2 - y1)
    c, s = (x2 - x1) / L, (y2 - y1) / L
    EA = E * e["sec"]["area_cm2"] * 1e-4
    EI = E * e["sec"]["ix_cm4"] * 1e-8
    a, b, d, f, h = EA / L, 12 * EI / L**3, 6 * EI / L**2, 4 * EI / L, 2 * EI / L
    kb = np.array([[a, 0, 0, -a, 0, 0], [0, b, d, 0, -b, d], [0, d, f, 0, -d, h],
                   [-a, 0, 0, a, 0, 0], [0, -b, -d, 0, b, -d], [0, d, h, 0, -d, f]])
    T = np.zeros((6, 6))
    T[:3, :3] = T[3:, 3:] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    # Lò xo xoay đầu thanh: thêm bậc tự do nội bộ rồi khử (static condensation)
    ends = [(j, k) for j, k in ((2, e["k1"]), (5, e["k2"])) if k is not None]
    m = 6 + len(ends)
    full = np.zeros((m, m))
    mp = list(range(6))
    for q, (j, _) in enumerate(ends):
        mp[j] = 6 + q
    full[np.ix_(mp, mp)] += kb
    for q, (j, k) in enumerate(ends):
        ks = k * EI / e["Lm"]
        full[np.ix_([j, 6 + q], [j, 6 + q])] += ks * np.array([[1, -1], [-1, 1]])
    return L, c, s, T, full, mp


def solve(nodes, elems, supports, loads, base_mode, k_base):
    """loads: list (qx, qz) N/m cho từng phần tử. Trả về u, phản lực, nội lực."""
    dof = 3 * len(nodes)
    K, F = np.zeros((dof, dof)), np.zeros(dof)
    cache = []
    for e, (qx, qz) in zip(elems, loads):
        L, c, s, T, full, mp = element_matrices(e, nodes)
        qa, qp = c * qx + s * qz, -s * qx + c * qz
        fb = np.array([qa*L/2, qp*L/2, qp*L**2/12, qa*L/2, qp*L/2, -qp*L**2/12])
        fe = np.zeros(len(full)); fe[mp] = fb
        Kaa, Kab, Kbb = full[:6, :6], full[:6, 6:], full[6:, 6:]
        if len(full) > 6:
            X = np.linalg.solve(Kbb, Kab.T)
            kl = Kaa - Kab @ X
            fl_eq = fe[:6] - X.T @ fe[6:]
        else:
            kl, fl_eq = Kaa, fe
        idx = [3*e["n1"], 3*e["n1"]+1, 3*e["n1"]+2, 3*e["n2"], 3*e["n2"]+1, 3*e["n2"]+2]
        K[np.ix_(idx, idx)] += T.T @ kl @ T
        F[idx] += T.T @ fl_eq
        cache.append((e, L, T, kl, fl_eq, qa, qp, idx))

    K0 = K.copy()
    fixed = []
    for sn in supports:
        fixed += [3*sn, 3*sn+1]
        if base_mode == "fixed":
            fixed.append(3*sn+2)
        elif base_mode == "semi":
            K[3*sn+2, 3*sn+2] += k_base
    # nút mà mọi thanh đều nối khớp: góc xoay nút không có ý nghĩa
    fixed += [i for i in range(2, dof, 3) if K[i, i] < 1e-9 and i not in fixed]
    free = [i for i in range(dof) if i not in set(fixed)]
    Kff = K[np.ix_(free, free)]
    diag = np.sqrt(np.abs(np.diag(Kff)))
    if np.any(diag == 0) or np.linalg.eigvalsh(Kff / np.outer(diag, diag))[0] < 1e-10:
        raise ValueError("Hệ bị biến hình (mất ổn định). Hãy đổi liên kết chân cột / đỉnh cột hoặc thêm thanh chống.")
    u = np.zeros(dof)
    u[free] = np.linalg.solve(Kff, F[free])

    R = K0 @ u - F   # phản lực tại gối (lực gối tác dụng lên kết cấu)
    react = []
    for sn in supports:
        M = R[3*sn+2] if base_mode == "fixed" else (-k_base * u[3*sn+2] if base_mode == "semi" else 0.0)
        react.append((R[3*sn] / 1e3, R[3*sn+1] / 1e3, M / 1e3))

    forces = []
    for e, L, T, kl, fl_eq, qa, qp, idx in cache:
        fl = kl @ (T @ u[idx]) - fl_eq   # lực đầu thanh
        xs = list(np.linspace(0, L, 5))
        if abs(qp) > 1e-9 and 0 < -fl[1] / qp < L:
            xs.append(-fl[1] / qp)       # vị trí mô-men cực trị
        x = np.array(xs)
        N = -fl[0] - qa * x                  # kéo (+), nén (-)
        V = fl[1] + qp * x
        M = -fl[2] + fl[1] * x + qp * x**2 / 2
        forces.append((N, V, M))
    return u, react, forces


# ---------------------------------------------------------------- Kiểm tra
def check(elems, forces_by_combo, fy, mu_col):
    out = {}
    for combo, forces in forces_by_combo.items():
        for e, (N, V, M) in zip(elems, forces):
            s = e["sec"]; role = e["role"]
            A, W = s["area_cm2"] * 1e-4, s["wx_cm3"] * 1e-6
            mu = mu_col if role.startswith("Cột") else 1.0
            lam = mu * e["Lm"] / (s["imin_cm"] / 100)
            phi = phi_buckling(lam, fy)
            Rd = GAMMA_C * fy * 1e6
            strength = np.max(np.abs(N) / A + np.abs(M) / W) / Rd
            Nc = max(0.0, -N.min())
            stab = (Nc / (phi * A) + np.abs(M).max() / W) / Rd if Nc > 0 else 0.0
            shear = np.abs(V).max() / (s["av_cm2"] * 1e-4) / (0.58 * Rd)
            ratio = max(strength, stab, shear)
            r = out.setdefault(role, {"Nhóm": role, "Tiết diện": s["name"], "N nén (kN)": 0.0,
                                      "N kéo (kN)": 0.0, "V_max (kN)": 0.0, "M_max (kN.m)": 0.0,
                                      "Độ mảnh λ": 0.0, "Tỷ số": 0.0, "Tổ hợp bất lợi": combo})
            r["N nén (kN)"] = max(r["N nén (kN)"], Nc / 1e3)
            r["N kéo (kN)"] = max(r["N kéo (kN)"], N.max() / 1e3)
            r["V_max (kN)"] = max(r["V_max (kN)"], np.abs(V).max() / 1e3)
            r["M_max (kN.m)"] = max(r["M_max (kN.m)"], np.abs(M).max() / 1e3)
            r["Độ mảnh λ"] = max(r["Độ mảnh λ"], lam)
            if ratio > r["Tỷ số"]:
                r["Tỷ số"], r["Tổ hợp bất lợi"] = ratio, combo
    df = pd.DataFrame(out.values())
    df["Trạng thái"] = np.where(df["Tỷ số"] <= 1.0, "ĐẠT", "KHÔNG ĐẠT")
    return df.round(2)


def run_analysis(g, p, base_mode, base_ratio):
    nodes, elems, supports = build_model(g)
    cases = load_cases(nodes, elems, p)
    k_base = base_ratio * E * g["col"]["ix_cm4"] * 1e-8 / g["H"]
    results = {}
    for name, factors in {**ULS, **SLS}.items():
        loads = [tuple(sum(fc * cases[c][i][j] for c, fc in factors.items()) for j in (0, 1))
                 for i in range(len(elems))]
        results[name] = solve(nodes, elems, supports, loads, base_mode, k_base)
    return nodes, elems, supports, results


# ---------------------------------------------------------------- Giao diện
def section_ui(title, default_kind, dv, prefix, expanded=False):
    with st.expander(title, expanded=expanded):
        opts = ["Ống tròn (D x t)", "Hộp chữ nhật (B x H x t)", "Thép góc đều cạnh (V b x t)", "Nhập tay A, Ix, Wx"]
        kind = st.selectbox("Dạng tiết diện", opts, index=opts.index(default_kind), key=f"{prefix}_k")
        def num(col, label, lo, hi, key, default, step):
            return col.number_input(label, lo, hi, float(dv.get(key, default)), step, key=f"{prefix}_{key}")
        if kind == opts[0]:
            c1, c2 = st.columns(2)
            sec = calc_section_props(kind, D_mm=num(c1, "D (mm)", 10.0, 1200.0, "D_mm", 219, 1.0),
                                     t_mm=num(c2, "t (mm)", 0.5, 100.0, "t_mm", 5, 0.1))
        elif kind == opts[1]:
            c1, c2, c3 = st.columns(3)
            sec = calc_section_props(kind, B_mm=num(c1, "B (mm)", 10.0, 1000.0, "B_mm", 200, 5.0),
                                     H_mm=num(c2, "H (mm)", 10.0, 1200.0, "H_mm", 300, 5.0),
                                     t_mm=num(c3, "t (mm)", 0.5, 80.0, "t_mm", 4, 0.2))
        elif kind == opts[2]:
            c1, c2 = st.columns(2)
            sec = calc_section_props(kind, b_mm=num(c1, "Cạnh V (mm)", 20.0, 250.0, "b_mm", 63, 1.0),
                                     t_mm=num(c2, "Dày t (mm)", 2.0, 30.0, "t_mm", 6, 0.5))
        else:
            name = st.text_input("Tên", "Custom", key=f"{prefix}_n")
            c1, c2 = st.columns(2)
            sec = calc_section_props(kind, custom_name=name,
                                     area_cm2=num(c1, "A (cm²)", 0.1, 5000.0, "area_cm2", 20, 1.0),
                                     ix_cm4=num(c2, "Ix (cm⁴)", 0.1, 500000.0, "ix_cm4", 500, 10.0),
                                     wx_cm3=num(c1, "Wx (cm³)", 0.1, 50000.0, "wx_cm3", 50, 1.0),
                                     imin_cm=num(c2, "i_min (cm)", 0.1, 100.0, "imin_cm", 3, 0.1))
        st.caption(f"**{sec['name']}** | A={sec['area_cm2']:.2f} cm² | Ix={sec['ix_cm4']:.1f} cm⁴")
        return sec


def main():
    st.set_page_config(page_title="Khung & Vì kèo 2D (MVP)", layout="wide")
    st.title("Tính sơ bộ khung, vì kèo & mái sảnh Consol 2D")
    st.caption("Công cụ tính sơ bộ nội bộ. Hệ số tải, hệ số khí động và liên kết cần được kỹ sư kiểm tra lại.")

    with st.sidebar:
        st.header("1. Loại kết cấu & Hình học")
        kind = st.selectbox("Loại kết cấu", [FRAME, CONSOL, TRUSS_A, TRUSS_ARC])
        H = st.number_input("Chiều cao cột H (m)", 1.5, 15.0, 2.90, 0.1)
        B = st.number_input("Bước khung B (m)", 0.5, 15.0, 4.0, 0.5)
        fy = st.number_input("Cường độ thép Ry/fy (MPa)", 180.0, 450.0, 240.0, 5.0)
        f, n, has_strut, drop, reach = 0.0, 1, False, 0.0, 0.0
        if kind == FRAME:
            L = st.number_input("Nhịp L (m)", 1.5, 40.0, 6.0, 0.5)
        elif kind == CONSOL:
            L = st.number_input("Tầm vươn Consol L (m)", 0.8, 12.0, 4.80, 0.2)
            f = st.number_input("Độ vồng đầu vươn f (m)", 0.0, 4.0, 0.60, 0.1)
            n = st.slider("Số đốt dầm vươn", 2, 8, 4)
            has_strut = st.checkbox("Có thanh chống xiên", value=True)
            if has_strut:
                drop = st.number_input("Chân chống hạ xuống cột (m)", 0.4, H - 0.3, min(1.2, H * 0.4), 0.1)
                reach = st.slider("Đầu chống bám ra (% tầm vươn)", 0.25, 0.85, 0.55, 0.05)
        else:
            L = st.number_input("Nhịp L (m)", 2.0, 40.0, 8.78, 0.2)
            f = st.number_input("Chiều cao đỉnh / độ vồng f (m)", 0.3, 10.0, 1.70, 0.1)
            n = st.slider("Số khoang mỗi nửa nhịp", 1, 6, 2)

        st.header("2. Liên kết")
        base_mode = BASE_JOINTS[st.selectbox("Liên kết chân cột", list(BASE_JOINTS))]
        base_ratio = 0.0
        if base_mode == "semi":
            base_ratio = st.slider("Độ cứng xoay chân cột (hệ số * EI/H)", 0.05, 10.0, 1.0, 0.05)
        k_eave = EAVE_JOINTS[st.selectbox("Liên kết đỉnh cột – kèo/dầm", list(EAVE_JOINTS))]
        if k_eave:
            k_eave = st.slider("Độ cứng xoay đỉnh cột (hệ số * EI/L)", 0.5, 20.0, k_eave, 0.5)
        k_web = None
        if has_strut or kind in (TRUSS_A, TRUSS_ARC):
            k_web = WEB_JOINTS[st.selectbox("Liên kết thanh chống / bụng", list(WEB_JOINTS))]

        st.header("3. Tải trọng")
        roof = st.selectbox("Loại mái", list(ROOF_TYPES))
        thick = st.number_input("Độ dày mái (mm)", 0.2, 50.0, 0.45, 0.05)
        g_roof = 0.08 + 0.0004 * thick if ROOF_TYPES[roof] is None else thick / 1000 * ROOF_TYPES[roof]
        s_pur = st.number_input("Bước xà gồ (m)", 0.3, 3.0, 1.0, 0.1)
        pur = section_ui("Xà gồ", "Hộp chữ nhật (B x H x t)", {"B_mm": 40, "H_mm": 80, "t_mm": 1.8}, "pur")
        live = st.number_input("Hoạt tải mái (kN/m²)", 0.0, 2.0, 0.30, 0.05)
        w0 = st.number_input("Áp lực gió W0 (kN/m²)", 0.2, 3.0, 0.95, 0.05)
        kz = st.number_input("Hệ số độ cao k", 0.3, 2.0, 0.85, 0.05)
        c_front = st.number_input("Hệ số khí động cột đón gió", 0.0, 2.0, 0.8, 0.1)
        c_back = st.number_input("Hệ số khí động cột khuất gió", 0.0, 2.0, 0.6, 0.1)
        c_up = st.number_input("Hệ số khí động bốc mái", 0.0, 3.0, 0.7, 0.1)
        p = {"g_roof": (g_roof + pur["area_cm2"] * 1e-4 * STEEL / s_pur) * B,
             "q_live": live * B, "w_line": w0 * kz * B,
             "c_front": c_front, "c_back": c_back, "c_up": c_up}
        st.caption(f"Tiêu chuẩn: tĩnh tải mái **{p['g_roof']:.2f}** | hoạt tải **{p['q_live']:.2f}** | W·k·B **{p['w_line']:.2f}** kN/m")

        st.header("4. Tiết diện & giới hạn")
        col = section_ui("Cột", "Ống tròn (D x t)", {"D_mm": 219, "t_mm": 6.0}, "col", True)
        mu_col = st.number_input("Hệ số chiều dài tính toán cột μ", 0.5, 3.0, 2.0, 0.1)
        if kind == FRAME:
            top = section_ui("Dầm ngang (I/H/Hộp)", "Hộp chữ nhật (B x H x t)", {"B_mm": 200, "H_mm": 300, "t_mm": 4.0}, "top", True)
            bot = web = top
        elif kind == CONSOL:
            top = section_ui("Dầm Consol", "Hộp chữ nhật (B x H x t)", {"B_mm": 120, "H_mm": 200, "t_mm": 4.0}, "top", True)
            bot = web = top
            if has_strut:
                web = section_ui("Thanh chống xiên", "Ống tròn (D x t)", {"D_mm": 90, "t_mm": 3.0}, "web", True)
        else:
            top = section_ui("Cánh thượng", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "top", True)
            bot = section_ui("Cánh hạ", "Thép góc đều cạnh (V b x t)", {"b_mm": 63, "t_mm": 6.0}, "bot")
            web = section_ui("Thanh bụng", "Thép góc đều cạnh (V b x t)", {"b_mm": 50, "t_mm": 5.0}, "web")
        lim_v = st.number_input("Giới hạn võng: L /", 50, 600, 150 if kind == CONSOL else 250, 10)
        lim_h = st.number_input("Giới hạn chuyển vị ngang: H /", 50, 600, 150, 10)

    g = {"type": kind, "H": H, "L": L, "f": f, "n": n, "has_strut": has_strut, "drop": drop, "reach": reach,
         "col": col, "top": top, "bot": bot, "web": web, "k_eave": k_eave, "k_web": k_web}
    try:
        nodes, elems, supports, results = run_analysis(g, p, base_mode, base_ratio)
    except ValueError as err:
        st.error(str(err))
        return

    df = check(elems, {k: results[k][2] for k in ULS}, fy, mu_col)
    roof_ids = sorted({i for e in elems if not e["role"].startswith("Cột") for i in (e["n1"], e["n2"])})
    col_ids = sorted({i for e in elems if e["role"].startswith("Cột") for i in (e["n1"], e["n2"])})
    dv = max(abs(results[k][0][3*i+1]) for k in SLS for i in roof_ids) * 1e3
    dh = max(abs(results[k][0][3*i]) for k in SLS for i in col_ids) * 1e3

    c1, c2, c3 = st.columns(3)
    c1.metric("Võng đứng lớn nhất (mm)", f"{dv:.1f}", f"giới hạn {L*1e3/lim_v:.1f}", delta_color="off")
    c2.metric("Chuyển vị ngang cột (mm)", f"{dh:.1f}", f"giới hạn {H*1e3/lim_h:.1f}", delta_color="off")
    c3.metric("Tỷ số ứng suất lớn nhất", f"{df['Tỷ số'].max():.2f}")
    if df["Tỷ số"].max() > 1 or dv > L*1e3/lim_v or dh > H*1e3/lim_h:
        st.error("KHÔNG ĐẠT: có cấu kiện hoặc chuyển vị vượt giới hạn.")
    else:
        st.success("ĐẠT các kiểm tra sơ bộ (chưa gồm liên kết, móng, bu lông neo, ổn định tổng thể).")

    combo = st.selectbox("Tổ hợp để vẽ biến dạng", list(SLS) + list(ULS))
    scale = st.slider("Hệ số phóng đại biến dạng", 1, 200, 40)
    u = results[combo][0]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for e in elems:
        ids = (e["n1"], e["n2"])
        ax.plot([nodes[i][0] for i in ids], [nodes[i][1] for i in ids], "--", color="gray", lw=1)
        ax.plot([nodes[i][0] + u[3*i]*scale for i in ids], [nodes[i][1] + u[3*i+1]*scale for i in ids],
                color="#1f77b4", lw=2)
    ax.set_aspect("equal", adjustable="datalim"); ax.grid(True, linestyle=":")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Cấu kiện (bao các tổ hợp cường độ)")
    st.dataframe(df, use_container_width=True)
    dfr = pd.DataFrame([{"Tổ hợp": k, "Gối": i + 1, "H (kN)": r[0], "V (kN)": r[1], "M (kN.m)": r[2]}
                        for k in ULS for i, r in enumerate(results[k][1])]).round(2)
    st.subheader("Phản lực chân cột (V âm = chân cột bị nhổ)")
    st.dataframe(dfr, use_container_width=True)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Cau_kien", index=False)
        dfr.to_excel(w, sheet_name="Phan_luc", index=False)
    st.download_button("Tải Excel (.xlsx)", buf.getvalue(), "ket_qua_ket_cau_2d.xlsx")


if __name__ == "__main__":
    main()
