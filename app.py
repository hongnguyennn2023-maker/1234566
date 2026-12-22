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
        W_mm3 = I_mm4 / max(y_bar, b - y
