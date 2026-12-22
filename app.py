            "Trạng thái sơ bộ": "ĐẠT" if ratio <= 1.0 else "KHÔNG ĐẠT",
        })
    return u, R, pd.DataFrame(rows)

nodes, elems, support_nodes, tip_node = build_model()
try:
    u, R, df_res = solve_frame(nodes, elems, support_nodes)
except (np.linalg.LinAlgError, ValueError) as exc:
    st.error(f"Không thể phân tích mô hình: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
if struct_type == "Mái sảnh Consol (có thanh chống)":
    c1.metric("Độ võng đầu vươn (mm)", f"{abs(u[3*tip_node+1])*1e3:.1f}")
    c2.metric("Phản lực đứng chân cột (kN)", f"{abs(R[1])/1e3:.1f}")
    c3.metric("Mô-men chân cột (kN.m)", f"{abs(R[2])/1e3:.1f}")
else:
    c1.metric("Chuyển vị ngang đỉnh cột (mm)", f"{max(abs(u[3]), abs(u[9]))*1e3:.1f}")
    c2.metric("Phản lực đứng chân cột (kN)", f"{abs(R[1])/1e3:.1f} / {abs(R[7])/1e3:.1f}")
    c3.metric("Mô-men chân cột (kN.m)", f"{abs(R[2])/1e3:.1f} / {abs(R[8])/1e3:.1f}")
c4.metric("Tỷ số lớn nhất", f"{df_res['Tỷ số sơ bộ'].max() if len(df_res) else 0:.2f}")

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

st.warning("Kết quả chỉ là kiểm tra ứng suất sơ bộ N-M theo mô hình 2D; chưa kiểm tra ổn định tổng thể/cục bộ, tương tác theo TCVN 5575:2024, liên kết, tải gió mái, tổ hợp tải trọng và giới hạn độ võng. Không dùng trực tiếp làm hồ sơ thiết kế.")
