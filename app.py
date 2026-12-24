# -*- coding: utf-8 -*-
"""
VietinBank KHDN — AI Financial Planning, Branch Allocation & Performance Copilot (2027)
Demo ứng dụng AI phục vụ Vòng 2 vị trí CVC Kế hoạch & Phân tích Kinh doanh KHDN.
Chạy bằng: streamlit run app.py
"""
import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    load_master_summary,
    load_base_datasets,
    simulate_plan_2027,
    allocate_155_branches,
    compute_6m_tracking,
)
from ai_engine import (
    forecast_quarterly_trajectory,
    cluster_branches_kmeans,
    detect_anomalies_isolation_forest,
    decompose_nii_variance,
    copilot_answer,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG & VIETINBANK EXECUTIVE THEME
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VietinBank KHDN | AI Planning & Performance Copilot 2027",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

VTB_NAVY = "#004B8D"
VTB_BLUE = "#0072BC"
VTB_RED = "#D71920"
VTB_ICE = "#EBF3FA"
VTB_GREEN = "#0F9D58"
VTB_AMBER = "#F4B400"

st.markdown(
    f"""
    <style>
    .main {{ background-color: #F8FAFC; }}
    .vtb-header {{
        background: linear-gradient(120deg, {VTB_NAVY} 0%, {VTB_BLUE} 75%, #0088CE 100%);
        padding: 18px 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 16px;
        border-bottom: 4px solid {VTB_RED};
        box-shadow: 0 4px 12px rgba(0, 75, 141, 0.15);
    }}
    .vtb-header h1 {{
        margin: 0; font-size: 24px; font-weight: 700; letter-spacing: 0.2px;
    }}
    .vtb-header p {{
        margin: 4px 0 0 0; font-size: 13.5px; opacity: 0.92;
    }}
    .kpi-card {{
        background: white;
        padding: 14px 16px;
        border-radius: 10px;
        border-left: 4px solid {VTB_BLUE};
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
        margin-bottom: 8px;
    }}
    .kpi-card.accent {{ border-left-color: {VTB_RED}; }}
    .kpi-card.green {{ border-left-color: {VTB_GREEN}; }}
    .kpi-label {{ font-size: 12px; color: #475569; font-weight: 600; text-transform: uppercase; }}
    .kpi-value {{ font-size: 23px; font-weight: 800; color: {VTB_NAVY}; margin: 4px 0; }}
    .kpi-delta {{ font-size: 12.5px; font-weight: 600; color: {VTB_GREEN}; }}
    .kpi-delta.warn {{ color: {VTB_RED}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
    .stTabs [data-baseweb="tab"] {{
        background-color: #E2E8F0;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        font-weight: 600;
        color: #1E293B;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {VTB_NAVY} !important;
        color: white !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
summary = load_master_summary()
s26 = summary["2026E"]["TỔNG KHDN"]

with st.sidebar:
    st.markdown(f"<h3 style='color:{VTB_NAVY}; margin-bottom:4px;'>🏦 VietinBank KHDN</h3>", unsafe_allow_html=True)
    st.caption("Hệ thống Hỗ trợ Lập Kế hoạch, Phân bổ & Giám sát Tài chính 2027")
    st.divider()

    uploaded_xl = st.file_uploader(
        "📂 Nạp file Excel Kế hoạch tùy chỉnh (tùy chọn)",
        type=["xlsx"],
        help="Mặc định hệ thống sử dụng bộ dữ liệu chuẩn 155 Chi nhánh từ bài thi.",
    )
    st.markdown("#### ⚙️ Kịch bản Kế hoạch 2027")
    scen_choice = st.radio(
        "Chọn Kịch bản Tham chiếu:",
        ["Cơ sở (Đề xuất)", "Thận trọng", "Bứt phá", "Tùy chỉnh (What-If)"],
        index=0,
    )

    if scen_choice == "Thận trọng":
        d_gr_l, d_gr_s, d_gr_f = 0.095, 0.130, 0.199
        d_dep, d_casa, d_cir, d_cc, d_nfi = 0.135, 0.326, 0.222, 0.0084, 0.215
    elif scen_choice == "Bứt phá":
        d_gr_l, d_gr_s, d_gr_f = 0.140, 0.195, 0.265
        d_dep, d_casa, d_cir, d_cc, d_nfi = 0.185, 0.342, 0.209, 0.0074, 0.355
    else:
        d_gr_l, d_gr_s, d_gr_f = 0.119, 0.165, 0.240
        d_dep, d_casa, d_cir, d_cc, d_nfi = 0.16505, 0.334125, 0.21285, 0.007656, 0.29946

    with st.expander("🎛️ Tinh chỉnh Tham số Giả lập (What-If)", expanded=(scen_choice == "Tùy chỉnh (What-If)")):
        gr_large = st.slider("Tăng trưởng DN Lớn (%)", 5.0, 20.0, d_gr_l * 100, 0.5) / 100.0
        gr_sme = st.slider("Tăng trưởng SME (%)", 8.0, 26.0, d_gr_s * 100, 0.5) / 100.0
        gr_fdi = st.slider("Tăng trưởng FDI (%)", 10.0, 35.0, d_gr_f * 100, 0.5) / 100.0
        gr_dep = st.slider("Tăng trưởng Huy động KHDN (%)", 8.0, 25.0, d_dep * 100, 0.5) / 100.0
        casa_target = st.slider("Mục tiêu Tỷ trọng CASA (%)", 28.0, 38.0, d_casa * 100, 0.2) / 100.0
        cs_bps = st.slider("Biến động Credit Spread (bps)", -40, 40, 0, 2)
        ds_bps = st.slider("Biến động Deposit Spread (bps)", -40, 40, 0, 2)
        cir_target = st.slider("Mục tiêu CIR KHDN (%)", 18.0, 26.0, d_cir * 100, 0.2) / 100.0
        cc_target = st.slider("Chi phí Tín dụng / Dư nợ BQ (%)", 0.50, 1.20, d_cc * 100, 0.02) / 100.0
        nfi_gr = st.slider("Tăng trưởng Phí Dịch vụ NFI (%)", 10.0, 45.0, d_nfi * 100, 1.0) / 100.0

    st.divider()
    st.caption("⚖️ Trọng số Phân bổ Chi nhánh")
    w1 = st.slider("w1: Quy mô nền (%)", 10, 70, 40, 5)
    w2 = st.slider("w2: Tiềm năng địa bàn (%)", 5, 50, 25, 5)
    w3 = st.slider("w3: Hiệu suất 2026 (%)", 5, 50, 20, 5)
    w4 = st.slider("w4: An toàn & CASA (%)", 5, 40, 15, 5)
    npl_thresh = st.slider("Ngưỡng NPL khóa room (%)", 1.0, 2.2, 1.5, 0.1) / 100.0

df_b, df_track = load_base_datasets(uploaded_xl)

sim_plan = simulate_plan_2027(
    summary,
    gr_large=gr_large,
    gr_sme=gr_sme,
    gr_fdi=gr_fdi,
    gr_dep=gr_dep,
    casa_target=casa_target,
    credit_spread_delta_bps=cs_bps,
    deposit_spread_delta_bps=ds_bps,
    cir_target=cir_target,
    credit_cost=cc_target,
    nfi_growth=nfi_gr,
)

df_alloc = allocate_155_branches(
    df_b,
    w1=w1, w2=w2, w3=w3, w4=w4,
    npl_thresh=npl_thresh,
    target_loan27=sim_plan["loan_end"],
    target_dep27=sim_plan["dep_end"],
    target_casa27=sim_plan["casa_end"],
    target_nfi27=sim_plan["nfi"],
    target_pbt27=sim_plan["pbt"],
)
df_alloc = cluster_branches_kmeans(df_alloc)
df_track_full = compute_6m_tracking(df_alloc, df_track)
df_track_full = detect_anomalies_isolation_forest(df_track_full)
var_nii = decompose_nii_variance(df_track_full)

# ---------------------------------------------------------------------------
# TOP EXECUTIVE BANNER
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="vtb-header">
        <h1>🏦 VIETINBANK — KHDN AI PLANNING & PERFORMANCE COPILOT (2027)</h1>
        <p>Hệ thống Hỗ trợ Lập Kế hoạch Tài chính • Phân bổ Đa nhân tố 155 Chi nhánh • Radar Cảnh báo sớm & AI Copilot | Khối Khách hàng Doanh nghiệp</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Cards
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        f"""<div class="kpi-card">
        <div class="kpi-label">Dư nợ KHDN 2027P</div>
        <div class="kpi-value">{sim_plan['loan_end']:,.0f} tỷ</div>
        <div class="kpi-delta">▲ +{sim_plan['loan_growth']:.1%} YoY (26E: {s26['loan_end']:,.0f})</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""<div class="kpi-card">
        <div class="kpi-label">Huy động & CASA 2027P</div>
        <div class="kpi-value">{sim_plan['dep_end']:,.0f} tỷ</div>
        <div class="kpi-delta">▲ +{sim_plan['dep_growth']:.1%} | CASA: {sim_plan['casa_pct']:.1%} ({sim_plan['casa_end']:,.0f})</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""<div class="kpi-card">
        <div class="kpi-label">Tổng Thu nhập (TOI) 2027P</div>
        <div class="kpi-value">{sim_plan['toi']:,.0f} tỷ</div>
        <div class="kpi-delta">▲ +{sim_plan['toi']/s26['toi']-1:.1%} | Ngoài lãi: {sim_plan['non_int']/sim_plan['toi']:.1%}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""<div class="kpi-card green">
        <div class="kpi-label">Lợi nhuận Trước thuế 2027P</div>
        <div class="kpi-value">{sim_plan['pbt']:,.0f} tỷ</div>
        <div class="kpi-delta">▲ +{sim_plan['pbt_growth']:.1%} YoY | CIR: {sim_plan['cir']:.1%}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c5:
    red_cnt = int((df_track_full["RAG"] == "ĐỎ - Khẩn cấp").sum())
    st.markdown(
        f"""<div class="kpi-card accent">
        <div class="kpi-label">RAROC 27P / Cảnh báo 6T</div>
        <div class="kpi-value">{sim_plan['raroc_pretax']:.1%}</div>
        <div class="kpi-delta warn">🚨 {red_cnt}/155 CN Đỏ (Giả lập 6T/27)</div>
        </div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 5 INTERACTIVE TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Kế hoạch Tài chính & ML Dự báo",
    "🗺️ 2. Phân bổ Thông minh 155 Chi nhánh",
    "🚨 3. Radar Giám sát & Cảnh báo sớm 6T/27",
    "🤖 4. Trợ lý AI Copilot (Hỏi-Đáp)",
    "🏗️ 5. Kiến trúc AI & Kiểm soát Rủi ro",
])

# ===========================================================================
# TAB 1: STRATEGIC PLANNING & ML FORECASTING
# ===========================================================================
with tab1:
    st.subheader("1.1. Lộ trình Chiến lược KHDN (2025E – 2026E – 2027P) & Dự báo AI")
    col_l, col_r = st.columns([1.35, 1.0])

    with col_l:
        df_fc = forecast_quarterly_trajectory(summary, sim_plan["loan_end"], sim_plan["dep_end"])
        fig_fc = go.Figure()
        # Historical actuals
        fig_fc.add_trace(go.Scatter(
            x=df_fc["Ky"], y=df_fc["DuNo_ThucTe"], mode="lines+markers",
            name="Dư nợ KHDN Thực tế / 26E", line=dict(color=VTB_NAVY, width=3), marker=dict(size=7)
        ))
        # ML statistical baseline
        fig_fc.add_trace(go.Scatter(
            x=df_fc["Ky"], y=df_fc["DuNo_ML"], mode="lines",
            name="Xu hướng ML (Ridge + Mùa vụ)", line=dict(color="#94A3B8", width=2, dash="dot")
        ))
        # Strategic plan 2027
        fig_fc.add_trace(go.Scatter(
            x=df_fc["Ky"], y=df_fc["DuNo_KeHoach"], mode="lines+markers",
            name="Kế hoạch Đề xuất 2027P", line=dict(color=VTB_RED, width=3.5), marker=dict(size=8, symbol="diamond")
        ))
        # Confidence Interval band
        fut_mask = df_fc["CI_Upper95"].notna()
        fig_fc.add_trace(go.Scatter(
            x=pd.concat([df_fc.loc[fut_mask, "Ky"], df_fc.loc[fut_mask, "Ky"][::-1]]),
            y=pd.concat([df_fc.loc[fut_mask, "CI_Upper95"], df_fc.loc[fut_mask, "CI_Lower95"][::-1]]),
            fill="toself", fillcolor="rgba(0, 114, 188, 0.15)",
            line=dict(color="rgba(255,255,255,0)"), name="Khoảng tin cậy dự báo 95%"
        ))
        fig_fc.update_layout(
            title="Dự báo Quỹ đạo Dư nợ KHDN theo Quý (Tỷ đồng)",
            height=380, margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title="Tỷ đồng", template="plotly_white",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    with col_r:
        seg_df = pd.DataFrame({
            "Phân khúc": ["DN Lớn", "SME", "FDI"],
            "2026E": [
                summary["2026E"]["DN Lớn"]["loan_end"],
                summary["2026E"]["SME"]["loan_end"],
                summary["2026E"]["FDI"]["loan_end"],
            ],
            "2027P": [
                sim_plan["loan_segments"]["DN Lớn"],
                sim_plan["loan_segments"]["SME"],
                sim_plan["loan_segments"]["FDI"],
            ],
        })
        fig_seg = go.Figure(data=[
            go.Bar(name="2026E", x=seg_df["Phân khúc"], y=seg_df["2026E"], marker_color="#94A3B8", text=seg_df["2026E"].apply(lambda x: f"{x:,.0f}"), textposition="outside"),
            go.Bar(name="2027P (Giả lập)", x=seg_df["Phân khúc"], y=seg_df["2027P"], marker_color=VTB_BLUE, text=seg_df["2027P"].apply(lambda x: f"{x:,.0f}"), textposition="outside"),
        ])
        fig_seg.update_layout(
            barmode="group", title="Cơ cấu Dư nợ KHDN theo Phân khúc (Tỷ đồng)",
            height=380, margin=dict(l=20, r=20, t=45, b=20), template="plotly_white",
            yaxis_range=[0, max(seg_df["2027P"]) * 1.18],
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    st.markdown("#### 📋 Bảng Đối chiếu P&L & Hiệu quả Kinh doanh KHDN (2026E vs 2027P)")
    pnl_rows = [
        ("Dư nợ cho vay cuối kỳ (Tỷ)", s26["loan_end"], sim_plan["loan_end"]),
        ("Huy động vốn cuối kỳ (Tỷ)", s26["dep_end"], sim_plan["dep_end"]),
        ("Tiền gửi không kỳ hạn CASA (Tỷ)", s26["casa_end"], sim_plan["casa_end"]),
        ("Thu nhập lãi thuần Tín dụng - Credit NII (Tỷ)", s26["nii_cr"], sim_plan["nii_cr"]),
        ("Thu nhập lãi thuần Huy động - Deposit NII (Tỷ)", s26["nii_dep"], sim_plan["nii_dep"]),
        ("Tổng Thu nhập lãi thuần - NII (Tỷ)", s26["nii"], sim_plan["nii"]),
        ("Lãi thuần Dịch vụ - NFI (Tỷ)", s26["nfi"], sim_plan["nfi"]),
        ("Lãi thuần Ngoại hối FX & Thu khác (Tỷ)", s26["fx"], sim_plan["fx"]),
        ("Tổng Thu nhập hoạt động - TOI (Tỷ)", s26["toi"], sim_plan["toi"]),
        ("Chi phí Hoạt động - OPEX (Tỷ)", s26["opex"], sim_plan["opex"]),
        ("Lợi nhuận thuần trước Dự phòng - PPOP (Tỷ)", s26["ppop"], sim_plan["ppop"]),
        ("Chi phí Dự phòng Rủi ro Tín dụng (Tỷ)", s26["prov"], sim_plan["prov"]),
        ("Lợi nhuận Trước thuế - LNTT (Tỷ)", s26["pbt"], sim_plan["pbt"]),
    ]
    df_pnl = pd.DataFrame(pnl_rows, columns=["Chỉ tiêu (Đơn vị: Tỷ đồng)", "2026E (Ước TH)", "2027P (Giả lập)"])
    df_pnl["Chênh lệch (+/-)"] = df_pnl["2027P (Giả lập)"] - df_pnl["2026E (Ước TH)"]
    df_pnl["Tăng trưởng (% YoY)"] = df_pnl["Chênh lệch (+/-)"] / df_pnl["2026E (Ước TH)"]
    st.dataframe(
        df_pnl.style.format({
            "2026E (Ước TH)": "{:,.1f}",
            "2027P (Giả lập)": "{:,.1f}",
            "Chênh lệch (+/-)": "{:+,.1f}",
            "Tăng trưởng (% YoY)": "{:+.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ===========================================================================
# TAB 2: AI MULTI-FACTOR ALLOCATION (155 BRANCHES)
# ===========================================================================
with tab2:
    st.subheader("2.1. Phân cụm AI (K-Means) & Kết quả Phân bổ Chỉ tiêu 155 Chi nhánh")
    st.info(
        f"⚖️ **Công thức đang áp dụng:** Quy mô nền **{w1/(w1+w2+w3+w4):.0%}** | Tiềm năng địa bàn **{w2/(w1+w2+w3+w4):.0%}** | Hiệu suất 2026 **{w3/(w1+w2+w3+w4):.0%}** | An toàn & CASA **{w4/(w1+w2+w3+w4):.0%}** — Khóa bớt room khi NPL > **{npl_thresh:.1%}**, cộng thưởng nếu CASA >= 33% hoặc HĐ/DN >= 80%."
    )

    col_c1, col_c2 = st.columns([1.2, 1.0])
    with col_c1:
        fig_km = px.scatter(
            df_alloc,
            x="DuNo_Tong_26",
            y="CasaRatio_26",
            size="KH_DuNo_27P",
            color="Cum_AI",
            hover_name="TenCN",
            hover_data={"Vung": True, "Nhom": True, "NPL26": ":.2%", "Pct_Tang_DN_27P": ":.1%"},
            title="Phân cụm 155 Chi nhánh bằng AI K-Means (Quy mô vs Tỷ trọng CASA)",
            labels={"DuNo_Tong_26": "Dư nợ Nền 26E (Tỷ)", "CasaRatio_26": "Tỷ trọng CASA 26E"},
            template="plotly_white",
            height=410,
        )
        fig_km.update_yaxes(tickformat=".0%")
        fig_km.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0))
        st.plotly_chart(fig_km, use_container_width=True)

    with col_c2:
        reg_sum = df_alloc.groupby("Vung", as_index=False)[["DuNo_Tong_26", "KH_DuNo_27P", "KH_HuyDong_27P", "KH_CASA_27P", "KH_LNTT_27P"]].sum()
        reg_sum["Tang_DN"] = reg_sum["KH_DuNo_27P"] / reg_sum["DuNo_Tong_26"] - 1
        fig_reg = go.Figure(data=[
            go.Bar(name="Dư nợ 27P", x=reg_sum["Vung"], y=reg_sum["KH_DuNo_27P"], marker_color=VTB_NAVY, text=reg_sum["Tang_DN"].apply(lambda x: f"+{x:.1%}"), textposition="outside"),
            go.Bar(name="Huy động 27P", x=reg_sum["Vung"], y=reg_sum["KH_HuyDong_27P"], marker_color=VTB_BLUE),
        ])
        fig_reg.update_layout(
            barmode="group", title="Phân bổ Dư nợ & Huy động 2027P theo 5 Vùng (Tỷ đồng)",
            height=410, template="plotly_white", yaxis_range=[0, reg_sum["KH_DuNo_27P"].max() * 1.18],
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    st.markdown("#### 🔍 Tra cứu & Tải xuống Bảng Phân bổ Chi tiết 155 Chi nhánh")
    f_c1, f_c2, f_c3 = st.columns(3)
    with f_c1:
        sel_vung = st.multiselect("Lọc theo Vùng:", sorted(df_alloc["Vung"].unique()), default=[])
    with f_c2:
        sel_nhom = st.multiselect("Lọc theo Nhóm:", sorted(df_alloc["Nhom"].unique()), default=[])
    with f_c3:
        search_txt = st.text_input("Tìm tên Chi nhánh:", "")

    df_view = df_alloc.copy()
    if sel_vung: df_view = df_view[df_view["Vung"].isin(sel_vung)]
    if sel_nhom: df_view = df_view[df_view["Nhom"].isin(sel_nhom)]
    if search_txt: df_view = df_view[df_view["TenCN"].str.contains(search_txt, case=False, na=False)]

    show_cols = [
        "MaCN", "TenCN", "Vung", "Nhom", "DuNo_Tong_26", "TangRong_DN_27P", "KH_DuNo_27P",
        "Pct_Tang_DN_27P", "KH_HuyDong_27P", "KH_CASA_27P", "KH_CASA_Pct_27P", "KH_NFI_27P", "KH_LNTT_27P", "NPL26", "Cum_AI"
    ]
    st.dataframe(
        df_view[show_cols].style.format({
            "DuNo_Tong_26": "{:,.1f}", "TangRong_DN_27P": "{:+,.1f}", "KH_DuNo_27P": "{:,.1f}",
            "Pct_Tang_DN_27P": "{:+.1%}", "KH_HuyDong_27P": "{:,.1f}", "KH_CASA_27P": "{:,.1f}",
            "KH_CASA_Pct_27P": "{:.1%}", "KH_NFI_27P": "{:,.1f}", "KH_LNTT_27P": "{:,.1f}", "NPL26": "{:.2%}",
        }),
        use_container_width=True,
        height=340,
        hide_index=True,
    )

    # Export Excel Button
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_view[show_cols].to_excel(writer, index=False, sheet_name="PhanBo_ChiNhanh_2027")
    st.download_button(
        label="⬇️ Tải xuống Bảng Phân bổ Chi nhánh (.xlsx)",
        data=buf.getvalue(),
        file_name="VietinBank_KHDN_PhanBoChiNhanh_2027_Export.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ===========================================================================
# TAB 3: EARLY WARNING RADAR & VARIANCE DECOMPOSITION
# ===========================================================================
with tab3:
    st.subheader("3.1. Radar Giám sát Tiến độ & Phát hiện Bất thường 6T/2027 (Isolation Forest)")

    rag_counts = df_track_full["RAG"].value_counts()
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("🟢 XANH — Đạt tiến độ", f"{rag_counts.get('XANH - Đạt tiến độ', 0)} CN")
    r2.metric("🟡 VÀNG — Cần theo dõi", f"{rag_counts.get('VÀNG - Theo dõi', 0)} CN")
    r3.metric("🔴 ĐỎ — Can thiệp khẩn", f"{rag_counts.get('ĐỎ - Khẩn cấp', 0)} CN")
    r4.metric("🤖 Điểm Bất thường ML (>70)", f"{int((df_track_full['AI_Anomaly_Score'] >= 70).sum())} CN")

    col_w1, col_w2 = st.columns([1.25, 1.0])
    with col_w1:
        fig_anom = px.scatter(
            df_track_full,
            x="HT_DuNo_6T",
            y="HT_CASA_6T",
            color="RAG",
            size="AI_Anomaly_Score",
            hover_name="TenCN",
            hover_data={"HT_NFI_6T": ":.1%", "NPL_6T": ":.2%", "AI_Flag": True, "AI_Anomaly_Score": True},
            color_discrete_map={
                "XANH - Đạt tiến độ": VTB_GREEN,
                "VÀNG - Theo dõi": VTB_AMBER,
                "ĐỎ - Khẩn cấp": VTB_RED,
            },
            title="Bản đồ Sức khỏe 155 Chi nhánh 6T/2027 (% HT Dư nợ vs % HT CASA)",
            labels={"HT_DuNo_6T": "% Hoàn thành Dư nợ 6T", "HT_CASA_6T": "% Hoàn thành CASA 6T"},
            template="plotly_white",
            height=400,
        )
        fig_anom.add_vline(x=0.88, line_dash="dash", line_color=VTB_RED)
        fig_anom.add_hline(y=0.85, line_dash="dash", line_color=VTB_RED)
        fig_anom.update_xaxes(tickformat=".0%"); fig_anom.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_anom, use_container_width=True)

    with col_w2:
        # Waterfall Variance Decomposition for 6M NII
        fig_wf = go.Figure(go.Waterfall(
            name="NII Bridge",
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            x=["KH NII 6T", "Vol Tín dụng", "Vol Huy động", "Hụt CASA (Rate/Mix)", "Kéo giảm NPL", "Thực hiện NII 6T"],
            textposition="outside",
            y=[
                var_nii["KH_NII_6T"], var_nii["Vol_TinDung"], var_nii["Vol_HuyDong"],
                var_nii["Rate_CASA_Mix"], var_nii["Rate_NPL_Drag"], var_nii["TH_NII_6T"]
            ],
            text=[
                f"{var_nii['KH_NII_6T']:,.0f}", f"{var_nii['Vol_TinDung']:+,.0f}", f"{var_nii['Vol_HuyDong']:+,.0f}",
                f"{var_nii['Rate_CASA_Mix']:+,.0f}", f"{var_nii['Rate_NPL_Drag']:+,.0f}", f"{var_nii['TH_NII_6T']:,.0f}"
            ],
            connector={"line": {"color": "#64748B"}},
            increasing={"marker": {"color": VTB_GREEN}},
            decreasing={"marker": {"color": VTB_RED}},
            totals={"marker": {"color": VTB_NAVY}},
        ))
        fig_wf.update_layout(
            title="Bóc tách Chênh lệch NII 6T/2027 (Volume vs Rate/Mix)",
            height=400, template="plotly_white", yaxis_title="Tỷ đồng",
            yaxis_range=[0, max(var_nii["KH_NII_6T"], var_nii["TH_NII_6T"]) * 1.15],
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    st.markdown("#### 🚨 Danh sách Chi nhánh Cảnh báo ĐỎ / Bất thường cao (Ưu tiên xử lý)")
    df_alert = df_track_full[df_track_full["RAG"] != "XANH - Đạt tiến độ"].sort_values("AI_Anomaly_Score", ascending=False)
    alert_cols = ["MaCN", "TenCN", "Vung", "Nhom", "HT_DuNo_6T", "HT_HuyDong_6T", "HT_CASA_6T", "HT_NFI_6T", "NPL_6T", "RAG", "AI_Flag", "AI_Anomaly_Score"]
    st.dataframe(
        df_alert[alert_cols].style.format({
            "HT_DuNo_6T": "{:.1%}", "HT_HuyDong_6T": "{:.1%}", "HT_CASA_6T": "{:.1%}",
            "HT_NFI_6T": "{:.1%}", "NPL_6T": "{:.2%}", "AI_Anomaly_Score": "{:.1f}"
        }),
        use_container_width=True,
        height=310,
        hide_index=True,
    )

# ===========================================================================
# TAB 4: AI COPILOT CHATBOT
# ===========================================================================
with tab4:
    st.subheader("4.1. Trợ lý AI Phân tích & Đề xuất Hành động Điều hành KHDN")
    st.caption("Trợ lý AI truy vấn trực tiếp trên bộ dữ liệu 155 Chi nhánh & Mô hình Tài chính 2027 (Grounded Analytics — Không bịa số liệu).")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": copilot_answer("tóm tắt", df_track_full, sim_plan, var_nii),
            }
        ]

    # Quick Prompt Buttons for smooth live interview demo!
    q_cols = st.columns(4)
    quick_prompts = [
        ("🚨 Top 5 CN cảnh báo ĐỎ", "Tóm tắt Top 5 chi nhánh cảnh báo đỏ cần can thiệp khẩn cấp nhất?"),
        ("💧 Hụt CASA & TT 50/2026", "Phân tích tình trạng hụt CASA, cân đối vốn theo Thông tư 50/2026 và giải pháp?"),
        ("🗺️ Vùng & Biến động NII", "So sánh tiến độ 5 vùng địa lý và bóc tách nguyên nhân biến động NII 6T/2027?"),
        ("💳 Giải pháp tăng Phí NFI", "Phân tích tình trạng hụt thu phí dịch vụ NFI và đề xuất action plan bán chéo?"),
    ]
    for idx_q, (btn_lbl, prompt_txt) in enumerate(quick_prompts):
        if q_cols[idx_q].button(btn_lbl, use_container_width=True):
            st.session_state.chat_history.append({"role": "user", "content": prompt_txt})
            ans = copilot_answer(prompt_txt, df_track_full, sim_plan, var_nii)
            st.session_state.chat_history.append({"role": "assistant", "content": ans})

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_q := st.chat_input("Đặt câu hỏi phân tích cho Trợ lý AI (VD: Đề xuất giải pháp cho vùng chậm giải ngân...)"):
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        ans = copilot_answer(user_q, df_track_full, sim_plan, var_nii)
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
        with st.chat_message("assistant"):
            st.markdown(ans)

# ===========================================================================
# TAB 5: AI SYSTEM ARCHITECTURE & MODEL RISK GOVERNANCE
# ===========================================================================
with tab5:
    st.subheader("5.1. Kiến trúc Thiết kế Công cụ AI & Khung Kiểm soát Rủi ro Mô hình")
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown(
            """
            #### 🧱 1. Kiến trúc Dữ liệu & 4 Tầng Xử lý (End-to-End Pipeline)
            1. **Tầng Dữ liệu Nguồn (Data Ingestion):**
               - Dữ liệu nội bộ: Core Banking (Dư nợ, Huy động, CASA, Lãi suất), Hệ thống FTP nội bộ (ALCO), Hệ thống eFAST / TTQT / Bảo lãnh, Quản lý nhân sự RM.
               - Dữ liệu vĩ mô & địa bàn: Tăng trưởng GRDP tỉnh, vốn FDI đăng ký mới, mật độ KCN.
            2. **Tầng Lưu trữ & Đặc trưng (Data Warehouse & Feature Store):**
               - Chuẩn hóa theo mã Chi nhánh (`MaCN`), Phân khúc (`DN Lớn`, `SME`, `FDI`), cập nhật tự động T+1 (theo dõi ngày/tuần) và chốt tháng.
            3. **Tầng Động cơ AI & Tối ưu hóa (AI / ML Engine):**
               - *Dự báo chuỗi thời gian (Ridge + Seasonal Decomposition):* Ước tính quỹ đạo & dải tin cậy 95%.
               - *Phân cụm Chi nhánh (K-Means Clustering):* Nhóm hóa 155 chi nhánh theo hành vi thực chất thay vì chỉ nhìn quy mô.
               - *Phân bổ Đa nhân tố (Multi-Factor Engine):* Cân bằng Quy mô – Tiềm năng – Hiệu suất – An toàn vốn.
               - *Phát hiện Bất thường (Isolation Forest):* Chấm điểm rủi ro đa chiều (`0–100`) phát hiện hụt CASA/NFI ẩn sau tăng trưởng dư nợ.
            4. **Tầng Tương tác & Ra quyết định (Copilot & BI Layer):**
               - Bóc tách chênh lệch NII (Volume vs Rate/Mix) & sinh Gói hành động gắn sản phẩm cụ thể (`eFAST`, `SCF`, `Green UP`, `FX/L/C`).
            """
        )
    with col_a2:
        st.markdown(
            """
            #### 🛡️ 2. Kiểm soát Rủi ro Mô hình (Model Risk Management) & Quản trị
            *Nguyên tắc cốt lõi: **AI gợi ý (Decision Support) — Con người phê duyệt (Human-in-the-Loop)**.*

            | Loại Rủi ro | Biện pháp Kiểm soát trong Thiết kế |
            | :--- | :--- |
            | **1. Rủi ro Dữ liệu sai lệch / Thiếu nhất quán** | Tự động chạy *12 bài kiểm tra toàn vẹn (Audit Checks)* đối chiếu tổng 155 CN khớp 100% mục tiêu Khối (độ lệch = 0). |
            | **2. Rủi ro "Hộp đen" (Black-box Allocation)** | Không dùng mạng nơ-ron mờ đục để chia chỉ tiêu; sử dụng mô hình **Trọng số tuyến tính minh bạch + Hệ số thưởng/phạt công khai** để Chi nhánh tâm phục khẩu phục. |
            | **3. Rủi ro Ảo giác AI (LLM Hallucination)** | Trợ lý Copilot hoạt động theo kiến trúc **Grounded Analytics (Text-to-Code/DataFrame)**: mọi con số trả lời đều tính trực tiếp từ bảng dữ liệu chuẩn, không sinh số ngẫu nhiên. |
            | **4. Rủi ro Cú sốc Vĩ mô / Lệch chuẩn** | Tích hợp cơ chế **Đàm phán 2 vòng (Top-down & Bottom-up)** kết hợp dải trần/sàn (Cap/Floor) và kiểm thử Backtesting hàng quý. |
            | **5. Bảo mật Thông tin Ngân hàng** | Kiến trúc triển khai **On-premise / Private Cloud** trong hạ tầng nội bộ VietinBank, dữ liệu khách hàng được tổng hợp ở cấp Chi nhánh/Phân khúc (không lộ PII). |
            """
        )
