# -*- coding: utf-8 -*-
"""
Data Loader & Multi-Factor Allocation Engine for VietinBank KHDN 2027 Streamlit App.
Synchronized 100% with 03_DuLieu_Excel/VietinBank_KHDN_KeHoach2027_PhanBoChiNhanh.xlsx.
"""
import json
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
EXCEL_DEFAULT = os.path.abspath(
    os.path.join(BASE_DIR, "..", "03_DuLieu_Excel", "VietinBank_KHDN_KeHoach2027_PhanBoChiNhanh.xlsx")
)


def load_master_summary():
    json_path = os.path.join(DATA_DIR, "khdn_master_summary.json")
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_base_datasets(uploaded_excel=None):
    """Load 155-branch 2026E baseline and 6M/2027 tracking modifiers."""
    if uploaded_excel is not None:
        df_xl5 = pd.read_excel(uploaded_excel, sheet_name="5_DuLieu_155_ChiNhanh", skiprows=4, nrows=155)
        # Map columns cleanly if user uploads customized Excel
        col_map = {
            "Mã CN": "MaCN", "Tên Chi nhánh": "TenCN", "Vùng Địa lý": "Vung", "Nhóm Xếp hạng": "Nhom",
            "Dư nợ DN Lớn 26E": "DuNo_DNLon_26", "Dư nợ SME 26E": "DuNo_SME_26", "Dư nợ FDI 26E": "DuNo_FDI_26",
            "Huy động 26E": "HuyDong_26", "CASA 26E": "CASA_26", "NFI 26E": "NFI_26",
            "LNTT 26E": "LNTT_26", "NPL 26E (%)": "NPL26", "Hệ số Tiềm năng": "PotIdx",
            "Hệ số Hiệu suất": "PerfIdx", "Số RM KHDN": "SoRM"
        }
        df_b = df_xl5.rename(columns=col_map)
        df_b["DuNo_Tong_26"] = df_b["DuNo_DNLon_26"] + df_b["DuNo_SME_26"] + df_b["DuNo_FDI_26"]
    else:
        df_b = pd.read_csv(os.path.join(DATA_DIR, "branches_2026e.csv"), encoding="utf-8-sig")

    df_track = pd.read_csv(os.path.join(DATA_DIR, "tracking_6m2027.csv"), encoding="utf-8-sig")
    return df_b, df_track


def simulate_plan_2027(
    summary,
    gr_large=0.119,
    gr_sme=0.165,
    gr_fdi=0.240,
    gr_dep=0.1650497,
    casa_target=0.334125,
    credit_spread_delta_bps=0.0,
    deposit_spread_delta_bps=0.0,
    cir_target=0.212852,
    credit_cost=0.0076561,
    nfi_growth=0.299457,
):
    """Dynamic What-If Simulator matching Sheet 2 segment structure."""
    s26 = summary["2026E"]
    l26_l = s26["DN Lớn"]["loan_end"]
    l26_s = s26["SME"]["loan_end"]
    l26_f = s26["FDI"]["loan_end"]
    l26_tot = s26["TỔNG KHDN"]["loan_end"]

    l27_l = l26_l * (1 + gr_large)
    l27_s = l26_s * (1 + gr_sme)
    l27_f = l26_f * (1 + gr_fdi)
    l27_tot = l27_l + l27_s + l27_f

    l_avg_l = (l26_l + l27_l) / 2.0
    l_avg_s = (l26_s + l27_s) / 2.0
    l_avg_f = (l26_f + l27_f) / 2.0
    l_avg_tot = l_avg_l + l_avg_s + l_avg_f

    d26_tot = s26["TỔNG KHDN"]["dep_end"]
    d27_tot = d26_tot * (1 + gr_dep)
    d_avg_tot = (d26_tot + d27_tot) / 2.0
    casa27_tot = d27_tot * casa_target

    # Base weighted credit spread & deposit spread matching Excel Sheet 2
    base_cs_l, base_cs_s, base_cs_f = 0.0172, 0.0275, 0.0188
    cs_delta = credit_spread_delta_bps / 10000.0
    nii_cr = (
        l_avg_l * (base_cs_l + cs_delta)
        + l_avg_s * (base_cs_s + cs_delta)
        + l_avg_f * (base_cs_f + cs_delta)
    )

    # Deposit spread improves ~4.85 bps per +1% CASA increase (5.0% TD - 0.15% CASA)
    casa_boost = (casa_target - 0.334125) * 0.0485
    base_ds = 0.014402 + casa_boost + (deposit_spread_delta_bps / 10000.0)
    nii_dep = d_avg_tot * base_ds
    nii = nii_cr + nii_dep

    nfi26 = s26["TỔNG KHDN"]["nfi"]
    fx26 = s26["TỔNG KHDN"]["fx"]
    nfi27 = nfi26 * (1 + nfi_growth)
    fx27 = fx26 * (1 + 0.115428 + 0.55 * gr_fdi)
    toi = nii + nfi27 + fx27
    opex = toi * cir_target
    ppop = toi - opex
    prov = l_avg_tot * credit_cost
    pbt = ppop - prov

    rwa = l27_l * 0.87 + l27_s * 0.76 + l27_f * 0.84
    raroc = pbt / (0.10 * rwa)

    return {
        "loan_end": l27_tot,
        "loan_growth": l27_tot / l26_tot - 1,
        "loan_segments": {"DN Lớn": l27_l, "SME": l27_s, "FDI": l27_f},
        "dep_end": d27_tot,
        "dep_growth": gr_dep,
        "casa_end": casa27_tot,
        "casa_pct": casa_target,
        "loan_to_dep": l27_tot / d27_tot,
        "nii_cr": nii_cr,
        "nii_dep": nii_dep,
        "nii": nii,
        "nfi": nfi27,
        "fx": fx27,
        "non_int": nfi27 + fx27,
        "toi": toi,
        "opex": opex,
        "cir": cir_target,
        "ppop": ppop,
        "prov": prov,
        "pbt": pbt,
        "pbt_growth": pbt / s26["TỔNG KHDN"]["pbt"] - 1,
        "nim_on_loan": nii / l_avg_tot,
        "raroc_pretax": raroc,
        "rwa": rwa,
    }


def allocate_155_branches(
    df_b,
    w1=0.40,
    w2=0.25,
    w3=0.20,
    w4=0.15,
    npl_thresh=0.0150,
    npl_pen=0.45,
    casa_thresh=0.330,
    casa_bonus=0.25,
    dep_thresh=0.800,
    dep_bonus=0.20,
    target_loan27=1569880.0,
    target_dep27=1109942.9,
    target_casa27=370860.1,
    target_nfi27=7085.9,
    target_pbt27=35413.0,
):
    """Exact mirror of Excel Sheet 5 Multi-Factor Allocation Engine."""
    df = df_b.copy()
    w_sum = w1 + w2 + w3 + w4
    w1, w2, w3, w4 = w1 / w_sum, w2 / w_sum, w3 / w_sum, w4 / w_sum

    df["CasaRatio_26"] = df["CASA_26"] / df["HuyDong_26"]
    df["DepToLoan_26"] = df["HuyDong_26"] / df["DuNo_Tong_26"]

    # Safety & Liquidity Multiplier
    df["SafetyMult"] = np.where(
        df["NPL26"] > npl_thresh,
        npl_pen,
        1.0
        + np.where(df["CasaRatio_26"] >= casa_thresh, casa_bonus, 0.0)
        + np.where(df["DepToLoan_26"] >= dep_thresh, dep_bonus, 0.0),
    )

    s_scale = df["DuNo_Tong_26"] / df["DuNo_Tong_26"].sum()
    pot_raw = df["DuNo_Tong_26"] * df["PotIdx"]
    s_pot = pot_raw / pot_raw.sum()
    perf_raw = df["DuNo_Tong_26"] * df["PerfIdx"]
    s_perf = perf_raw / perf_raw.sum()
    safe_raw = df["DuNo_Tong_26"] * df["SafetyMult"]
    s_safe = safe_raw / safe_raw.sum()

    df["Share_TangRong_DN"] = w1 * s_scale + w2 * s_pot + w3 * s_perf + w4 * s_safe
    net_loan_add = target_loan27 - df["DuNo_Tong_26"].sum()
    df["TangRong_DN_27P"] = df["Share_TangRong_DN"] * net_loan_add
    df["KH_DuNo_27P"] = df["DuNo_Tong_26"] + df["TangRong_DN_27P"]
    df["Pct_Tang_DN_27P"] = df["KH_DuNo_27P"] / df["DuNo_Tong_26"] - 1.0

    # Deposit allocation (weights: 0.35 scale + 0.30 pot + 0.20 perf + 0.15 dep_cap)
    dep_cap_raw = df["HuyDong_26"] * (0.5 * df["PotIdx"] + 0.5 * df["PerfIdx"])
    s_dep_scale = df["HuyDong_26"] / df["HuyDong_26"].sum()
    s_dep_cap = dep_cap_raw / dep_cap_raw.sum()
    dep_share = 0.35 * s_dep_scale + 0.30 * s_pot + 0.20 * s_perf + 0.15 * s_dep_cap

    net_dep_add = target_dep27 - df["HuyDong_26"].sum()
    df["KH_HuyDong_27P"] = df["HuyDong_26"] + dep_share * net_dep_add

    net_casa_add = target_casa27 - df["CASA_26"].sum()
    df["KH_CASA_27P"] = df["CASA_26"] + (df["KH_HuyDong_27P"] / df["KH_HuyDong_27P"].sum()) * net_casa_add
    df["KH_CASA_Pct_27P"] = df["KH_CASA_27P"] / df["KH_HuyDong_27P"]

    net_nfi_add = target_nfi27 - df["NFI_26"].sum()
    df["KH_NFI_27P"] = df["NFI_26"] + (df["KH_DuNo_27P"] / df["KH_DuNo_27P"].sum()) * net_nfi_add

    net_pbt_add = target_pbt27 - df["LNTT_26"].sum()
    pbt_share = 0.6 * (df["KH_DuNo_27P"] / df["KH_DuNo_27P"].sum()) + 0.4 * (df["KH_CASA_27P"] / df["KH_CASA_27P"].sum())
    df["KH_LNTT_27P"] = df["LNTT_26"] + pbt_share * net_pbt_add

    # Quarterly Loan trajectory (Q1:20%, Q2:25%, Q3:25%, Q4:30%)
    df["KH_DuNo_Q1"] = df["DuNo_Tong_26"] + 0.20 * df["TangRong_DN_27P"]
    df["KH_DuNo_Q2"] = df["KH_DuNo_Q1"] + 0.25 * df["TangRong_DN_27P"]
    df["KH_DuNo_Q3"] = df["KH_DuNo_Q2"] + 0.25 * df["TangRong_DN_27P"]
    df["KH_DuNo_Q4"] = df["KH_DuNo_Q3"] + 0.30 * df["TangRong_DN_27P"]
    df["RM_Productivity_27P"] = df["KH_DuNo_27P"] / df["SoRM"]
    return df


def compute_6m_tracking(df_alloc, df_track):
    """Merge 155-branch 6M/2027 plan vs simulated actuals & assign RAG flags."""
    df = df_alloc.copy()
    df["KH_DuNo_6T"] = df["KH_DuNo_Q2"]
    df["TH_DuNo_6T"] = df["KH_DuNo_6T"] * df_track["LoanAch6M"].values
    df["HT_DuNo_6T"] = df["TH_DuNo_6T"] / df["KH_DuNo_6T"]

    df["KH_HuyDong_6T"] = df["HuyDong_26"] + 0.45 * (df["KH_HuyDong_27P"] - df["HuyDong_26"])
    df["TH_HuyDong_6T"] = df["KH_HuyDong_6T"] * df_track["DepAch6M"].values
    df["HT_HuyDong_6T"] = df["TH_HuyDong_6T"] / df["KH_HuyDong_6T"]

    df["KH_CASA_6T"] = df["CASA_26"] + 0.45 * (df["KH_CASA_27P"] - df["CASA_26"])
    df["TH_CASA_6T"] = df["KH_CASA_6T"] * df_track["CasaAch6M"].values
    df["HT_CASA_6T"] = df["TH_CASA_6T"] / df["KH_CASA_6T"]

    df["HT_NFI_6T"] = df_track["NFIAch6M"].values
    df["NPL_6T"] = np.maximum(0.002, df["NPL26"] + df_track["NPLDelta6M"].values)

    cond_red = (df["HT_DuNo_6T"] < 0.88) | (df["HT_CASA_6T"] < 0.85) | (df["NPL_6T"] > 0.018) | (df["HT_NFI_6T"] < 0.82)
    cond_amber = (df["HT_DuNo_6T"] < 0.95) | (df["HT_CASA_6T"] < 0.93) | (df["NPL_6T"] > 0.0145) | (df["HT_NFI_6T"] < 0.90)
    df["RAG"] = np.where(cond_red, "ĐỎ - Khẩn cấp", np.where(cond_amber, "VÀNG - Theo dõi", "XANH - Đạt tiến độ"))

    def get_flag(r):
        if r["NPL_6T"] > 0.018:
            return "Rủi ro NPL vượt ngưỡng (>1,8%)"
        if r["HT_CASA_6T"] < 0.85:
            return "Mất cân đối nguồn vốn / Hụt CASA"
        if r["HT_NFI_6T"] < 0.82:
            return "Hụt thu phí NFI (quên bán chéo)"
        if r["HT_DuNo_6T"] < 0.88:
            return "Chậm tiến độ giải ngân tín dụng"
        if r["NPL_6T"] > 0.0145:
            return "Theo dõi NPL tiệm cận 1,5%"
        return "Vận hành ổn định"

    df["AI_Flag"] = df.apply(get_flag, axis=1)
    df["ChenhLech_DuNo_6T"] = df["TH_DuNo_6T"] - df["KH_DuNo_6T"]
    df["ChenhLech_CASA_6T"] = df["TH_CASA_6T"] - df["KH_CASA_6T"]
    return df
