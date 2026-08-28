"""
prepare_data.py
===============
Transforms cleaned survey data into Biogeme-ready model inputs.

Usage
-----
    from prepare_data3 import prepare_shift_data

    df_shift = prepare_shift_data(sp4_pt_after)   # Binary shift model (Option A vs B)
"""

import numpy as np
import pandas as pd

from data_loader3 import (
    ID_COL,
    WINDOW_START, WINDOW_END,
)


# ---------------------------------------------------------------------------
# Shared internal helpers
# ---------------------------------------------------------------------------

# Keeps only weekday observations. Uses daytype_ok if present, otherwise
# falls back to RP_Joursem2_num == 1.
def _apply_weekday_filter(dfm):
    if "daytype_ok" in dfm.columns:
        return dfm[dfm["daytype_ok"] == 1].copy()
    return dfm[dfm["RP_Joursem2_num"] == 1].copy()


# Derives the ideal departure time in minutes as (ideal arrival − travel time).
# Falls back to actual departure time when the calculation produces NaN.
def _compute_ideal_dep(dfm):
    ideal_arr_min  = dfm["SP4_qintro_idealArrTime"] * 60.0
    tt_actual_min  = dfm["qsp4_Tps_TP_A"]
    actual_dep_min = dfm["sp4_actual_DepTime"] * 60.0
    ideal_dep_calc = ideal_arr_min - tt_actual_min
    dfm["idealDep_min"] = ideal_dep_calc.where(ideal_dep_calc.notna(), actual_dep_min)
    return dfm


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def prepare_shift_data(sp4_pt_after):
    """
    Prepare data for the binary shift model (Option A vs Option B).

    Parameters
    ----------
    sp4_pt_after : pd.DataFrame  (output of load_and_clean_data)

    Returns
    -------
    df_shift : pd.DataFrame   Biogeme-ready data with alternatives 1 and 2.
    """
    df = sp4_pt_after.copy()

    df = _apply_weekday_filter(df)
    df = df.dropna(subset=["qsp4_Choice", "qsp4_DepTime_TP_A", "qsp4_DepTime_TP_B"])
    df = df[df["qsp4_Choice"].isin([1, 2, 3])].copy()
    df = df[df["sp4_actual_DepTime"].between(5.0, 12.0)].copy()

    df = _compute_ideal_dep(df)
    df = df.dropna(subset=["idealDep_min"])
    df = df[df["idealDep_min"].between(240, 720)].copy()

    df["CHOICE"] = df["qsp4_Choice"].astype(int)
    df["AV_1"]   = 1
    df["AV_2"]   = 1
    df["AV_3"] = (df["qsp4_DepTime_TIM_C"].notna() & ~df["qsp4_DepTime_TIM_C"].isin([99999, -99999])).astype(int)

    df["depA_min"] = df["qsp4_DepTime_TP_A"] * 60.0
    df["depB_min"] = df["qsp4_DepTime_TP_B"] * 60.0
    df["depC_min"] = df["qsp4_DepTime_TIM_C"] * 60.0
    
    df = df[
    df["depA_min"].between(WINDOW_START, WINDOW_END) &
    df["depB_min"].between(WINDOW_START, WINDOW_END) &
    (df["AV_3"] == 0) | df["depC_min"].between(WINDOW_START, WINDOW_END)
    ].copy()

    df["SDE_1"] = (df["idealDep_min"] - df["depA_min"]).clip(lower=0) / 60.0
    df["SDL_1"] = (df["depA_min"] - df["idealDep_min"]).clip(lower=0) / 60.0
    df["SDE_2"] = (df["idealDep_min"] - df["depB_min"]).clip(lower=0) / 60.0
    df["SDL_2"] = (df["depB_min"] - df["idealDep_min"]).clip(lower=0) / 60.0
    df["SDE_3"] = (df["idealDep_min"] - df["depC_min"]).clip(lower=0) / 60.0
    df["SDL_3"] = (df["depC_min"] - df["idealDep_min"]).clip(lower=0) / 60.0
    
 
    df["TR_1"]   = df["qsp4_NbCorr_TP_A"].fillna(0)
    df["TR_2"]   = df["qsp4_NbCorr_TP_B"].fillna(0)
    df["PEAK_1"] = df["qsp4_SurctHP_TP_A"].fillna(0)
    df["PEAK_2"] = df["qsp4_SurctHP_TP_B"].fillna(0)

    df["CRWD_1"] = df["qsp4_Charge_TP_A"].fillna(1)
    df["CRWD_2"] = df["qsp4_Charge_TP_B"].fillna(1)
    for i in [1, 2]:
        df[f"CRWD2_{i}"] = (df[f"CRWD_{i}"] == 2).astype(int)
        df[f"CRWD3_{i}"] = (df[f"CRWD_{i}"] == 3).astype(int)
        df[f"CRWD4_{i}"] = (df[f"CRWD_{i}"] == 4).astype(int)
    
    
    df["TT_1"]  = df["qsp4_Tps_TP_A"].fillna(0)
    df["TT_2"]  = df["qsp4_Tps_TP_B"].fillna(0)
    df["COST_1"] = df["qsp4_CtTrip_TP_A"].fillna(0)
    df["COST_2"] = df["qsp4_CtTrip_TP_B"].fillna(0)
        
    #--- Car alternative calculations -----
    df["TT_3"]      = df["qsp4_Tps_TIM_C"].fillna(0)
    df["FUEL_3"] = df["qsp4_CtCarb_TIM_C"].fillna(0)
    df["SUR_3"]    = df["qsp4_CtSurctHP_TIM_C"].fillna(0)

    # --- Person-specific variable encoding ---

    # RP_CSPagr (0–4): separate dummy per level
    if "RP_CSPagr" in df.columns:
        for lvl in [2, 3, 4]:
            df[f"CSP_{lvl}"] = (df["RP_CSPagr"] == lvl).astype(int)

    # RP_regionID (1–7; 97 = missing): separate dummy per region
    if "RP_regionID" in df.columns:
        df["RP_regionID"] = df["RP_regionID"].replace(97, np.nan)
        for lvl in [2, 3, 4, 5, 6]:
            df[f"REG_{lvl}"] = (df["RP_regionID"] == lvl).astype(int)

    # RP_licence (1=yes; all else → 0)
    if "RP_licence" in df.columns:
        df["LICENCE"] = (df["RP_licence"] == 1).astype(int)

    # RP_Genre (1=man, 2=woman): dummy for woman
    if "RP_Genre" in df.columns:
        df["FEMALE"] = (df["RP_Genre"] == 2).astype(int)

    # RP_hhIncome: replace non-response codes with NaN, then flag missings with a dummy.
    # INC_MISSING=1 for all non-response observations; RP_hhIncome itself becomes 0 via fillna below.
    if "RP_hhIncome" in df.columns:
        df["RP_hhIncome"] = df["RP_hhIncome"].replace([97, 98, 99, -97, -98, -99], np.nan)
        df["INC_MISSING"] = df["RP_hhIncome"].isna().astype(int)
    
    if "RP_classdist" in df.columns:
        for lvl in [1, 2, 3]:
            df[f"DIST_{lvl}"] = (df["RP_classdist"] == lvl).astype(int)
    
    if "SP4_qintro_WorkHoursFlexibility" in df.columns:
        df["SP4_qintro_WorkHoursFlexibility"] = df["SP4_qintro_WorkHoursFlexibility"].replace([5, 6, 99999], np.nan)
        for lvl in [1, 2, 3, 4]:
            df[f"FLEX_{lvl}"] = (df["SP4_qintro_WorkHoursFlexibility"] == lvl).astype(int)
    
    if "RP_Motif_num" in df.columns:
        df["MOTIF_WORK"]  = (df["RP_Motif_num"].isin([2, 12])).astype(int)
        df["MOTIF_STUDY"] = (df["RP_Motif_num"].isin([1, 11])).astype(int)
        df["MOTIF_OTHER"] = (~df["RP_Motif_num"].isin([1, 2, 11, 12])).astype(int)
        
    if "RP_Mode_TP" in df.columns:
        df["RP_Mode_TP"] = df["RP_Mode_TP"].replace(99999, np.nan)
        for lvl in [1, 3, 4]:
            df[f"MODE_TP_{lvl}"] = (df["RP_Mode_TP"] == lvl).astype(int)
    
    if "RP_Freq_TP" in df.columns:
        df["RP_Freq_TP"] = df["RP_Freq_TP"].replace(99999, np.nan)
        df["LOG_FREQ_TP"] = np.log(df["RP_Freq_TP"].clip(lower=1))
        
    if "RP_Age" in df.columns:
        df["AGE_SQ"] = df["RP_Age"] ** 2

    # RP_langue_num: language region dummies (1=german, 2=french)
    if "RP_langue_num" in df.columns:
        for lvl in [1, 2]:
            df[f"LANG_{lvl}"] = (df["RP_langue_num"] == lvl).astype(int)

    # RP_UrbLevel: categorical dummies (1=urban, 2=suburban, 3=rural)
    if "RP_UrbLevel" in df.columns:
        for lvl in [1, 2, 3]:
            df[f"URB_{lvl}"] = (df["RP_UrbLevel"] == lvl).astype(int)

    # RP_TypeOrig: categorical dummies
    if "RP_TypeOrig" in df.columns:
        for lvl in [1, 2, 3]:
            df[f"ORIG_{lvl}"] = (df["RP_TypeOrig"] == lvl).astype(int)

    # domicile_travail: dummy for work trip
    if "domicile_travail" in df.columns:
        df["DOM_TRAV"] = (df["domicile_travail"] == 1).astype(int)


    if "RP_educationlevel" in df.columns:
        df["RP_educationlevel"] = df["RP_educationlevel"].replace(0, np.nan)
        for lvl in [1, 2, 3, 4]:
            df[f"EDU_{lvl}"] = (df["RP_educationlevel"] == lvl).astype(int)

    # -----------------------------------------

    df[ID_COL]   = pd.factorize(df[ID_COL].astype(str))[0] + 1
    df["OBS_ID"] = np.arange(len(df))
    df = df.select_dtypes(exclude=["object", "string"])
    df = df.fillna(0)
    df = df.sort_values(by=[ID_COL, "OBS_ID"]).reset_index(drop=True)
    
    inconsistent = ((df["CHOICE"] == 3) & (df["AV_3"] == 0)).sum()
    if inconsistent > 0:
        print(f"Warning: {inconsistent} observations where choice==3 but car not available")

    print(f"Shift data ready — {len(df)} choice tasks | {df[ID_COL].nunique()} respondents | alt3 available in {df['AV_3'].sum()} obs")
    return df
