"""
data_loader.py
==============
Loads and cleans the SP/RP survey data.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SPECIAL_MISSING = [99999, -99999]

ID_COL         = "TIPID"
SP_COL         = "SPexercice"
RP_DEPTIME_COL = "RP_DepTime"
FIXDEP_COL     = "SP4_qintro_flex_fixedDepTime"

SOCIO_COLS = [
    # Existing sociodemographic columns in the data
    "RP_educationlevel", "RP_Age", "RP_Genre", "RP_hhIncome", "RP_NbHH", "RP_UrbLevel", "RP_CSPagr", "RP_CSP", "RP_regionID",
    "RP_ebike", "RP_licence", "RP_AboTP",
    "RP_AboAG", "RP_AboDT", "RP_AboCom", "RP_AboParcours",
    "RP_AboSeven25", "RP_Marche", "RP_Tps_ele_Velo", "RP_Tps_Velo",
    "RP_Velo", "RP_TPs_tot_TP", "RP_Tps_trip_TP", "RP_VP", "RP_possVP",
    "RP_classdist", "RP_distTP", "OD_PeakHour", "RP_TypeDest",
    "RP_TypeOrig",
    "RP_langue_num",
    "RP_Motif_num",
    "SP4_qintro_WorkHoursFlexibility",
    "domicile_travail",
    "RP_Mode_TP",
    "RP_Freq_TP",
    "RP_distVP",
    "RP_Risque_ret_TP",
    "RP_Tps_ret_TP",
]

EXCLUSION_COLS_SP = [
    "excl_ResponseTime",
    "Exclude1", "Exclude2", "excl_TpsRab_error", "excl_sp4_nbcorr_error",
    "ExcudeSP4weekend", "exclude_ph_wrong",
]
EXCLUSION_COLS_RP = EXCLUSION_COLS_SP

# Time window
WINDOW_START = 5 * 60         # 300 minutes (5:00)
WINDOW_END   = 12 * 60        # 720 minutes (12:00)

# ---------------------------------------------------------------------------
# Others
# ---------------------------------------------------------------------------
_KEY_COLS_NUMERIC = [
    SP_COL, RP_DEPTIME_COL, "excl_ResponseTime", "exclude_ph_wrong",
    "ExcudeSP123_ErrorOvercost", "excl_MA-NT-SP1", "Exclude3a",
    "excl_SP2_NT-LR", "Exclude4", "excl_SP3_worst", "excl_SP3_NT-LR",
    "Exclude3b", "ExcudeSP4weekend", "no-rep_SP1", "no-rep_SP2",
    "no-rep_SP3", "non_rep_SP4",
]


# Drops rows where any exclusion flag column equals 1.
# Only considers columns that are actually present in df.
def _apply_exclusions(df, excl_cols):
    present = [c for c in excl_cols if c in df.columns]
    mask = pd.Series(False, index=df.index)
    if present:
        mask = df[present].eq(1).any(axis=1)
    return df.loc[~mask].copy()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_clean_data(data_dir=None, load_rp=True):
  
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "Submission/data"
    else:
        data_dir = Path(data_dir)

    df_SP = pd.read_excel(data_dir / "DataSurveySP_2021_distributed.xlsx")

    DF_SP4    = df_SP.loc[df_SP[SP_COL] == 4].copy()
    DF_SP4_PT = DF_SP4.loc[DF_SP4["RP_Mode_num"] == 2].copy()

    # Replace special missing codes with NaN
    for df in [DF_SP4, DF_SP4_PT]:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].replace(SPECIAL_MISSING, np.nan)

    # Ensure key columns are numeric
    for c in _KEY_COLS_NUMERIC:
        for df in [DF_SP4, DF_SP4_PT]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    sp4_after    = _apply_exclusions(DF_SP4,    EXCLUSION_COLS_SP)
    sp4_pt_after = _apply_exclusions(DF_SP4_PT, EXCLUSION_COLS_SP)

    print(
        f"After exclusions — "
        f"SP4: {len(sp4_after)} rows ({sp4_after[ID_COL].nunique()} respondents) | "
        f"SP4 PT: {len(sp4_pt_after)} rows ({sp4_pt_after[ID_COL].nunique()} respondents)"
        , end=""
    )

    if load_rp:
        df_RP = pd.read_excel(data_dir / "DataSurveyRP_2021_distributed.xlsx")
        DF_RP = df_RP.copy()
        for c in DF_RP.columns:
            if pd.api.types.is_numeric_dtype(DF_RP[c]):
                DF_RP[c] = DF_RP[c].replace(SPECIAL_MISSING, np.nan)
        for c in _KEY_COLS_NUMERIC:
            if c in DF_RP.columns:
                DF_RP[c] = pd.to_numeric(DF_RP[c], errors="coerce")
        rp_after = _apply_exclusions(DF_RP, EXCLUSION_COLS_RP)
        print(f" | RP: {len(rp_after)} rows ({rp_after[ID_COL].nunique()} respondents)")
    else:
        rp_after = None
        print()

    return sp4_after, sp4_pt_after, rp_after
