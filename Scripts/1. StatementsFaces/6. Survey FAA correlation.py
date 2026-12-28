# %% #######################################################################################################################
# Supplementary individual-difference analysis: Survey-FAA correlations (5,000 label-shuffling permutations + BH-FDR)
# and single-trial random-intercept LMM moderation checks (FAA ~ Condition * Survey + (1 | Participant))
# across Study 1 Just Faces (raw FAA) and Statements & Faces (politician-baselined FAA).
############################################################################################################################

# %% Cell 1: Configuration, Paths & Display Labels
import re
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"mne.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"statsmodels.*")

INTERACTIVE_SESSION = hasattr(sys, "ps1") or ("ipykernel" in sys.modules)

# ==============================================================================
# Configuration & Paths
# ==============================================================================
BATCH_NAME = "Batch_06_VirtualCz_8-12Hz"
FAA_METHOD = "diff"
BASELINE_TYPE = "politician"  # Options: 'raw', 'party', 'politician'

PROJECT_FOLDER = Path("DEFINE YOUR PROJECT FOLDER HERE")
DERIVATIVES_DIR = PROJECT_FOLDER / "bids" / "derivatives"
EEG_PROCESSED_DIR = DERIVATIVES_DIR / "processed" / BATCH_NAME
QC_DIR = DERIVATIVES_DIR / "quality_check" / BATCH_NAME

PROJECT_FOLDER_SURVEY = Path("DEFINE SURVEY FOLDER")
SURVEY_DIR = PROJECT_FOLDER_SURVEY / "survey"  # Remove subfolder if survey .sav files are placed directly in Scripts/

FIGURES_DIR = DERIVATIVES_DIR / "figures" / BATCH_NAME / FAA_METHOD / "FAA_survey"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Label-shuffling permutation settings
N_PERMS = 5000
RANDOM_SEED = 42

# Heatmap styling
HEATMAP_VMIN = -0.50
HEATMAP_VMAX = 0.50
NS_GREY_RGB = np.array([0.85, 0.85, 0.85])
NS_COLOR_WEIGHT = 0.28

# Auto-exclude flagged participants
EXCLUDE_SUBJECTS = {"sub-P03"}
flag_file = QC_DIR / "Flagged_Bad_F3_F4_Participants.csv"
if flag_file.exists():
    df_flags = pd.read_csv(flag_file)
    if not df_flags.empty and "Subject" in df_flags.columns:
        EXCLUDE_SUBJECTS.update(df_flags["Subject"].unique())

# Event Dictionaries
EVENTS_STATEMENTSFACES = {
    'GL/Klaver/left/negative/Climate': 5, 'GL/Klaver/left/negative/EU': 6, 'GL/Klaver/left/negative/Gender equality': 7,
    'GL/Klaver/left/negative/Immigration': 8, 'GL/Klaver/left/negative/Integration': 9, 'GL/Klaver/left/negative/Vegetarianism': 10,
    'GL/Klaver/right/negative/Climate': 11, 'GL/Klaver/right/negative/EU': 12, 'GL/Klaver/right/negative/Gender equality': 13,
    'GL/Klaver/right/negative/Immigration': 14, 'GL/Klaver/right/negative/Integration': 15, 'GL/Klaver/right/negative/Vegetarianism': 16,
    'GL/Klaver/left/neutral/Climate': 17, 'GL/Klaver/left/neutral/EU': 18, 'GL/Klaver/left/neutral/Gender equality': 19,
    'GL/Klaver/left/neutral/Immigration': 20, 'GL/Klaver/left/neutral/Integration': 21, 'GL/Klaver/left/neutral/Vegetarianism': 22,
    'GL/Klaver/right/neutral/Climate': 23, 'GL/Klaver/right/neutral/EU': 24, 'GL/Klaver/right/neutral/Gender equality': 25,
    'GL/Klaver/right/neutral/Immigration': 26, 'GL/Klaver/right/neutral/Integration': 27, 'GL/Klaver/right/neutral/Vegetarianism': 28,
    'GL/Klaver/left/positive/Climate': 29, 'GL/Klaver/left/positive/EU': 30, 'GL/Klaver/left/positive/Gender equality': 31,
    'GL/Klaver/left/positive/Immigration': 32, 'GL/Klaver/left/positive/Integration': 33, 'GL/Klaver/left/positive/Vegetarianism': 34,
    'GL/Klaver/right/positive/Climate': 35, 'GL/Klaver/right/positive/EU': 36, 'GL/Klaver/right/positive/Gender equality': 37,
    'GL/Klaver/right/positive/Immigration': 38, 'GL/Klaver/right/positive/Integration': 39, 'GL/Klaver/right/positive/Vegetarianism': 40,
    'GL/Timmermans/left/negative/Climate': 41, 'GL/Timmermans/left/negative/EU': 42, 'GL/Timmermans/left/negative/Gender equality': 43,
    'GL/Timmermans/left/negative/Immigration': 44, 'GL/Timmermans/left/negative/Integration': 45, 'GL/Timmermans/left/negative/Vegetarianism': 46,
    'GL/Timmermans/right/negative/Climate': 47, 'GL/Timmermans/right/negative/EU': 48, 'GL/Timmermans/right/negative/Gender equality': 49,
    'GL/Timmermans/right/negative/Immigration': 50, 'GL/Timmermans/right/negative/Integration': 51, 'GL/Timmermans/right/negative/Vegetarianism': 52,
    'GL/Timmermans/left/neutral/Climate': 53, 'GL/Timmermans/left/neutral/EU': 54, 'GL/Timmermans/left/neutral/Gender equality': 55,
    'GL/Timmermans/left/neutral/Immigration': 56, 'GL/Timmermans/left/neutral/Integration': 57, 'GL/Timmermans/left/neutral/Vegetarianism': 58,
    'GL/Timmermans/right/neutral/Climate': 59, 'GL/Timmermans/right/neutral/EU': 60, 'GL/Timmermans/right/neutral/Gender equality': 61,
    'GL/Timmermans/right/neutral/Immigration': 62, 'GL/Timmermans/right/neutral/Integration': 63, 'GL/Timmermans/right/neutral/Vegetarianism': 64,
    'GL/Timmermans/left/positive/Climate': 65, 'GL/Timmermans/left/positive/EU': 66, 'GL/Timmermans/left/positive/Gender equality': 67,
    'GL/Timmermans/left/positive/Immigration': 68, 'GL/Timmermans/left/positive/Integration': 69, 'GL/Timmermans/left/positive/Vegetarianism': 70,
    'GL/Timmermans/right/positive/Climate': 71, 'GL/Timmermans/right/positive/EU': 72, 'GL/Timmermans/right/positive/Gender equality': 73,
    'GL/Timmermans/right/positive/Immigration': 74, 'GL/Timmermans/right/positive/Integration': 75, 'GL/Timmermans/right/positive/Vegetarianism': 76,
    'PVV/Agema/left/negative/Climate': 77, 'PVV/Agema/left/negative/EU': 78, 'PVV/Agema/left/negative/Gender equality': 79,
    'PVV/Agema/left/negative/Immigration': 80, 'PVV/Agema/left/negative/Integration': 81, 'PVV/Agema/left/negative/Vegetarianism': 82,
    'PVV/Agema/right/negative/Climate': 83, 'PVV/Agema/right/negative/EU': 84, 'PVV/Agema/right/negative/Gender equality': 85,
    'PVV/Agema/right/negative/Immigration': 86, 'PVV/Agema/right/negative/Integration': 87, 'PVV/Agema/right/negative/Vegetarianism': 88,
    'PVV/Agema/left/neutral/Climate': 89, 'PVV/Agema/left/neutral/EU': 90, 'PVV/Agema/left/neutral/Gender equality': 91,
    'PVV/Agema/left/neutral/Immigration': 92, 'PVV/Agema/left/neutral/Integration': 93, 'PVV/Agema/left/neutral/Vegetarianism': 94,
    'PVV/Agema/right/neutral/Climate': 95, 'PVV/Agema/right/neutral/EU': 96, 'PVV/Agema/right/neutral/Gender equality': 97,
    'PVV/Agema/right/neutral/Immigration': 98, 'PVV/Agema/right/neutral/Integration': 99, 'PVV/Agema/right/neutral/Vegetarianism': 100,
    'PVV/Agema/left/positive/Climate': 101, 'PVV/Agema/left/positive/EU': 102, 'PVV/Agema/left/positive/Gender equality': 103,
    'PVV/Agema/left/positive/Immigration': 104, 'PVV/Agema/left/positive/Integration': 105, 'PVV/Agema/left/positive/Vegetarianism': 106,
    'PVV/Agema/right/positive/Climate': 107, 'PVV/Agema/right/positive/EU': 108, 'PVV/Agema/right/positive/Gender equality': 109,
    'PVV/Agema/right/positive/Immigration': 110, 'PVV/Agema/right/positive/Integration': 111, 'PVV/Agema/right/positive/Vegetarianism': 112,
    'PVV/Wilders/left/negative/Climate': 113, 'PVV/Wilders/left/negative/EU': 114, 'PVV/Wilders/left/negative/Gender equality': 115,
    'PVV/Wilders/left/negative/Immigration': 116, 'PVV/Wilders/left/negative/Integration': 117, 'PVV/Wilders/left/negative/Vegetarianism': 118,
    'PVV/Wilders/right/negative/Climate': 119, 'PVV/Wilders/right/negative/EU': 120, 'PVV/Wilders/right/negative/Gender equality': 121,
    'PVV/Wilders/right/negative/Immigration': 122, 'PVV/Wilders/right/negative/Integration': 123, 'PVV/Wilders/right/negative/Vegetarianism': 124,
    'PVV/Wilders/left/neutral/Climate': 125, 'PVV/Wilders/left/neutral/EU': 126, 'PVV/Wilders/left/neutral/Gender equality': 127,
    'PVV/Wilders/left/neutral/Immigration': 128, 'PVV/Wilders/left/neutral/Integration': 129, 'PVV/Wilders/left/neutral/Vegetarianism': 130,
    'PVV/Wilders/right/neutral/Climate': 131, 'PVV/Wilders/right/neutral/EU': 132, 'PVV/Wilders/right/neutral/Gender equality': 133,
    'PVV/Wilders/right/neutral/Immigration': 134, 'PVV/Wilders/right/neutral/Integration': 135, 'PVV/Wilders/right/neutral/Vegetarianism': 136,
    'PVV/Wilders/left/positive/Climate': 137, 'PVV/Wilders/left/positive/EU': 138, 'PVV/Wilders/left/positive/Gender equality': 139,
    'PVV/Wilders/left/positive/Immigration': 140, 'PVV/Wilders/left/positive/Integration': 141, 'PVV/Wilders/left/positive/Vegetarianism': 142,
    'PVV/Wilders/right/positive/Climate': 143, 'PVV/Wilders/right/positive/EU': 144, 'PVV/Wilders/right/positive/Gender equality': 145,
    'PVV/Wilders/right/positive/Immigration': 146, 'PVV/Wilders/right/positive/Integration': 147, 'PVV/Wilders/right/positive/Vegetarianism': 148,
}
ID_TO_EVENT = {v: k for k, v in EVENTS_STATEMENTSFACES.items()}
JF_EVENT_MAP = {201: ("PVV", "Agema"), 202: ("PVV", "Wilders"), 211: ("GL", "Klaver"), 212: ("GL", "Timmermans")}

SURVEY_BASE_COLS = [
    "avg_PIS_positive",
    "avg_PIS_negative",
    "valence_GL",
    "valence_PVV",
    "valence_Left_Politicians",
    "valence_Right_Politicians",
    "lr_Ideology",
]

SURVEY_DISPLAY_LABELS = {
    "avg_PIS_positive": "Average Positive PIS",
    "avg_PIS_negative": "Average Negative PIS",
    "valence_GL": "Valence In-party",
    "valence_PVV": "Valence Out-party",
    "valence_Left_Politicians": "Valence In-party Politicians",
    "valence_Right_Politicians": "Valence Out-party Politicians",
    "lr_Ideology": "Left-Right Ideology",
}

SF_FAA_COLS = ["FAA_PVV_right", "FAA_PVV_left", "FAA_GL_right", "FAA_GL_left"]
JF_FAA_COLS = ["FAA_JF_PVV", "FAA_JF_GL"]

CONDITION_DISPLAY_LABELS = {
    "FAA_PVV_right": "Congruent Out-party",
    "FAA_PVV_left": "Incongruent Out-party",
    "FAA_GL_right": "Incongruent In-party",
    "FAA_GL_left": "Congruent In-party",
    "FAA_JF_PVV": "Out-party",
    "FAA_JF_GL": "In-party",
}


# %% Cell 2: Extract FAA Trials, Participant Means & Survey Variables
print("=============================================================================================")
print(f"1. Extracting FAA Data (Baseline: {BASELINE_TYPE}, Batch: {BATCH_NAME}) & Survey Variables")
print("=============================================================================================")

subject_folders = sorted([d for d in EEG_PROCESSED_DIR.iterdir() if d.is_dir() and d.name.startswith("sub-")])

sf_trial_records = []
jf_trial_records = []

for subj_dir in subject_folders:
    subject = subj_dir.name
    if subject in EXCLUDE_SUBJECTS:
        continue

    eeg_dir = subj_dir / "eeg"
    sf_file = eeg_dir / f"{subject}_task-StatementsFaces_faa_{FAA_METHOD}-epo.fif"
    jf_file = eeg_dir / f"{subject}_task-JustFaces_faa_{FAA_METHOD}-epo.fif"
    if not (sf_file.exists() and jf_file.exists()):
        continue

    canon_subject = f"P{int(subject.replace('sub-P', ''))}"

    # --- Just Faces ---
    epochs_jf = mne.read_epochs(jf_file, preload=True, verbose=False)
    time_mask_jf = (epochs_jf.times >= 0.0) & (epochs_jf.times <= 1.2)
    mean_faa_jf_trials = np.mean(epochs_jf.get_data(picks="FAA")[:, 0, time_mask_jf], axis=-1)

    party_vals = {"GL": [], "PVV": []}
    pol_vals = {"Klaver": [], "Timmermans": [], "Agema": [], "Wilders": []}
    for idx, ev_id in enumerate(epochs_jf.events[:, 2]):
        if ev_id in JF_EVENT_MAP:
            party, pol = JF_EVENT_MAP[ev_id]
            val = float(mean_faa_jf_trials[idx])
            party_vals[party].append(val)
            pol_vals[pol].append(val)
            jf_trial_records.append(
                {
                    "Participant": canon_subject,
                    "Condition": f"FAA_JF_{party}",
                    "Face": party,
                    "Politician": pol,
                    "face_out": 0.5 if party == "PVV" else -0.5,
                    "FAA_Value": val,
                }
            )

    overall_mean = float(np.mean(mean_faa_jf_trials))
    party_means = {k: float(np.mean(v)) if v else overall_mean for k, v in party_vals.items()}
    pol_means = {
        k: float(np.mean(v)) if v else party_means.get("GL" if k in ("Klaver", "Timmermans") else "PVV", overall_mean)
        for k, v in pol_vals.items()
    }

    # --- Statements & Faces (Politician-baselined) ---
    epochs_sf = mne.read_epochs(sf_file, preload=True, verbose=False)
    time_mask_sf = (epochs_sf.times >= 0.0) & (epochs_sf.times <= 1.2)
    mean_faa_sf_trials = np.mean(epochs_sf.get_data(picks="FAA")[:, 0, time_mask_sf], axis=-1)

    for i, event_id in enumerate(epochs_sf.events[:, 2]):
        event_name = ID_TO_EVENT.get(event_id)
        if not event_name:
            continue
        parts = event_name.split("/")
        party, pol, statement = parts[0], parts[1], parts[2]
        raw_val = float(mean_faa_sf_trials[i])
        if BASELINE_TYPE == "party":
            final_val = raw_val - party_means.get(party, overall_mean)
        elif BASELINE_TYPE == "politician":
            final_val = raw_val - pol_means.get(pol, overall_mean)
        else:
            final_val = raw_val

        stmt_party = "GL" if statement == "left" else "PVV"
        sf_trial_records.append(
            {
                "Participant": canon_subject,
                "Condition": f"FAA_{party}_{statement}",
                "Face": party,
                "Politician": pol,
                "Statement": stmt_party,
                "face_out": 0.5 if party == "PVV" else -0.5,
                "stmt_out": 0.5 if stmt_party == "PVV" else -0.5,
                "incong": 0.5 if party != stmt_party else -0.5,
                "FAA_Value": final_val,
            }
        )

df_sf_trials = pd.DataFrame(sf_trial_records)
df_jf_trials = pd.DataFrame(jf_trial_records)

df_sf_wide = (
    df_sf_trials.groupby(["Participant", "Condition"])["FAA_Value"]
    .mean()
    .unstack("Condition")
    .reset_index()
)
df_jf_wide = (
    df_jf_trials.groupby(["Participant", "Condition"])["FAA_Value"]
    .mean()
    .unstack("Condition")
    .reset_index()
)


# --- Survey Extraction ---
def _resolve_pre_post_spss(sdir: Path):
    cands_post = sorted(sdir.glob("*post*experiment*.sav"), key=lambda p: p.stat().st_mtime, reverse=True)
    post_path = cands_post[0] if cands_post else None
    all_sav = sorted(sdir.glob("*.sav"), key=lambda p: p.stat().st_mtime, reverse=True)
    pre_path = next((p for p in all_sav if "post" not in p.name.lower()), None)
    return pre_path, post_path


def _extract_pid(raw):
    if pd.isna(raw):
        return None
    s = str(raw).strip().replace("\n", "").replace("\r", "")
    m = re.search(r"[_-]?[Pp]\s*([0-9]{1,3})\s*$", s)
    if m:
        return int(m.group(1))
    hits = re.findall(r"[Pp]\s*([0-9]{1,3})", s)
    return int(hits[-1]) if hits else None


def _clean_participants(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["pid_num"] = tmp["P_ID"].apply(_extract_pid)
    tmp = tmp[~tmp["P_ID"].astype(str).str.contains(r"(?i)\btest\b", na=False) & tmp["pid_num"].notna()].copy()
    tmp["Participant"] = tmp["pid_num"].apply(lambda n: f"P{int(n)}")
    return tmp.drop(columns=["pid_num"])


def _get_pis(df: pd.DataFrame, prefix: str) -> pd.Series:
    pis_map = {"nooit/zelden": 1, "soms": 2, "vaak": 3, "altijd": 4}
    cols = [c for c in df.columns if c.startswith(prefix)]
    frames = []
    for c in cols:
        s_str = df[c].astype(str).str.strip().str.lower()
        frames.append(s_str.map(pis_map).fillna(pd.to_numeric(s_str, errors="coerce")).astype(float))
    return pd.concat(frames, axis=1).mean(axis=1)


def _clean_numeric(s: pd.Series, limit: float) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip(), errors="coerce").clip(lower=0, upper=limit)


pre_path, post_path = _resolve_pre_post_spss(SURVEY_DIR)
if not pre_path:
    raise FileNotFoundError(f"No PRE .sav file found in {SURVEY_DIR}")

df_pre_clean = _clean_participants(pd.read_spss(pre_path))
df_post_clean = _clean_participants(pd.read_spss(post_path)) if post_path else pd.DataFrame()

df_survey = df_pre_clean[["Participant"]].copy()
df_survey["avg_PIS_positive"] = _get_pis(df_pre_clean, "PIS_positive_")
df_survey["avg_PIS_negative"] = _get_pis(df_pre_clean, "PIS_negative_")
df_survey["valence_PVV"] = _clean_numeric(df_pre_clean["AP_Party_PVV_1"], 10)
df_survey["valence_GL"] = _clean_numeric(df_pre_clean["AP_Party_GL_1"], 10)
df_survey["lr_Ideology"] = _clean_numeric(df_pre_clean["lr_placement_1"], 10)

if not df_post_clean.empty:
    for raw_c, clean_c in [
        ("AP_Wilders_1", "valence_Wilders"),
        ("AP_Agema_1", "valence_Agema"),
        ("AP_Klaver_1", "valence_Klaver"),
        ("AP_Timmermans_1", "valence_Timmermans"),
    ]:
        df_survey = df_survey.merge(
            df_post_clean[["Participant", raw_c]].rename(columns={raw_c: clean_c}),
            on="Participant",
            how="left",
        )
        df_survey[clean_c] = _clean_numeric(df_survey[clean_c], 10)

df_survey["valence_Right_Politicians"] = df_survey[["valence_Wilders", "valence_Agema"]].mean(axis=1)
df_survey["valence_Left_Politicians"] = df_survey[["valence_Klaver", "valence_Timmermans"]].mean(axis=1)

df_master = df_sf_wide.merge(df_jf_wide, on="Participant", how="inner").merge(df_survey, on="Participant", how="inner")
print(
    f"Aligned master dataset: N = {len(df_master)} participants | "
    f"SF trials = {len(df_sf_trials):,}, JF trials = {len(df_jf_trials):,}"
)


# %% Cell 3: Label-Shuffling Permutation Correlations (5,000 Iterations) & Tables
print("\n=============================================================================================")
print(f"2. Running Label-Shuffling Permutation Correlations ({N_PERMS:,} Iterations, BH-FDR)")
print("=============================================================================================")


def get_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p_str(p: float) -> str:
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.3f}"


def run_label_shuffle_correlations(
    df: pd.DataFrame,
    cols_y: list[str],
    cols_x: list[str],
    file_stem: str,
    caption: str,
    label: str,
    note_desc: str,
    n_perms: int = N_PERMS,
    seed: int = RANDOM_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    r_mat = np.full((len(cols_y), len(cols_x)), np.nan)
    p_raw_mat = np.full_like(r_mat, np.nan)
    rows = []

    for i, var_y in enumerate(cols_y):
        for j, var_x in enumerate(cols_x):
            sub = df[[var_x, var_y]].dropna()
            x = sub.iloc[:, 0].values
            y = sub.iloc[:, 1].values
            n_subs = len(sub)

            r_val, p_param = pearsonr(x, y)
            x_c = x - np.mean(x)
            y_c = y - np.mean(y)
            denom = np.sqrt(np.sum(x_c**2) * np.sum(y_c**2))

            null_r = np.empty(n_perms)
            for k in range(n_perms):
                null_r[k] = np.sum(x_c * rng.permutation(y_c)) / denom
            p_perm = float((np.sum(np.abs(null_r) >= np.abs(r_val)) + 1) / (n_perms + 1))

            r_mat[i, j] = r_val
            p_raw_mat[i, j] = p_perm
            rows.append(
                {
                    "Survey_Raw": var_y,
                    "Cond_Raw": var_x,
                    "Survey_Variable": SURVEY_DISPLAY_LABELS[var_y],
                    "FAA_Condition": CONDITION_DISPLAY_LABELS[var_x],
                    "N": n_subs,
                    "r": float(r_val),
                    "p_param": float(p_param),
                    "p_raw": p_perm,
                }
            )

    df_stats = pd.DataFrame(rows)
    _, p_fdr, _, _ = multipletests(df_stats["p_raw"].values, method="fdr_bh")
    df_stats["p_FDR"] = p_fdr

    p_fdr_mat = np.full_like(r_mat, np.nan)
    for _, row in df_stats.iterrows():
        ii = cols_y.index(row["Survey_Raw"])
        jj = cols_x.index(row["Cond_Raw"])
        p_fdr_mat[ii, jj] = row["p_FDR"]

    df_sorted = df_stats.sort_values(by=["p_FDR", "p_raw"], ascending=True, kind="mergesort").reset_index(drop=True)
    df_sorted["sig_FDR"] = df_sorted["p_FDR"].apply(get_stars)

    csv_df = pd.DataFrame(
        {
            "Survey Variable": df_sorted["Survey_Variable"],
            "FAA Condition": df_sorted["FAA_Condition"],
            "N": df_sorted["N"],
            "r": df_sorted["r"].map(lambda v: f"{v:.3f}"),
            "p_raw": df_sorted["p_raw"].map(fmt_p_str),
            "p_FDR": df_sorted["p_FDR"].map(fmt_p_str),
            "sig_FDR": df_sorted["sig_FDR"],
        }
    )
    csv_df.to_csv(FIGURES_DIR / f"{file_stem}.csv", index=False, encoding="utf-8-sig")

    tex_rows = [
        f"{r['Survey_Variable']} & {r['FAA_Condition']} & {r['r']:.3f}{r['sig_FDR']} & {fmt_p_str(r['p_raw'])} & {fmt_p_str(r['p_FDR'])} \\\\"
        for _, r in df_sorted.iterrows()
    ]
    n_display = int(df_sorted["N"].iloc[0])
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{threeparttable}",
        "\\begin{tabular}{@{}ll S[table-format=-1.3, table-space-text-post={***}] S[table-format=1.3] S[table-format=1.3]@{}}",
        "\\toprule",
        "\\textbf{Survey Variable} & \\textbf{FAA Condition} & {\\textbf{$r$}} & {\\textbf{$p_\\text{raw}$}} & {\\textbf{$p_\\text{FDR}$}} \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{tablenotes}",
        "\\footnotesize",
        (
            f"\\item \\textit{{Note.}} {note_desc} ($N = {n_display}$, {len(df_sorted)} tests). "
            f"PIS = Partisan Identity Scale; $r$ = Pearson correlation; $p_\\text{{raw}}$ = two-tailed "
            f"label-shuffling permutation $p$ ({n_perms:,} iterations); $p_\\text{{FDR}}$ = Benjamini--Hochberg "
            f"FDR-corrected $p$. Sorted by significance."
        ),
        "\\end{tablenotes}",
        "\\end{threeparttable}",
        "\\end{table}",
    ]
    (FIGURES_DIR / f"{file_stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(f"\n--- {file_stem} (N = {n_display}, {len(df_sorted)} tests) ---")
    print(f"  p_raw < .05: {(df_sorted['p_raw'] < 0.05).sum()}/{len(df_sorted)} | p_FDR < .05: {(df_sorted['p_FDR'] < 0.05).sum()}/{len(df_sorted)} (min p_FDR = {df_sorted['p_FDR'].min():.3f})")
    print(csv_df[["Survey Variable", "FAA Condition", "r", "p_raw", "p_FDR"]].head(6).to_string(index=False))

    return {"r": r_mat, "p_raw": p_raw_mat, "p_fdr": p_fdr_mat, "n": n_display, "df": df_sorted}


res_sf_corr = run_label_shuffle_correlations(
    df=df_master,
    cols_y=SURVEY_BASE_COLS,
    cols_x=SF_FAA_COLS,
    file_stem="corr_SF_politician_survey_stats",
    caption="Survey--FAA Correlations: Statements \\& Faces (Politician-Baselined)",
    label="tab:corr_SF_politician_survey",
    note_desc="Statements \\& Faces task with politician-level Just Faces baseline subtraction",
)

res_jf_corr = run_label_shuffle_correlations(
    df=df_master,
    cols_y=SURVEY_BASE_COLS,
    cols_x=JF_FAA_COLS,
    file_stem="corr_JF_raw_survey_stats",
    caption="Survey--FAA Correlations: Just Faces (Un-Baselined)",
    label="tab:corr_JF_raw_survey",
    note_desc="Just Faces task (raw un-baselined FAA)",
)


# %% Cell 4: Supplemental Single-Trial LMMs (FAA ~ Condition * Survey + (1 | Participant))
print("\n=============================================================================================")
print("3. Supplemental Single-Trial LMMs: FAA ~ Condition * Survey + (1 | Participant)")
print("=============================================================================================")


def _fit_mixedlm(formula: str, df: pd.DataFrame):
    m = smf.mixedlm(formula, data=df, groups=df["Participant"])
    for opt in ("powell", "nm", "lbfgs"):
        try:
            r = m.fit(reml=True, method=opt)
            if r.converged and np.all(np.isfinite(r.bse_fe.values)):
                return r
        except Exception:
            continue
    return m.fit(reml=True)


# --- Just Faces Single-Trial LMMs ---
jf_lmm_rows = []
for col in SURVEY_BASE_COLS:
    lbl = SURVEY_DISPLAY_LABELS[col]
    d_s = df_master[["Participant", col]].dropna().copy()
    d_s["z_surv"] = (d_s[col] - d_s[col].mean()) / d_s[col].std(ddof=1)
    df_l = df_jf_trials.merge(d_s[["Participant", "z_surv"]], on="Participant", how="inner").rename(columns={"FAA_Value": "faa"})
    res = _fit_mixedlm("faa ~ face_out * z_surv", df_l)
    for tk, tlbl in [("z_surv", "Survey Main Effect"), ("face_out:z_surv", "Face (Out − In) × Survey")]:
        jf_lmm_rows.append(
            {
                "Task": "Just Faces",
                "Survey": lbl,
                "Term": tlbl,
                "N": int(df_l["Participant"].nunique()),
                "Trials": int(len(df_l)),
                "b": float(res.fe_params[tk]),
                "SE": float(res.bse_fe[tk]),
                "z": float(res.tvalues[tk]),
                "p_raw": float(res.pvalues[tk]),
            }
        )
df_jf_lmm = pd.DataFrame(jf_lmm_rows)
df_jf_lmm["p_FDR"] = multipletests(df_jf_lmm["p_raw"].values, method="fdr_bh")[1]

# --- Statements & Faces (Politician-Baselined) Single-Trial LMMs ---
sf_lmm_rows = []
for col in SURVEY_BASE_COLS:
    lbl = SURVEY_DISPLAY_LABELS[col]
    d_s = df_master[["Participant", col]].dropna().copy()
    d_s["z_surv"] = (d_s[col] - d_s[col].mean()) / d_s[col].std(ddof=1)
    df_l = df_sf_trials.merge(d_s[["Participant", "z_surv"]], on="Participant", how="inner").rename(columns={"FAA_Value": "faa"})
    res = _fit_mixedlm("faa ~ (face_out + stmt_out + incong) * z_surv", df_l)
    for tk, tlbl in [
        ("z_surv", "Survey Main Effect"),
        ("face_out:z_surv", "Face (Out − In) × Survey"),
        ("stmt_out:z_surv", "Statement (Right − Left) × Survey"),
        ("incong:z_surv", "Incongruence (Incong − Cong) × Survey"),
    ]:
        sf_lmm_rows.append(
            {
                "Task": "Statements & Faces",
                "Survey": lbl,
                "Term": tlbl,
                "N": int(df_l["Participant"].nunique()),
                "Trials": int(len(df_l)),
                "b": float(res.fe_params[tk]),
                "SE": float(res.bse_fe[tk]),
                "z": float(res.tvalues[tk]),
                "p_raw": float(res.pvalues[tk]),
            }
        )
df_sf_lmm = pd.DataFrame(sf_lmm_rows)
df_sf_lmm["p_FDR"] = multipletests(df_sf_lmm["p_raw"].values, method="fdr_bh")[1]

df_lmm_all = pd.concat([df_sf_lmm, df_jf_lmm], ignore_index=True)
df_lmm_all.to_csv(FIGURES_DIR / "lmm_survey_faa_moderation.csv", index=False, encoding="utf-8-sig")

for tsk, grp in df_lmm_all.groupby("Task", sort=False):
    n_raw = int((grp["p_raw"] < 0.05).sum())
    n_fdr = int((grp["p_FDR"] < 0.05).sum())
    print(f"\n--- Single-Trial LMM: {tsk} (N={grp['N'].iloc[0]}, Trials={grp['Trials'].iloc[0]:,}, {len(grp)} tests) | p_raw<.05: {n_raw}, p_FDR<.05: {n_fdr} (min p_FDR={grp['p_FDR'].min():.3f}) ---")
    print(grp.sort_values("p_raw")[["Survey", "Term", "b", "SE", "z", "p_raw", "p_FDR"]].head(6).to_string(index=False))

# Export LaTeX table for SF Single-Trial LMM Moderation
sf_st_sorted = df_sf_lmm.sort_values(by=["p_FDR", "p_raw"], ascending=True, kind="mergesort")
tex_lmm_rows = []
for _, r in sf_st_sorted.iterrows():
    term_tex = str(r["Term"]).replace("−", "--").replace("×", "$\\times$")
    tex_lmm_rows.append(
        f"{r['Survey']} & {term_tex} & {r['b']:.3f}{get_stars(r['p_FDR'])} & {r['SE']:.3f} & {r['z']:.2f} & {fmt_p_str(r['p_raw'])} & {fmt_p_str(r['p_FDR'])} \\\\"
    )

tex_lmm_lines = [
    "\\begin{table}[htbp]",
    "\\centering",
    "\\caption{Single-Trial LMM Survey Moderation of Statements \\& Faces FAA (Politician-Baselined)}",
    "\\label{tab:lmm_survey_faa_moderation}",
    "\\begin{threeparttable}",
    "\\scriptsize",
    "\\begin{tabular}{@{}ll S[table-format=-1.3, table-space-text-post={***}] S[table-format=1.3] S[table-format=-1.2] S[table-format=1.3] S[table-format=1.3]@{}}",
    "\\toprule",
    "\\textbf{Survey Predictor} & \\textbf{Effect Term} & {\\textbf{$b$}} & {\\textbf{SE}} & {\\textbf{$z$}} & {\\textbf{$p_\\text{raw}$}} & {\\textbf{$p_\\text{FDR}$}} \\\\",
    "\\midrule",
    *tex_lmm_rows,
    "\\bottomrule",
    "\\end{tabular}",
    "\\begin{tablenotes}",
    "\\footnotesize",
    (
        f"\\item \\textit{{Note.}} Single-trial random-intercept LMMs ($N = {int(sf_st_sorted['N'].iloc[0])}$, "
        f"{int(sf_st_sorted['Trials'].iloc[0]):,} trials) predicting politician-baselined Statements \\& Faces FAA from "
        f"orthogonal Face Party, Statement Party, and Incongruence contrasts, each standardized survey predictor, "
        f"and their interactions. BH-FDR applied across all 28 tests. Sorted by significance."
    ),
    "\\end{tablenotes}",
    "\\end{threeparttable}",
    "\\end{table}",
]
(FIGURES_DIR / "lmm_survey_faa_moderation.tex").write_text("\n".join(tex_lmm_lines) + "\n", encoding="utf-8")


# %% Cell 5: Master 2-Panel Heatmap Figure
print("\n=============================================================================================")
print("4. Rendering Master 2-Panel Survey-FAA Correlation Heatmap")
print("=============================================================================================")


def _blend_ns_color(rgb: np.ndarray) -> np.ndarray:
    return NS_COLOR_WEIGHT * rgb + (1.0 - NS_COLOR_WEIGHT) * NS_GREY_RGB


def _is_dark_rgb(rgb: np.ndarray) -> bool:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) < 0.46


plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#777777", "axes.linewidth": 0.9})
cmap = plt.get_cmap("RdBu_r")
norm = mcolors.TwoSlopeNorm(vmin=HEATMAP_VMIN, vcenter=0.0, vmax=HEATMAP_VMAX)

panels = [
    {
        "title": f"A. Just Faces\nNot Baselined\n(N = {res_jf_corr['n']})",
        "cols": JF_FAA_COLS,
        "res": res_jf_corr,
    },
    {
        "title": f"B. Statements & Faces\nPolitician-Baselined\n(N = {res_sf_corr['n']})",
        "cols": SF_FAA_COLS,
        "res": res_sf_corr,
    },
]

y_labels = [SURVEY_DISPLAY_LABELS[c] for c in SURVEY_BASE_COLS]
n_rows = len(y_labels)
cell_in = 0.72
gap_panel_in = 0.95
gap_cbar_in = 0.55
cbar_w_in = 0.28
left_in = 2.45
right_in = 0.90
top_in = 1.85
bottom_in = 1.55

panel_widths = [len(p["cols"]) * cell_in for p in panels]
panel_h_in = n_rows * cell_in
fig_w_in = left_in + sum(panel_widths) + gap_panel_in + gap_cbar_in + cbar_w_in + right_in
fig_h_in = bottom_in + panel_h_in + top_in

fig = plt.figure(figsize=(fig_w_in, fig_h_in), facecolor="white")
axes = []
x_cur = left_in
for idx, pw in enumerate(panel_widths):
    ax = fig.add_axes([x_cur / fig_w_in, bottom_in / fig_h_in, pw / fig_w_in, panel_h_in / fig_h_in])
    axes.append(ax)
    x_cur += pw + (gap_panel_in if idx == 0 else 0.0)

cbar_ax = fig.add_axes([(x_cur + gap_cbar_in) / fig_w_in, bottom_in / fig_h_in, cbar_w_in / fig_w_in, panel_h_in / fig_h_in])

for pidx, (ax, pinfo) in enumerate(zip(axes, panels)):
    r_m = pinfo["res"]["r"]
    p_m = pinfo["res"]["p_raw"]
    pf_m = pinfo["res"]["p_fdr"]
    n_c = len(pinfo["cols"])

    rgb_grid = np.ones((n_rows, n_c, 3), dtype=float)
    for i in range(n_rows):
        for j in range(n_c):
            base_rgb = np.array(cmap(norm(np.clip(r_m[i, j], HEATMAP_VMIN, HEATMAP_VMAX)))[:3])
            rgb_grid[i, j] = base_rgb if p_m[i, j] < 0.05 else _blend_ns_color(base_rgb)

    ax.imshow(rgb_grid, aspect="equal", interpolation="nearest", zorder=1)
    ax.set_xticks(np.arange(-0.5, n_c, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1, zorder=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n_rows):
        for j in range(n_c):
            rv, pv, pfv = r_m[i, j], p_m[i, j], pf_m[i, j]
            if pv < 0.05:
                stars = get_stars(pv)
                fdr_tag = "\n(FDR)" if pfv < 0.05 else ""
                txt_col = "white" if _is_dark_rgb(rgb_grid[i, j]) else "#111111"
                ax.text(j, i, f"{rv:.2f}{stars}{fdr_tag}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col, zorder=5)
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False, edgecolor="#111111", linewidth=1.5, zorder=4))
            else:
                ax.text(j, i, f"{rv:.2f}", ha="center", va="center", fontsize=8.2, color="#666666", zorder=3)

    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels([CONDITION_DISPLAY_LABELS[c] for c in pinfo["cols"]], rotation=32, ha="right", rotation_mode="anchor", fontsize=9.0)
    ax.tick_params(axis="x", length=3, pad=4)

    ax.set_yticks(np.arange(n_rows))
    if pidx == 0:
        ax.set_yticklabels(y_labels, fontsize=9.8)
        ax.set_ylabel("Survey Variable", fontsize=11.0, fontweight="bold", labelpad=10)
        ax.tick_params(axis="y", length=3, pad=4)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#666666")
        spine.set_linewidth(0.95)
    ax.set_title(pinfo["title"], fontsize=10.2, fontweight="bold", pad=12, linespacing=1.28)

sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Pearson's r", fontsize=10.8, fontweight="bold", labelpad=10)
cbar.set_ticks([-0.50, -0.25, 0.0, 0.25, 0.50])
cbar.ax.tick_params(labelsize=9.4)
cbar.outline.set_edgecolor("#666666")
cbar.outline.set_linewidth(0.9)

pos0, pos1 = axes[0].get_position(), axes[-1].get_position()
xc = 0.5 * (pos0.x0 + pos1.x1)
fig.text(xc, 0.968, "Survey–FAA Cross-Correlations in Study 1", ha="center", va="top", fontsize=13.0, fontweight="bold", color="#111111")
fig.text(
    xc,
    0.922,
    f"Label-shuffling permutation tests ({N_PERMS:,} iterations)  |  Full color & bold: $p_{{\\mathrm{{raw}}}} < .05$ (*)  |  Greyed out: n.s.",
    ha="center",
    va="top",
    fontsize=9.2,
    color="#333333",
)
fig.text(xc, 0.022, "FAA Condition", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#111111")

fig_path = FIGURES_DIR / "heatmap_survey_faa_correlations_master.jpg"
fig.savefig(fig_path, dpi=300, format="jpg", bbox_inches="tight", pad_inches=0.22, facecolor="white")
if INTERACTIVE_SESSION:
    plt.show()
else:
    plt.close(fig)

print(f"\nSaved Master Heatmap: {fig_path}")
print(f"All publication tables & figure saved to: {FIGURES_DIR}")
print("=============================================================================================")
# %%
