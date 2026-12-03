"""Configuration and PhysioNet / CinC Challenge 2019 schema definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_PSV_DIR = DATA_DIR / "sample_psv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Official PhysioNet / Computing in Cardiology Challenge 2019 columns (40 features + 1 label)
VITAL_COLS = [
    "HR",      # Heart rate (beats per minute)
    "O2Sat",   # Pulse oximetry (%)
    "Temp",    # Temperature (Deg C)
    "SBP",     # Systolic BP (mm Hg)
    "MAP",     # Mean arterial pressure (mm Hg)
    "DBP",     # Diastolic BP (mm Hg)
    "Resp",    # Respiration rate (breaths per minute)
    "EtCO2",   # End tidal carbon dioxide (mm Hg)
]

LAB_COLS = [
    "BaseExcess",       # Measure of excess bicarbonate (mmol/L)
    "HCO3",             # Bicarbonate (mmol/L)
    "FiO2",             # Fraction of inspired oxygen (%)
    "pH",               # Arterial pH
    "PaCO2",            # Partial pressure of CO2 from arterial blood (mm Hg)
    "SaO2",             # Oxygen saturation from arterial blood (%)
    "AST",              # Aspartate transaminase (IU/L)
    "BUN",              # Blood urea nitrogen (mg/dL)
    "Alkalinephos",     # Alkaline phosphatase (IU/L)
    "Calcium",          # Calcium (mg/dL)
    "Chloride",         # Chloride (mmol/L)
    "Creatinine",       # Creatinine (mg/dL)
    "Bilirubin_direct", # Bilirubin direct (mg/dL)
    "Glucose",          # Serum glucose (mg/dL)
    "Lactate",          # Lactic acid (mg/dL)
    "Magnesium",        # Magnesium (mmol/dL)
    "Phosphate",        # Phosphate (mg/dL)
    "Potassium",        # Potassium (mmol/L)
    "Bilirubin_total",  # Total bilirubin (mg/dL)
    "TroponinI",        # Troponin I (ng/mL)
    "Hct",              # Hematocrit (%)
    "Hgb",              # Hemoglobin (g/dL)
    "PTT",              # Partial thromboplastin time (seconds)
    "WBC",              # Leukocyte count (count*10^3/uL)
    "Fibrinogen",       # Fibrinogen (mg/dL)
    "Platelets",        # Platelets (count*10^3/uL)
]

DEMO_COLS = [
    "Age",         # Years
    "Gender",      # Female (0) or Male (1)
    "Unit1",       # Administrative identifier for ICU unit (MICU)
    "Unit2",       # Administrative identifier for ICU unit (SICU)
    "HospAdmTime", # Hours between hospital admit and ICU admit
    "ICULOS",      # ICU length-of-stay (hours since ICU admit)
]

FEATURE_COLS = VITAL_COLS + LAB_COLS + DEMO_COLS
LABEL_COL = "SepsisLabel"
ALL_COLUMNS = FEATURE_COLS + [LABEL_COL]

# Core clinical features used for rolling time-window statistics and sequence modeling
KEY_WINDOW_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
KEY_WINDOW_LABS = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total", "BUN", "pH", "Glucose"]
ROLLING_WINDOWS = [3, 6, 12]  # hours

# Sequence window length for LSTM / GRU (hours of causal lookback)
SEQ_LEN = 12

# Clinical reference ranges (low, high) for ICU dashboard visual bands & anomaly detection
CLINICAL_RANGES = {
    "HR": (60.0, 100.0, "bpm"),
    "O2Sat": (94.0, 100.0, "%"),
    "Temp": (36.0, 38.0, "°C"),
    "SBP": (90.0, 140.0, "mmHg"),
    "MAP": (65.0, 105.0, "mmHg"),
    "DBP": (60.0, 90.0, "mmHg"),
    "Resp": (12.0, 20.0, "br/min"),
    "EtCO2": (35.0, 45.0, "mmHg"),
    "Lactate": (0.5, 2.0, "mmol/L"),
    "WBC": (4.0, 12.0, "10³/µL"),
    "Creatinine": (0.6, 1.3, "mg/dL"),
    "Platelets": (150.0, 400.0, "10³/µL"),
    "Bilirubin_total": (0.1, 1.2, "mg/dL"),
    "BUN": (7.0, 20.0, "mg/dL"),
    "pH": (7.35, 7.45, ""),
    "Glucose": (70.0, 140.0, "mg/dL"),
}

# Population physiological defaults used only when a feature has never been measured for a patient
POPULATION_DEFAULTS = {
    "HR": 82.0,
    "O2Sat": 97.5,
    "Temp": 36.9,
    "SBP": 120.0,
    "MAP": 80.0,
    "DBP": 64.0,
    "Resp": 18.0,
    "EtCO2": 36.0,
    "BaseExcess": 0.0,
    "HCO3": 24.0,
    "FiO2": 0.4,
    "pH": 7.39,
    "PaCO2": 40.0,
    "SaO2": 97.0,
    "AST": 32.0,
    "BUN": 16.0,
    "Alkalinephos": 82.0,
    "Calcium": 8.6,
    "Chloride": 105.0,
    "Creatinine": 0.95,
    "Bilirubin_direct": 0.25,
    "Glucose": 120.0,
    "Lactate": 1.4,
    "Magnesium": 2.0,
    "Phosphate": 3.4,
    "Potassium": 4.1,
    "Bilirubin_total": 0.7,
    "TroponinI": 0.04,
    "Hct": 32.0,
    "Hgb": 10.7,
    "PTT": 32.0,
    "WBC": 9.8,
    "Fibrinogen": 310.0,
    "Platelets": 215.0,
    "Age": 62.0,
    "Gender": 1.0,
    "Unit1": 0.5,
    "Unit2": 0.5,
    "HospAdmTime": -12.0,
    "ICULOS": 1.0,
}

# Random seed for reproducibility
DEFAULT_SEED = 42
