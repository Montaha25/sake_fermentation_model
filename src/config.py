"""
Configuration for the Sake Fermentation Predictive Model.
Centralizes hyperparameters, feature definitions, and exclusion lists.

Design note: Sensory evaluation features (texture, flavor flags, alcohol
burn) are explicitly excluded because they are measured during the same
WSET tasting session as the target variable — including them would
constitute data leakage.
"""

from pathlib import Path

# =============================================================================
# PATH CONFIGURATION
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================
MISSING_VALUES = ['NA', 'N/A', '', ' ', 'nan', 'NaN', 'NULL', 'null']

TARGET_VARIABLES = {
    'quality_score': 'WSET_Total_Score',
    'consumer_acceptability': 'Consumer_Acceptability_Score',
    'abv': 'Final_ABV_Percent',
    'smv': 'Final_SMV',
    'final_acidity': 'Final_Acidity',
    'amino_acidity': 'Amino_Acidity',
}

PRIMARY_TARGET = 'WSET_Total_Score'

# Columns with more than this % missing are dropped
MAX_MISSING_PCT = 50

# =============================================================================
# FEATURE GROUPS — process / input variables only
# =============================================================================
RICE_FEATURES = [
    'Rice_Polish_Ratio',
    'Rice_Weight_kg',
]

WATER_FEATURES = [
    'Water_Hardness_ppm',
    'Water_pH',
]

KOJI_FEATURES = [
    'Koji_Incubation_Temp_C',
    'Koji_Incubation_Hours',
    'Koji_Weight_kg',
]

FERMENTATION_FEATURES = [
    'Duration_Days',
    'Fermentation_Vessel_Volume_L',
    'Initial_Temperature_C',
    'Peak_Temperature_C',
    'Final_Temperature_C',
    'Moto_Duration_Days',
    'Moromi_Duration_Days',
    'Ambient_Humidity_Percent',
]

ADDITION_FEATURES = [
    # Addition_*_Day columns excluded: they are constant (1, 2, 3)
    'Addition_1_Rice_kg', 'Addition_1_Water_L',
    'Addition_2_Rice_kg', 'Addition_2_Water_L',
    'Addition_3_Rice_kg', 'Addition_3_Water_L',
]

CHEMISTRY_FEATURES = [
    'Initial_Brix/Sugar',
    'Peak_Brix',
    'Final_Brix',
    'Initial_pH',
    'Lowest_pH',
    'Final_pH',
    'Initial_Acidity_mL',
    'Final_Acidity_mL',
    'Peak_Fermentation_Day',
]

PROCESSING_FEATURES = [
    'Pressing_Pressure_PSI',
    'Pasteurization_Temp_C',
    'Pasteurization_Duration_min',
    'Aging_Duration_Days',
    'Aging_Temperature_C',
]

# Low-cardinality categoricals — safe to one-hot encode at n=13
LOW_CARDINALITY_CATEGORICALS = [
    'Moto_Type',                  # 2 values: Sokujo, Kimoto
    'Pressing_Method',            # 4 values
    'Yeast_Propagation_Method',   # 4 values
]

# High-cardinality categoricals — DROPPED from modeling.
# With n=13, label-encoding 10-unique Water_Source or Yeast_Strain
# creates a near-unique mapping that lets Ridge memorize samples.
HIGH_CARDINALITY_CATEGORICALS = [
    'Rice_Variety',                              # 6 unique
    'Water_Source',                              # 10 unique (near-unique)
    'Kojikin_Strain_characteristics',            # 6 unique
    'Yeast_Strain',                              # 10 unique (near-unique)
    'Fermentation_Vessel_Type',                  # 8 unique
    'Temperature_Control_Method',                # 7 unique
    'Filtration_Method',                         # 2 unique but 54% missing
    'Lactic_Acid_Bacteria/lactic acid added',    # 2 unique but 69% missing
]

BINARY_FEATURES = [
    'Pasteurization_YN',
]

# Names produced by create_engineered_features(); included in selection
ENGINEERED_FEATURE_NAMES = [
    'koji_to_rice_ratio',
    'temp_range',
    'temp_drop',
    'total_fermentation_days',
    'ph_change',
    'ph_drop',
    'sugar_consumed',
    'acidity_increase',
    'volume_to_rice_ratio',
    # Interaction terms (domain-informed)
    'polish_x_duration',
    'temp_x_duration',
    'polish_x_temp',
    'koji_temp_x_hours',
    # Mechanistic features
    'fermentation_rate',
    'thermal_exposure',
]

# =============================================================================
# EXCLUDED FEATURES
# Sensory / tasting features are listed here because they are measured
# during the WSET evaluation — the same session that produces the target.
# =============================================================================
EXCLUDE_FEATURES = [
    # Identifiers and metadata
    'Batch_ID', 'Date_Started', 'Date_Completed', 'Brewer_Notes',
    'Reference', 'LAB_Addition_Timing', 'Target_Market_Segment',
    'Quality_Category', 'Production_Cost_USD', 'Yield_Liters',
    # WSET component scores (sum to target)
    'WSET_Appearance_Score', 'WSET_Nose_Score', 'WSET_Palate_Score',
    # WSET detailed tasting descriptors
    'WSET_Clarity', 'WSET_Intensity_Aroma', 'WSET_Aroma_Development',
    'WSET_Sweetness', 'WSET_Acidity', 'WSET_Alcohol', 'WSET_Body',
    'WSET_Flavor_Intensity', 'WSET_Finish',
    # Sensory evaluation features (target leakage)
    'Texture_Smoothness', 'Texture_Viscosity', 'Texture_Astringency',
    'Alcohol_Burn_Intensity',
    # Flavor binary flags (from tasting, not process inputs)
    'Flavor_Fruit_YN', 'Flavor_Floral_YN', 'Flavor_Grain_YN',
    'Flavor_Dairy_YN', 'Flavor_Umami_YN', 'Flavor_Spice_YN',
    'Flavor_Nutty_YN', 'Flavor_Other_YN', 'Off_Flavor_YN',
    # Free-text descriptors
    'Flavor_Fruit_Descriptors', 'Flavor_Floral_Descriptors',
    'Flavor_Grain_Descriptors', 'Flavor_Dairy_Descriptors',
    'Flavor_Umami_Descriptors', 'Flavor_Spice_Descriptors',
    'Flavor_Nutty_Descriptors', 'Flavor_Other_Descriptors',
    'Off_Flavor_Descriptors',
    # Post-fermentation chemical analysis (not available pre-tasting)
    'Consumer_Acceptability_Score',
    # Constant addition-day columns (always 1, 2, 3 — zero variance)
    'Addition_1_Day', 'Addition_2_Day', 'Addition_3_Day',
    # High-cardinality categoricals (dropped to prevent memorization)
    'Rice_Variety', 'Water_Source', 'Kojikin_Strain_characteristics',
    'Yeast_Strain', 'Fermentation_Vessel_Type', 'Temperature_Control_Method',
    'Filtration_Method', 'Lactic_Acid_Bacteria/lactic acid added',
]

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
MODEL_CONFIG = {
    'ridge': {
        'alpha': 10.0,
        'fit_intercept': True,
        'solver': 'auto',
    },
    'elastic_net': {
        'alpha': 1.0,
        'l1_ratio': 0.5,
        'max_iter': 5000,
        'random_state': 42,
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 3,
        'min_samples_split': 3,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'bootstrap': True,
        'oob_score': True,
        'random_state': 42,
    },
    'gradient_boosting': {
        'n_estimators': 50,
        'max_depth': 2,
        'learning_rate': 0.05,
        'min_samples_split': 3,
        'min_samples_leaf': 2,
        'subsample': 0.8,
        'random_state': 42,
    },
    'gaussian_process': {
        'alpha': 1e-2,
        'n_restarts_optimizer': 5,
        'random_state': 42,
    },
}

CV_CONFIG = {
    'n_splits': 5,
    'shuffle': True,
    'random_state': 42,
}

# Domain-informed interaction pairs
INTERACTION_FEATURES = [
    ('Rice_Polish_Ratio', 'Duration_Days'),
    ('Peak_Temperature_C', 'Duration_Days'),
    ('Rice_Polish_Ratio', 'Peak_Temperature_C'),
    ('Koji_Incubation_Temp_C', 'Koji_Incubation_Hours'),
]

# =============================================================================
# QC MONITORING THRESHOLDS
# =============================================================================
QC_THRESHOLDS = {
    'temperature_deviation_max': 3.0,
    'ph_drop_warning': 1.0,
    'fermentation_rate_min': 0.3,
    'volatile_acidity_max': 0.3,
    'quality_score_min': 35,
}

# =============================================================================
# OUTPUT CONFIGURATION
# =============================================================================
RANDOM_SEED = 42
FIGURE_DPI = 150
FIGURE_SIZE = (10, 6)
