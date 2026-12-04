"""Configuration for the Irish BER B2 predictive-barrier workflow.

The source is the *published filtered dataset* described by Raushan et al.
This package does not repeat the publishers' distribution-based outlier filtering.
"""
from __future__ import annotations

from pathlib import Path

RANDOM_STATE = 42
DATASET_REFERENCE_YEAR = 2023
TARGET_NAME = "below_B2"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

VALID_BER_RATINGS = {
    "A1", "A2", "A3", "B1", "B2", "B3",
    "C1", "C2", "C3", "D1", "D2", "E1", "E2", "F", "G",
}
B2_OR_BETTER = {"A1", "A2", "A3", "B1", "B2"}
BELOW_B2 = VALID_BER_RATINGS - B2_OR_BETTER

# EnergyRating is the historical letter grade. BerRating is the numerical
# energy-performance value (kWh/m²/year) and is therefore leakage, not a
# second categorical label source.
RATING_SOURCE_COLUMN = "EnergyRating"
NUMERIC_BER_SCORE_COLUMN = "BerRating"

DEFAULT_DATA_PATTERNS = (
    "Cleaded and validated EPC dataset*.csv",
    "Cleaned and validated EPC dataset*.csv",
    "filtered*.csv",
    "*validated*EPC*dataset*.csv",
)

DATASET_PROVENANCE = {
    "repository_title": "A generalisable data-driven filtering methodology for Energy Performance Certification databases",
    "repository_doi": "10.17632/hxpmt994js.1",
    "data_article_title": "Filtered dataset of Irish energy performance certificates: A data-driven approach for enhanced building stock modelling",
    "data_article_doi": "10.1016/j.dib.2025.111281",
    "validation_article_title": "A data-driven standardised generalisable methodology to validate a large energy performance certification dataset: A case of the application in Ireland",
    "validation_article_doi": "10.1016/j.enbuild.2024.114774",
    "snapshot_year": 2023,
    "published_raw_record_count_approx": 1_006_000,
    "published_variable_count": 211,
    "source_status": "publisher-filtered and validated; no repeat distribution-based outlier filtering in this package",
}

# Variables explicitly checked/filtered by the source publication. They are
# audited for provenance here, but the published fences are not re-applied.
PUBLISHER_FILTERED_COLUMNS = {
    "TypeofRating", "UValueWall", "UValueRoof", "UValueFloor",
    "UValueWindow", "UvalueDoor", "WallArea", "RoofArea", "FloorArea",
    "WindowArea", "GroundFloorArea(sq m)", "DoorArea", "LivingAreaPercent",
    "GroundFloorHeight", "HSMainSystemEfficiency", "WHMainSystemEff",
    "CountyName",
}
PUBLISHER_INFORMATIONAL_CHECK_COLUMNS = {
    "CountyName", "DateOfAssessment", "Year_of_Construction",
    "EnergyRating", "CO2Rating",
}

# Never enter the primary feature matrix. The list is deliberately conservative.
LEAKAGE_EXCLUSION_COLUMNS = {
    "EnergyRating", "BerRating", "CO2Rating", "MPCDERValue", "RER", "CPC", "EPC",
    "RenewEPnren", "RenewEPren", "TotalPrimaryEnergyFact", "TotalCO2Emissions",
    "ElectricityConsumption", "SolarHeatFraction",
    "DeliveredLightingEnergy", "DeliveredEnergyPumpsFans", "DeliveredEnergyMainWater",
    "DeliveredEnergyMainSpace", "DeliveredEnergySecondarySpace",
    "DeliveredEnergySupplementaryWater", "TotalDeliveredEnergy",
    "PrimaryEnergyLighting", "PrimaryEnergyPumpsFans", "PrimaryEnergyMainWater",
    "PrimaryEnergyMainSpace", "PrimaryEnergySecondarySpace",
    "PrimaryEnergySupplementaryWater", "CO2Lighting", "CO2PumpsFans", "CO2MainWater",
    "CO2MainSpace", "CO2SecondarySpace", "CO2SupplementaryWater",
    "FirstEnerProdComment", "FirstEnerProdDelivered", "FirstPartLTotalContribution",
    "FirstEnerProdConvFactor", "FirstEnerProdCO2EmissionFactor",
    "FirstEnerConsumedComment", "FirstEnerConsumedDelivered", "FirstEnerConsumedConvFactor",
    "FirstEnerConsumedCO2EmissionFactor", "SecondEnerProdComment", "SecondEnerProdDelivered",
    "SecondPartLTotalContribution", "SecondEnerProdConvFactor", "SecondEnerProdCO2EmissionFactor",
    "SecondEnerConsumedComment", "SecondEnerConsumedDelivered", "SecondEnerConsumedConvFactor",
    "SecondEnerConsumedCO2EmissionFactor", "ThirdEnerProdComment", "ThirdEnerProdDelivered",
    "ThirdPartLTotalContribution", "ThirdEnerProdConvFactor", "ThirdEnerProdCO2EmissionFactor",
    "ThirdEnerConsumedComment", "ThirdEnerConsumedDelivered", "ThirdEnerConsumedConvFactor",
    "ThirdEnerConsumedCO2EmissionFactor",
    # Intermediate/adjusted DEAP calculation fields, not raw barrier descriptors.
    "HSEffAdjFactor", "WHEffAdjFactor", "DistributionLosses", "StorageLosses",
    "TempAdjustment", "TempFactorUnadj", "TempFactorMultiplier", "PrimaryCircuitLoss",
    "CombiBoilerAddLoss", "ElecConsumpKeepHot", "ChargingBasisHeatConsumed",
    "gsdHSSupplHeatFraction", "gsdHSSupplSystemEff", "DistLossFactor",
    # Publisher quality-control fields are retained for audit only.
    "prob_smarea_error_0corr", "prob_smarea_error_100corr",
}

IDENTIFIER_OR_SPLIT_COLUMNS = {
    "UIDHex", "MultiDwellingMPRN", "SA_Code", "County", "CountyName",
    "DateOfAssessment", "TypeofRating", "PurposeOfRating", "TGDLEdition",
    "HESSchemeUpgrade", "FirstEnergyTypeId", "SecondEnergyTypeId", "ThirdEnergyTypeId",
    "SupplHSFuelTypeID", "FirstWallTypeId", "SecondWallTypeId", "ThirdWallTypeId",
}

QUALITY_CONTROL_COLUMNS = {
    "prob_smarea_error_0corr", "prob_smarea_error_100corr",
}

# Low/medium-cardinality physical descriptors used in the primary model.
PRIMARY_CATEGORICAL_COLUMNS = [
    "DwellingTypeDescr", "MainSpaceHeatingFuel", "MainWaterHeatingFuel", "SupplSHFuel",
    "SupplWHFuel", "SHRenewableResources", "WHRenewableResources", "DraftLobby",
    "VentilationMethod", "StructureType", "SuspendedWoodenFloor", "PermeabilityTest",
    "HeatSystemControlCat", "HeatSystemResponseCat", "CHBoilerThermostatControlled",
    "OBBoilerThermostatControlled", "OBPumpInsideDwelling", "WarmAirHeatingSystem",
    "UndergroundHeating", "SolarHotWaterHeating", "ElecImmersionInSummer", "CombiBoiler",
    "KeepHotFacility", "ManuLossFactorAvail", "InsulationType", "CylinderStat",
    "CombinedCylinder", "SWHPumpSolarPowered", "CHPSystemType", "CHPFuelType",
    "SolarSpaceHeatingSystem", "PredominantRoofType", "ThermalMassCategory",
]

PRIMARY_NUMERIC_COLUMNS = [
    "UValueWall", "UValueRoof", "UValueFloor", "UValueWindow", "UvalueDoor",
    "WallArea", "RoofArea", "FloorArea", "WindowArea", "DoorArea", "NoStoreys",
    "HSMainSystemEfficiency", "HSSupplHeatFraction", "HSSupplSystemEff", "WHMainSystemEff",
    "NoOfChimneys", "NoOfOpenFlues", "NoOfFansAndVents", "NoOfFluelessGasFires",
    "FanPowerManuDeclaredValue", "HeatExchangerEff", "PercentageDraughtStripped",
    "NoOfSidesSheltered", "PermeabilityTestResult", "NoCentralHeatingPumps",
    "NoOilBoilerHeatingPumps", "NoGasBoilerHeatingPumps", "WaterStorageVolume",
    "DeclaredLossFactor", "InsulationThickness", "ApertureArea",
    "ZeroLossCollectorEff", "CollectorHeatLossCoEff", "SolarStorageVolume",
    "VolumeOfPreHeatStore", "CHPUnitHeatFraction", "CHPElecEff", "CHPHeatEff",
    "ThermalBridgingFactor", "PredominantRoofTypeArea", "LowEnergyLightingPercent",
    "LivingAreaPercent", "RoomInRoofArea",
]

# Human-readable derived features are created from these source columns.
DERIVED_SOURCE_COLUMNS = [
    "Year_of_Construction", "GroundFloorArea(sq m)",
    "WallArea", "WindowArea", "DoorArea",
]

# Columns copied to prediction outputs for subgroup auditing. They are not model inputs.
SUBGROUP_AUDIT_COLUMNS = [
    "DwellingTypeDescr", "ThermalEra", "AgeBand", "MainSpaceHeatingFuel",
    "TypeofRating", "CountyName",
]

RISK_BINS = (0.35, 0.65)
DEFAULT_ROLE_FRACTIONS = {
    "train_fit": 0.55,
    "hyperparameter_validation": 0.15,
    "probability_calibration": 0.10,
    "conformal_calibration": 0.10,
    "internal_test": 0.10,
}

DEFAULT_XGBOOST_GRID = [
    # Pre-specified XGBoost-only search. Candidate selection uses macro PR-AUC
    # with B2-or-better minority PR-AUC as the first tie-breaker.
    {"max_depth": 3, "learning_rate": 0.025, "min_child_weight": 3, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.00, "reg_lambda": 1.0},
    {"max_depth": 3, "learning_rate": 0.040, "min_child_weight": 5, "subsample": 0.90, "colsample_bytree": 0.90, "reg_alpha": 0.05, "reg_lambda": 1.5},
    {"max_depth": 3, "learning_rate": 0.060, "min_child_weight": 8, "subsample": 0.85, "colsample_bytree": 0.75, "reg_alpha": 0.10, "reg_lambda": 2.5},
    {"max_depth": 4, "learning_rate": 0.025, "min_child_weight": 3, "subsample": 0.90, "colsample_bytree": 0.85, "reg_alpha": 0.00, "reg_lambda": 1.5},
    {"max_depth": 4, "learning_rate": 0.040, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.90, "reg_alpha": 0.05, "reg_lambda": 2.0},
    {"max_depth": 4, "learning_rate": 0.055, "min_child_weight": 8, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.10, "reg_lambda": 3.0},
    {"max_depth": 5, "learning_rate": 0.020, "min_child_weight": 3, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.00, "reg_lambda": 2.0},
    {"max_depth": 5, "learning_rate": 0.035, "min_child_weight": 5, "subsample": 0.80, "colsample_bytree": 0.90, "reg_alpha": 0.10, "reg_lambda": 3.0},
    {"max_depth": 5, "learning_rate": 0.050, "min_child_weight": 10, "subsample": 0.90, "colsample_bytree": 0.75, "reg_alpha": 0.20, "reg_lambda": 4.0},
    {"max_depth": 6, "learning_rate": 0.020, "min_child_weight": 3, "subsample": 0.90, "colsample_bytree": 0.80, "reg_alpha": 0.00, "reg_lambda": 2.0},
    {"max_depth": 6, "learning_rate": 0.030, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.80, "reg_alpha": 0.05, "reg_lambda": 3.0},
    {"max_depth": 6, "learning_rate": 0.045, "min_child_weight": 10, "subsample": 0.80, "colsample_bytree": 0.90, "reg_alpha": 0.20, "reg_lambda": 5.0},
    {"max_depth": 7, "learning_rate": 0.018, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.75, "reg_alpha": 0.10, "reg_lambda": 3.0},
    {"max_depth": 7, "learning_rate": 0.030, "min_child_weight": 8, "subsample": 0.80, "colsample_bytree": 0.85, "reg_alpha": 0.20, "reg_lambda": 5.0},
    {"max_depth": 8, "learning_rate": 0.018, "min_child_weight": 8, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.20, "reg_lambda": 5.0},
    {"max_depth": 8, "learning_rate": 0.028, "min_child_weight": 12, "subsample": 0.75, "colsample_bytree": 0.85, "reg_alpha": 0.30, "reg_lambda": 7.0},
]

PROJECT_NAME = "Irish BER B2 XGBoost predictive-barrier framework"
DEFAULT_OUTPUT_ROOT = Path("outputs/ber_b2")
DEFAULT_MODEL_ROOT = Path("models/ber_b2")
