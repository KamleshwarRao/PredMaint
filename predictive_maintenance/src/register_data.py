import pandas as pd
import sys

EXPECTED_COLUMNS = [
    "Engine_RPM",
    "Lub_Oil_Pressure",
    "Fuel_Pressure",
    "Coolant_Pressure",
    "Lub_Oil_Temperature",
    "Coolant_Temperature",
    "Engine_Condition"
]

def validate_dataset(filepath="data/engine_data.csv"):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at {filepath}")
        sys.exit(1)

    # Normalize column names to map user-uploaded variations to the expected template
    column_mapping = {
        "Engine rpm": "Engine_RPM",
        "Engine_rpm": "Engine_RPM",
        "Lub oil pressure": "Lub_Oil_Pressure",
        "Lub_oil_pressure": "Lub_Oil_Pressure",
        "Fuel pressure": "Fuel_Pressure",
        "Fuel_pressure": "Fuel_Pressure",
        "Coolant pressure": "Coolant_Pressure",
        "Coolant_pressure": "Coolant_Pressure",
        "lub oil temp": "Lub_Oil_Temperature",
        "Lub oil temp": "Lub_Oil_Temperature",
        "Lub_oil_temp": "Lub_Oil_Temperature",
        "Lub_Oil_Temperature": "Lub_Oil_Temperature",
        "Coolant temp": "Coolant_Temperature",
        "Coolant_temp": "Coolant_Temperature",
        "Engine Condition": "Engine_Condition",
        "Engine_condition": "Engine_Condition"
    }

    # Standardize column naming format safely
    df.columns = df.columns.str.strip()
    df = df.rename(columns=column_mapping)

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing expected columns: {missing_cols}")
        print(f"Found columns: {list(df.columns)}")
        sys.exit(1)

    # Save the standardized dataset back so downstream scripts receive exact schema
    df.to_csv(filepath, index=False)

    print("=== DATA REGISTRATION & VALIDATION SUCCESSFUL ===")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    print("--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Summary Statistics ---")
    print(df.describe().T[['mean', 'std', 'min', '50%', 'max']])

if __name__ == "__main__":
    validate_dataset()
