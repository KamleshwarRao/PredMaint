import pandas as pd
from sklearn.model_selection import train_test_split
import os

def prepare_data(input_path="data/engine_data.csv", output_dir="artifacts"):
    df = pd.read_csv(input_path)

    # Remove duplicate rows if present
    df = df.drop_duplicates().reset_index(drop=True)

    # TODO: Add domain-specific outlier/anomaly handling based on EDA findings

    X = df.drop(columns=["Engine_Condition"])
    y = df["Engine_Condition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs(output_dir, exist_ok=True)
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)
    print(f"Saved train ({train_df.shape}) and test ({test_df.shape}) splits to {output_dir}/")

if __name__ == "__main__":
    prepare_data()
