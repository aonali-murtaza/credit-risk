
import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def preprocess_data():

    # STEP 1: Define input and output paths
    input_path = "data/raw/creditcard.csv"
    output_path = "data/processed/creditcard_processed.csv"

    # STEP 2: Load raw dataset
    print("Loading raw dataset...")
    df = pd.read_csv(input_path)

    print("Original dataset shape:", df.shape)

    # STEP 3: Remove duplicate records
    df = df.drop_duplicates()

    print("Duplicates removed.")

    # STEP 4: Handle missing values
    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    imputer = SimpleImputer(strategy="median")

    df[numeric_columns] = imputer.fit_transform(
        df[numeric_columns]
    )

    print("Missing values handled.")

    # STEP 5: Check and remove invalid records
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # STEP 6: Separate features and target
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # STEP 7: Scale numerical features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns,
        index=X.index
    )

    print("Feature scaling completed.")

    # STEP 8: Combine features and target
    processed_df = X_scaled.copy()
    processed_df["Class"] = y

    # STEP 9: Create output directory
    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    # STEP 10: Save processed dataset
    processed_df.to_csv(
        output_path,
        index=False
    )

    print("Preprocessing completed successfully!")
    print("Processed dataset shape:", processed_df.shape)
    print("Saved to:", output_path)


if __name__ == "__main__":
    preprocess_data()
