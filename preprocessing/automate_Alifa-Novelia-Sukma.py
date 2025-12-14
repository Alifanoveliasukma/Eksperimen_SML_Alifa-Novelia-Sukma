import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def load_data(path):
    return pd.read_csv(path)


def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[column] >= lower) & (df[column] <= upper)]


def preprocess(df):

    df = df.drop_duplicates()


    df = df.drop(['date', 'street', 'country'], axis=1)


    outlier_cols = ['sqft_living', 'sqft_lot', 'price']
    for col in outlier_cols:
        df = remove_outliers_iqr(df, col)


    cat_cols = ['city', 'statezip', 'waterfront', 'view', 'condition']
    le = LabelEncoder()

    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    num_cols = [
        'sqft_living', 'sqft_lot', 'bedrooms', 'bathrooms',
        'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated'
    ]

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df

def save_split_data(df, output_folder="housedataset_preprocessing"):

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    X = df.drop('price', axis=1)
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train.to_csv(f"{output_folder}/X_train.csv", index=False)
    X_test.to_csv(f"{output_folder}/X_test.csv", index=False)
    y_train.to_csv(f"{output_folder}/y_train.csv", index=False)
    y_test.to_csv(f"{output_folder}/y_test.csv", index=False)

    print("Preprocessing selesai.")
    print("File disimpan di folder:", output_folder)

    return X_train, X_test, y_train, y_test


def run_pipeline(raw_path="../housedataset_raw/data.csv"):
    df = load_data(raw_path)
    df = preprocess(df)
    return save_split_data(df)


if __name__ == "__main__":
    run_pipeline()
