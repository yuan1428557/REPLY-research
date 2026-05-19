import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from scipy.sparse import csr_matrix


# =========================
# File paths
# =========================

TRAIN_FILE = "train_ml.csv"
TEST_FILE = "test_ml.csv"


# =========================
# Load dataset
# =========================

def load_dataset(filepath):

    print(f"[INFO] Loading: {filepath}")

    df = pd.read_csv(
        filepath,
        low_memory=False
    )

    return df


# =========================
# Build TF-IDF features
# =========================

def build_tfidf(train_df, test_df):

    print("[INFO] Building TF-IDF features...")

    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=3000,
        min_df=2
    )

    X_train_text = vectorizer.fit_transform(
        train_df['Body'].fillna('')
    )

    X_test_text = vectorizer.transform(
        test_df['Body'].fillna('')
    )

    print(f"[INFO] TF-IDF train shape: {X_train_text.shape}")
    print(f"[INFO] TF-IDF test shape: {X_test_text.shape}")

    return X_train_text, X_test_text


# =========================
# Build numerical features
# =========================

def build_numerical_features(df):

    numerical_features = df[
        [
            'time_gap_hours',
            'interaction_count',
            'message_length'
        ]
    ].fillna(0)

    return csr_matrix(numerical_features.values)


# =========================
# Combine all features
# =========================

def combine_features(
    X_text,
    X_numerical
):

    X = hstack([
        X_text,
        X_numerical
    ])

    return X


# =========================
# Extract labels
# =========================

def get_labels(df):

    y = df['reply']

    return y


# =========================
# Main
# =========================

def main():

    # load datasets
    train_df = load_dataset(TRAIN_FILE)
    test_df = load_dataset(TEST_FILE)

    # TF-IDF
    X_train_text, X_test_text = build_tfidf(
        train_df,
        test_df
    )

    # numerical features
    X_train_num = build_numerical_features(train_df)
    X_test_num = build_numerical_features(test_df)

    # combine features
    X_train = combine_features(
        X_train_text,
        X_train_num
    )

    X_test = combine_features(
        X_test_text,
        X_test_num
    )

    # labels
    y_train = get_labels(train_df)
    y_test = get_labels(test_df)

    # final shapes
    print("\n[INFO] Final feature shapes:")

    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")

    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

    print("\n[INFO] TF-IDF feature engineering completed.")


# =========================
# Run
# =========================

if __name__ == "__main__":
    main()