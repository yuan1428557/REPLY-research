import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from scipy.sparse import hstack
from scipy.sparse import csr_matrix

from sklearn.ensemble import RandomForestClassifier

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

    print(df.columns)

    return df


# =========================
# Prepare text
# =========================

def prepare_text(df):

    df["Body"] = df["Body"].fillna("").astype(str)

    return df


# =========================
# Build TF-IDF features
# =========================

def build_tfidf(train_df, test_df):

    print("\n[INFO] Building TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english"
    )

    X_train_text = vectorizer.fit_transform(train_df["Body"])

    X_test_text = vectorizer.transform(test_df["Body"])

    print(f"[INFO] TF-IDF train shape: {X_train_text.shape}")
    print(f"[INFO] TF-IDF test shape: {X_test_text.shape}")

    return X_train_text, X_test_text


# =========================
# Build behavioral features
# =========================

def build_behavior_features(train_df, test_df):

    behavior_cols = [
        "message_length",
        "time_gap_hours",
        "interaction_count"
    ]

    X_train_behavior = csr_matrix(
        train_df[behavior_cols].fillna(0).values
    )

    X_test_behavior = csr_matrix(
        test_df[behavior_cols].fillna(0).values
    )

    return X_train_behavior, X_test_behavior


# =========================
# Combine all features
# =========================

def combine_features(
    X_train_text,
    X_test_text,
    X_train_behavior,
    X_test_behavior
):

    X_train = hstack([
        X_train_text,
        X_train_behavior
    ])

    X_test = hstack([
        X_test_text,
        X_test_behavior
    ])

    return X_train, X_test


# =========================
# Train model
# =========================

def train_model(X_train, y_train):

    print("\n[INFO] Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


# =========================
# Evaluate model
# =========================

def evaluate_model(model, X_test, y_test):

    print("\n[INFO] Predicting...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    print("\n========== RESULTS ==========")

    print(f"Accuracy : {accuracy:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall   : {recall:.4f}")

    print(f"F1-score : {f1:.4f}")

    print("\n========== Classification Report ==========")

    print(classification_report(y_test, y_pred))

    print("\n========== Confusion Matrix ==========")

    print(confusion_matrix(y_test, y_pred))

    with open("random_forest_results.txt", "w") as f:

        f.write("========== RESULTS ==========\n")

        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n\n")

        f.write("========== Classification Report ==========\n")
        f.write(classification_report(y_test, y_pred))

        f.write("\n========== Confusion Matrix ==========\n")
        f.write(str(confusion_matrix(y_test, y_pred)))

    print("\n[INFO] Results saved to random_forest_results.txt")


# =========================
# Main
# =========================

def main():

    train_df = load_dataset(TRAIN_FILE)

    test_df = load_dataset(TEST_FILE)

    train_df = prepare_text(train_df)

    test_df = prepare_text(test_df)

    X_train_text, X_test_text = build_tfidf(
        train_df,
        test_df
    )

    X_train_behavior, X_test_behavior = build_behavior_features(
        train_df,
        test_df
    )

    X_train, X_test = combine_features(
        X_train_text,
        X_test_text,
        X_train_behavior,
        X_test_behavior
    )

    y_train = train_df["reply"]

    y_test = test_df["reply"]

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()