import os
import argparse
import json
from typing import Tuple, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

from loader import load_ll_files


def read_ir_corpus(benign_dir: str, malicious_dir: str) -> Tuple[List[str], List[int]]:
    benign_codes, benign_labels = load_ll_files(benign_dir, 0)
    malicious_codes, malicious_labels = load_ll_files(malicious_dir, 1)

    texts = benign_codes + malicious_codes
    labels = benign_labels + malicious_labels
    return texts, labels


def build_vectorizer() -> TfidfVectorizer:
    # Token pattern captures IR-like tokens (identifiers, mnemonics, punctuation groups)
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        token_pattern=r"[A-Za-z0-9_\.\-\%\@\$\*\+\:/]+",
    )


def train_model(X, y) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X, y)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + RandomForest malware detector for LLVM IR")
    parser.add_argument("--benign-dir", required=True, help="Directory with benign .ll files")
    parser.add_argument("--malicious-dir", required=True, help="Directory with malicious .ll files")
    parser.add_argument("--model-out", default=os.path.join("models", "malware_rf.pkl"))
    parser.add_argument("--vectorizer-out", default=os.path.join("models", "vectorizer.pkl"))
    parser.add_argument("--metrics-out", default=os.path.join("models", "metrics.json"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    texts, labels = read_ir_corpus(args.benign_dir, args.malicious_dir)

    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    joblib.dump(model, args.model_out)
    joblib.dump(vectorizer, args.vectorizer_out)

    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc, "classification_report": report}, f, indent=2)

    print(f"Saved model to {args.model_out}")
    print(f"Saved vectorizer to {args.vectorizer_out}")
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
