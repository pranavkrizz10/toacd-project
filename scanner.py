import argparse
import os
from typing import Tuple

import joblib


DEFAULT_MODEL_PATH = os.path.join("models", "malware_rf.pkl")
DEFAULT_VECTORIZER_PATH = os.path.join("models", "vectorizer.pkl")


class MalwareScanner:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, vectorizer_path: str = DEFAULT_VECTORIZER_PATH):
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                "Model or vectorizer not found. Train first using train.py or provide paths."
            )
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def scan_text(self, ir_text: str) -> Tuple[int, float]:
        X = self.vectorizer.transform([ir_text])
        proba = getattr(self.model, "predict_proba", None)
        if proba is None:
            # Fallback for models without predict_proba
            pred = self.model.predict(X)[0]
            score = 0.5
            return int(pred), float(score)
        score = proba(X)[:, 1][0]
        pred = int(score >= 0.5)
        return pred, float(score)

    def scan_file(self, path: str) -> Tuple[int, float]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return self.scan_text(text)



def main() -> None:
    parser = argparse.ArgumentParser(description="Scan LLVM IR for malware using trained model")
    parser.add_argument("target", help="Path to .ll file or directory to scan")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--vectorizer", default=DEFAULT_VECTORIZER_PATH)
    parser.add_argument("--threshold", type=float, default=0.5, help="Malicious probability threshold")

    args = parser.parse_args()

    scanner = MalwareScanner(args.model, args.vectorizer)

    def scan_one(path: str):
        pred, score = scanner.scan_file(path)
        verdict = "MALICIOUS" if score >= args.threshold else "BENIGN"
        print(f"{path}: {verdict} (p_mal={score:.3f})")
        return pred, score

    if os.path.isdir(args.target):
        results = []
        for name in sorted(os.listdir(args.target)):
            if name.endswith(".ll"):
                results.append(scan_one(os.path.join(args.target, name)))
        malicious_count = sum(1 for p, _ in results if p == 1)
        print(f"Scanned {len(results)} files; malicious={malicious_count}")
    else:
        scan_one(args.target)


if __name__ == "__main__":
    main()
