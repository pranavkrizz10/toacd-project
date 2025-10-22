import argparse
import json
import os
from typing import Tuple

import joblib
import numpy as np
from loader import prepare_dataset
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

from pso import ParticleSwarmOptimizer


def load_data(benign_dir: str, malicious_dir: str):
    X, y, vectorizer = prepare_dataset(benign_dir, malicious_dir)
    # y may be a Python list; cast to numpy array for downstream
    y = np.array(y)
    return X, y, vectorizer


def evaluate_linear_svc_cv(
    X,
    y,
    log10_C: float,
    n_splits: int = 3,
    random_state: int = 42,
) -> float:
    """
    Returns 1 - mean CV accuracy (so PSO can minimize).
    """
    C_value = float(10 ** log10_C)
    clf = LinearSVC(
        C=C_value,
        loss="squared_hinge",
        class_weight="balanced",
        max_iter=10000,
        random_state=random_state,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    accuracies: list[float] = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_val)
        acc = accuracy_score(y_val, preds)
        accuracies.append(acc)

    mean_acc = float(np.mean(accuracies))
    return 1.0 - mean_acc


def main():
    parser = argparse.ArgumentParser(description="PSO-tuned LinearSVC on LLVM IR dataset")
    parser.add_argument(
        "--benign_dir",
        type=str,
        default=os.path.join(os.getcwd(), "data", "new_benignData"),
        help="Path to benign .ll files directory",
    )
    parser.add_argument(
        "--malicious_dir",
        type=str,
        default=os.path.join(os.getcwd(), "data", "new_maliciousData"),
        help="Path to malicious .ll files directory",
    )
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # PSO hyperparameters
    parser.add_argument("--particles", type=int, default=18, help="Number of particles")
    parser.add_argument("--iterations", type=int, default=40, help="Max PSO iterations")
    parser.add_argument("--w", type=float, default=0.7, help="Inertia weight")
    parser.add_argument("--c1", type=float, default=1.5, help="Cognitive coefficient")
    parser.add_argument("--c2", type=float, default=1.5, help="Social coefficient")
    parser.add_argument(
        "--log10C_min",
        type=float,
        default=-4.0,
        help="Lower bound for log10(C)",
    )
    parser.add_argument(
        "--log10C_max",
        type=float,
        default=3.0,
        help="Upper bound for log10(C)",
    )

    args = parser.parse_args()

    # Fallback to legacy paths if new_* are missing
    if not os.path.isdir(args.benign_dir) or not os.path.isdir(args.malicious_dir):
        legacy_benign = os.path.join(os.getcwd(), "data", "benign")
        legacy_malicious = os.path.join(os.getcwd(), "data", "malicious")
        if os.path.isdir(legacy_benign) and os.path.isdir(legacy_malicious):
            args.benign_dir = legacy_benign
            args.malicious_dir = legacy_malicious

    X, y, vectorizer = load_data(args.benign_dir, args.malicious_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    def objective_fn(position: np.ndarray) -> float:
        (log10_C,) = position
        return evaluate_linear_svc_cv(
            X_train,
            y_train,
            log10_C=log10_C,
            n_splits=3,
            random_state=args.seed,
        )

    bounds = [(args.log10C_min, args.log10C_max)]

    optimizer = ParticleSwarmOptimizer(
        objective_fn=objective_fn,
        bounds=bounds,
        num_particles=args.particles,
        num_iterations=args.iterations,
        inertia_weight=args.w,
        cognitive_coeff=args.c1,
        social_coeff=args.c2,
        seed=args.seed,
        velocity_clamp=None,
        early_stopping_rounds=10,
        early_stopping_tol=1e-5,
    )

    result = optimizer.optimize()

    best_log10_C = float(result.best_position[0])
    best_C = float(10 ** best_log10_C)

    final_model = LinearSVC(
        C=best_C,
        loss="squared_hinge",
        class_weight="balanced",
        max_iter=10000,
        random_state=args.seed,
    )
    final_model.fit(X_train, y_train)

    y_pred = final_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print("Best log10(C):", best_log10_C)
    print("Best C:", best_C)
    print("Test Accuracy:", test_acc)
    print(classification_report(y_test, y_pred))

    artifacts = {
        "best_log10_C": best_log10_C,
        "best_C": best_C,
        "best_cv_score": 1.0 - float(result.best_score),
        "best_iteration": int(result.best_iteration),
        "history": [float(v) for v in result.history],
        "test_accuracy": float(test_acc),
        "benign_dir": args.benign_dir,
        "malicious_dir": args.malicious_dir,
    }

    with open("pso_results.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    joblib.dump(final_model, "pso_linear_svc.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")


if __name__ == "__main__":
    main()
