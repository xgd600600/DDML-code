import os
import time
import numpy as np
from tqdm import tqdm

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from models.models_ddml_bi import BasedDDML, DDMLConfig


# ============================================================
# Nuisance learner factories
# ============================================================
def build_rf(seed: int):
    return RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=seed,
    )


def build_mlp(seed: int):
    return MLPRegressor(
        hidden_layer_sizes=(32, 24),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        random_state=seed,
    )


# ============================================================
# Single run of DDML
# ============================================================
def run_once(X, T, Y, learner: str, seed: int):
    cfg = DDMLConfig(
        h_dim=100,
        zc_dim=40,
        zt_dim=40,
        zy_dim=40,
        lambda_decorr=10,
        lambda_orth=10,
    )

    if learner == "rf":
        build_m = lambda: build_rf(seed)
        build_l = lambda: build_rf(seed + 1)
    elif learner == "mlp":
        build_m = lambda: build_mlp(seed)
        build_l = lambda: build_mlp(seed + 1)
    else:
        raise ValueError("learner must be 'rf' or 'mlp'")

    model = BasedDDML(
        n_folds=5,
        cfg=cfg,
        build_m_learner=build_m,
        build_l_learner=build_l,
        seed=seed,
        verbose=False,
    )

    model.fit(X, T, Y)
    return model.tau_


# ============================================================
# Evaluate DDML across feature dimensions (Modified Metrics)
# ============================================================
def evaluate_multi_dim(
        data_dir: str,
        feature_dims,
        true_tau: float,
        learners=("rf", "mlp"),
        n_exp: int = 20,
):
    """
    results[d][learner] = metrics + time
    """
    results = {}
    global_start = time.time()

    for d in tqdm(feature_dims, desc="Feature dimensions", position=0):
        dim_start = time.time()
        results[d] = {}

        for learner in learners:
            learner_start = time.time()


            abs_errors = []
            sq_errors = []

            exp_bar = tqdm(
                range(1, n_exp + 1),
                desc=f"d={d} | {learner.upper()}",
                leave=False,
                position=1,
            )

            for i in exp_bar:
                X = np.loadtxt(os.path.join(data_dir, f"exp_{i:02d}_d_{d}_X.txt"))
                T = np.loadtxt(os.path.join(data_dir, f"exp_{i:02d}_d_{d}_T.txt"))
                Y = np.loadtxt(os.path.join(data_dir, f"exp_{i:02d}_d_{d}_Y.txt"))

                tau_hat = run_once(X, T, Y, learner=learner, seed=i)


                err = tau_hat - true_tau
                abs_errors.append(abs(err))
                sq_errors.append(err ** 2)


            abs_errors = np.asarray(abs_errors)
            sq_errors = np.asarray(sq_errors)
            learner_time = time.time() - learner_start


            results[d][learner] = {
                # Mean Absolute Error
                "MAE-Mean": abs_errors.mean(),
                "MAE-Std": abs_errors.std(ddof=1),  # ddof=1 for sample std

                # Root Mean Squared Error
                "RMSE-Mean": np.sqrt(sq_errors.mean()),
                "RMSE-Std": np.sqrt(sq_errors).std(ddof=1),

                "Time-sec": learner_time,
            }

        results[d]["Time-sec"] = time.time() - dim_start

    results["Total-Time-sec"] = time.time() - global_start
    return results


# ============================================================
# Pretty print results (Aligned with IHDP format)
# ============================================================
def print_results_by_dimension(results):
    print("\n" + "=" * 90)
    print("        FINAL DDML RESULTS (BY DIMENSION + TIME)")
    print("        Format: MAE ± Std | RMSE ± Std")
    print("=" * 90)

    for d in sorted(k for k in results.keys() if isinstance(k, int)):
        print(f"\n### Feature Dimension: d = {d}")

        for learner in ["rf", "mlp"]:
            m = results[d][learner]
            print(
                f"  DDML-{learner.upper():3s} | "
                f"MAE: {m['MAE-Mean']:.4f} ± {m['MAE-Std']:.4f} | "
                f"RMSE: {m['RMSE-Mean']:.4f} ± {m['RMSE-Std']:.4f} | "
                f"Time: {m['Time-sec']:.1f}s"
            )

        print(f"  [d = {d}] Total time: {results[d]['Time-sec']:.1f}s")

    print("\n" + "-" * 90)
    print(f"TOTAL EXPERIMENT TIME: {results['Total-Time-sec']:.1f}s")
    print("-" * 90)


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    DATA_DIR = "syn_data/syn_bi_data"
    TRUE_TAU = 5.0
    FEATURE_DIMS = [200]
    N_EXP = 20

    # 检查数据目录是否存在
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found. Please generate data first.")
    else:
        results = evaluate_multi_dim(
            data_dir=DATA_DIR,
            feature_dims=FEATURE_DIMS,
            true_tau=TRUE_TAU,
            learners=("rf", "mlp"),
            n_exp=N_EXP,
        )

        print_results_by_dimension(results)