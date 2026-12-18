import os
import time
from datetime import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt

from dynamic_fcm import neural_fcm
from fcm_libr_tensorflow import sigmoid
from preprocessing import split_input_target, split_train_test, min_max_scaling
from graphs import heatmap, annotate_heatmap


class ReportLogger:
    """Writes experiment logs simultaneously to stdout and a Markdown report file."""

    def __init__(self, filepath):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        self.file = open(filepath, "w", encoding="utf-8")

    def log(self, text=""):
        print(text)
        self.file.write(text + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def build_variant_neural_fcm(input_shape, fcm_iter=1, l_slope=1, variant="standard"):
    """
    Variants for Reviewer #3 Comment 1:
      - 'standard': original Neural-FCM
      - 'low_capacity': dense-only decoder (no N^2-filter Conv2D)
      - 'regularized': original Neural-FCM + L2(1e-4) + Dropout(0.2)
    """
    nfcm = neural_fcm(input_shape, fcm_iter=fcm_iter, l_slope=l_slope)
    if variant == "standard":
        nfcm.initialize_loss_and_compile("regression")
        return nfcm

    inpt = keras.layers.Input(shape=(input_shape,))
    if variant == "low_capacity":
        x = keras.layers.Dense(input_shape, activation="relu")(inpt)
        x = keras.layers.Dense(input_shape**2, activation="tanh")(x)
        out = keras.layers.Reshape((input_shape, input_shape, 1))(x)
    elif variant == "regularized":
        reg = keras.regularizers.l2(1e-4)
        x = keras.layers.Dense(input_shape, activation="relu", kernel_regularizer=reg)(inpt)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.Dense(input_shape**2, activation="relu", kernel_regularizer=reg)(x)
        x = keras.layers.Dropout(0.2)(x)
        r = keras.layers.Reshape((input_shape, input_shape, 1))(x)
        x = keras.layers.Conv2D(
            input_shape**2, (3, 3), padding="same", activation="relu", kernel_regularizer=reg
        )(r)
        out = keras.layers.Conv2D(1, (1, 1), padding="same", activation="tanh")(x)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    nfcm.model = keras.Model(inputs=inpt, outputs=out)
    nfcm.initialize_loss_and_compile("regression")
    return nfcm


def denormalize(arr, col_min, col_max):
    return arr * (col_max - col_min) + col_min


def run_expanding_window_skiathos(
    df_water, logger, out_dir, n_splits=5, step=1, batch=64, l_slope=1, patience=10
):
    """
    Experiment 1 (Reviewer #3, Comment 1):
    Chronological expanding-window validation on Skiathos across
    'standard', 'low_capacity', and 'regularized' variants.
    """
    logger.log("## Experiment 1: Skiathos Expanding-Window Validation & Model Variants\n")
    logger.log(
        f"- **Parameters:** `n_splits={n_splits}`, `step={step}`, `batch={batch}`, "
        f"`l_slope={l_slope}`, `patience={patience}`\n"
    )

    df_norm = min_max_scaling(df_water)
    target_col = df_water.columns[-1]
    y_min, y_max = df_water[target_col].min(), df_water[target_col].max()
    n = len(df_water)
    fold_size = n // (n_splits + 1)

    summary_rows = []

    for variant in ["standard", "low_capacity", "regularized"]:
        logger.log(f"### Variant: `{variant}`\n")
        logger.log(
            "| Fold | Train/Val Rows | Test Rows | Epochs | Best Train Loss | Best Val Loss | "
            "Test MSE (norm) | Test MAE (norm) | Test RMSE | Test MAE |"
        )
        logger.log("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        mses, maes, rmses_raw, maes_raw = [], [], [], []

        for fold in range(1, n_splits + 1):
            train_end = fold_size * fold
            test_end = min(fold_size * (fold + 1), n)

            train_df = df_norm.iloc[:train_end]
            test_df = df_norm.iloc[train_end:test_end]

            train_x, train_y = split_input_target(train_df, timesteps=step)
            test_x, test_y = split_input_target(test_df, timesteps=step)

            nfcm = build_variant_neural_fcm(
                train_x.shape[-1], fcm_iter=step, l_slope=l_slope, variant=variant
            )
            cb = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=patience, restore_best_weights=True
                )
            ]
            history = nfcm.model.fit(
                train_x.astype(np.float32),
                train_y.astype(np.float32),
                batch_size=batch,
                epochs=500,
                validation_split=0.2,
                callbacks=cb,
                verbose=0,
            )

            best_epoch = int(np.argmin(history.history["val_loss"]))
            best_train_loss = history.history["loss"][best_epoch]
            best_val_loss = history.history["val_loss"][best_epoch]
            total_epochs = len(history.history["loss"])

            preds = nfcm.predict_regression(test_x.astype(np.float32)).numpy()
            y_true = test_y[:, -1].astype(np.float32)

            mse = float(np.mean((preds - y_true) ** 2))
            mae = float(np.mean(np.abs(preds - y_true)))

            preds_raw = denormalize(preds, y_min, y_max)
            y_true_raw = denormalize(y_true, y_min, y_max)
            rmse_raw = float(np.sqrt(np.mean((preds_raw - y_true_raw) ** 2)))
            mae_raw = float(np.mean(np.abs(preds_raw - y_true_raw)))

            mses.append(mse)
            maes.append(mae)
            rmses_raw.append(rmse_raw)
            maes_raw.append(mae_raw)

            logger.log(
                f"| {fold} | {len(train_x)} | {len(test_x)} | {total_epochs} | "
                f"{best_train_loss:.5f} | {best_val_loss:.5f} | "
                f"{mse:.5f} | {mae:.5f} | {rmse_raw:.2f} | {mae_raw:.2f} |"
            )

            # Save learning curve for the final fold of the standard model
            if variant == "standard" and fold == n_splits:
                fig_path = os.path.join(out_dir, "skiathos_learning_curve.png")
                plt.figure(figsize=(6, 4))
                plt.plot(history.history["loss"], label="Train Loss")
                plt.plot(history.history["val_loss"], label="Val Loss")
                plt.xlabel("Epochs")
                plt.ylabel("Composite Loss")
                plt.title("Water Demand Learning")
                plt.legend()
                plt.tight_layout()
                plt.savefig(fig_path, dpi=600)
                plt.close()

        summary_rows.append(
            (
                variant,
                nfcm.model.count_params(),
                np.mean(mses),
                np.std(mses),
                np.mean(maes),
                np.std(maes),
                np.mean(rmses_raw),
                np.std(rmses_raw),
                np.mean(maes_raw),
                np.std(maes_raw),
            )
        )
        logger.log("")

    logger.log("### Expanding-Window Summary\n")
    logger.log(
        "| Variant | Params | MSE (norm) | MAE (norm) | RMSE (m³) | MAE (m³) |"
    )
    logger.log("|---|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        v, params, m_mse, s_mse, m_mae, s_mae, m_rmse_r, s_rmse_r, m_mae_r, s_mae_r = row
        logger.log(
            f"| `{v}` | {params:,} | {m_mse:.5f} ± {s_mse:.5f} | {m_mae:.5f} ± {s_mae:.5f} | "
            f"{m_rmse_r:.2f} ± {s_rmse_r:.2f} | {m_mae_r:.2f} ± {s_mae_r:.2f} |"
        )
    logger.log(f"\n- Saved figure: `{os.path.join(out_dir, 'skiathos_learning_curve.png')}`\n---\n")


def run_feature_permutation_test(
    df, target_col, logger, n_perms=5, step=1, batch=64, l_slope=1, patience=10
):
    """
    Experiment 2 (Reviewer #3, Comment 2):
    Randomly permutes input feature column order (keeping target_col last)
    to test whether the 1D->2D reshape + 3x3 Conv2D is sensitive to feature order.
    """
    logger.log("## Experiment 2: Feature-Order Permutation Sensitivity Test\n")
    logger.log(
        f"- **Target column:** `{target_col}` | **Permutations:** `{n_perms}` | "
        f"`step={step}`, `batch={batch}`, `l_slope={l_slope}`\n"
    )
    logger.log(
        "| Perm | Feature Order | Epochs | Test MSE (norm) | Test MAE (norm) | Test RMSE | Test MAE |"
    )
    logger.log("|---:|---|---:|---:|---:|---:|---:|")

    feature_cols = [c for c in df.columns if c != target_col]
    y_min, y_max = df[target_col].min(), df[target_col].max()
    rng = np.random.default_rng(42)
    mses, maes, rmses_raw, maes_raw = [], [], [], []

    for p in range(n_perms):
        perm_features = list(rng.permutation(feature_cols)) if p > 0 else feature_cols
        df_perm = df[perm_features + [target_col]]

        # FIX: normalize the permuted dataframe
        df_norm = min_max_scaling(df_perm)
        x, y = split_input_target(df_norm, step)
        train_x, test_x, train_y, test_y = split_train_test(x, y)

        nfcm = build_variant_neural_fcm(
            train_x.shape[-1], fcm_iter=step, l_slope=l_slope, variant="standard"
        )
        cb = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True
            )
        ]
        history = nfcm.model.fit(
            train_x.astype(np.float32),
            train_y.astype(np.float32),
            batch_size=batch,
            epochs=500,
            validation_split=0.2,
            callbacks=cb,
            verbose=0,
        )

        preds = nfcm.predict_regression(test_x.astype(np.float32)).numpy()
        y_true = test_y[:, -1].astype(np.float32)

        mse = float(np.mean((preds - y_true) ** 2))
        mae = float(np.mean(np.abs(preds - y_true)))

        preds_raw = denormalize(preds, y_min, y_max)
        y_true_raw = denormalize(y_true, y_min, y_max)
        rmse_raw = float(np.sqrt(np.mean((preds_raw - y_true_raw) ** 2)))
        mae_raw = float(np.mean(np.abs(preds_raw - y_true_raw)))

        mses.append(mse)
        maes.append(mae)
        rmses_raw.append(rmse_raw)
        maes_raw.append(mae_raw)

        label = "Original" if p == 0 else ", ".join(perm_features)
        logger.log(
            f"| {p} | {label} | {len(history.history['loss'])} | "
            f"{mse:.5f} | {mae:.5f} | {rmse_raw:.2f} | {mae_raw:.2f} |"
        )

    logger.log(
        f"\n- **Aggregate across {n_perms} orderings:** "
        f"MSE (norm) = `{np.mean(mses):.5f} ± {np.std(mses):.5f}` | "
        f"MAE (norm) = `{np.mean(maes):.5f} ± {np.std(maes):.5f}` | "
        f"RMSE = `{np.mean(rmses_raw):.2f} ± {np.std(rmses_raw):.2f}` | "
        f"MAE = `{np.mean(maes_raw):.2f} ± {np.std(maes_raw):.2f}`\n---\n"
    )


def run_panama_stability_analysis(
    nfcm_trained, test_norm_data, logger, out_dir, max_horizon=12, l_slope=1,
    concept_names=None, tag="train_t1"
):
    """
    Experiment 3 (Reviewer #3, Comment 4):
    Evaluates (1) spectral radius & Frobenius norm of predicted W_i matrices,
    (2) state-change convergence ||a(t+1) - a(t)||_inf vs forecasting MSE
    over extended rollout horizons t = 1..max_horizon, and
    (3) concept state value trajectories over t to inspect fluctuations.
    """
    logger.log(f"## Experiment 3 ({tag}): Panama Recurrent Stability & Spectral Diagnostics\n")

    data = np.asarray(test_norm_data, dtype=np.float32)
    x0 = data[:-max_horizon]
    W_all = nfcm_trained.model.predict(x0, verbose=0)[:, :, :, 0]  # shape (M, N, N)
    n_concepts = x0.shape[1]
    if concept_names is None:
        concept_names = [f"C{i+1}" for i in range(n_concepts)]

    # 1. Weight matrix spectral diagnostics
    spectral_radii = np.array([np.max(np.abs(np.linalg.eigvals(W))) for W in W_all])
    frob_norms = np.linalg.norm(W_all, axis=(1, 2))
    diag_abs = np.mean(np.abs(np.diagonal(W_all, axis1=1, axis2=2)))
    out_row_abs = np.mean(np.abs(W_all[:, -1, :]))

    logger.log("### Weight Matrix Diagnostics (Test Set)\n")
    logger.log(f"- **Samples evaluated:** {len(W_all)} matrices of shape {W_all.shape[1]}×{W_all.shape[2]}")
    logger.log(
        f"- **Spectral radius $\\rho(W)$:** mean = `{np.mean(spectral_radii):.4f} ± {np.std(spectral_radii):.4f}`, "
        f"median = `{np.median(spectral_radii):.4f}`, p95 = `{np.percentile(spectral_radii, 95):.4f}`, "
        f"max = `{np.max(spectral_radii):.4f}`"
    )
    logger.log(
        f"- **Frobenius norm $\\|W\\|_F$:** mean = `{np.mean(frob_norms):.4f} ± {np.std(frob_norms):.4f}`, "
        f"max = `{np.max(frob_norms):.4f}`"
    )
    logger.log(
        f"- **Structural constraints check:** mean $|W_{{i,i}}|$ = `{diag_abs:.5f}`, "
        f"mean $|W_{{out,:}}|$ = `{out_row_abs:.5f}`\n"
    )

    # 2. Extended rollout: state delta (stability) vs forecasting MSE
    logger.log("### Extended Rollout Horizon Analysis\n")
    logger.log(
        "| Horizon (t) | Mean $\\|a(t)-a(t-1)\\|_\\infty$ | Max $\\|a(t)-a(t-1)\\|_\\infty$ | "
        "Forecast MSE (norm) | Forecast MAE (norm) | MSE Change vs t=1 |"
    )
    logger.log("|---:|---:|---:|---:|---:|---:|")

    a = tf.convert_to_tensor(x0, dtype=tf.float32)
    W_tf = tf.convert_to_tensor(W_all, dtype=tf.float32)
    horizons, max_deltas, mses = [], [], []
    state_history = [x0.copy()]  # t = 0 initial states; shape will be (max_horizon + 1, M, N)
    base_mse = None

    for t in range(1, max_horizon + 1):
        a_next = a[:, None, :] + tf.linalg.matmul(a[:, None, :], W_tf)
        a_next = sigmoid(a_next, l_slope)[:, 0, :]

        a_next_np = a_next.numpy()
        state_history.append(a_next_np)

        per_sample_inf = np.max(np.abs(a_next_np - a.numpy()), axis=-1)
        mean_delta = float(np.mean(per_sample_inf))
        worst_delta = float(np.max(per_sample_inf))

        y_true_t = data[t : t + len(x0), -1]
        preds_t = a_next_np[:, -1]
        mse_t = float(np.mean((preds_t - y_true_t) ** 2))
        mae_t = float(np.mean(np.abs(preds_t - y_true_t)))

        if base_mse is None:
            base_mse = mse_t
        rel_pct = ((mse_t - base_mse) / base_mse) * 100.0

        horizons.append(t)
        max_deltas.append(mean_delta)
        mses.append(mse_t)
        a = a_next

        logger.log(
            f"| {t} | {mean_delta:.5f} | {worst_delta:.5f} | "
            f"{mse_t:.5f} | {mae_t:.5f} | {rel_pct:+.1f}% |"
        )

    state_history = np.stack(state_history, axis=0)  # (T+1, M, N)
    t_axis = np.arange(0, max_horizon + 1)

    # Plot 1: Rollout MSE vs state-change convergence
    rollout_fig_path = os.path.join(out_dir, f"{tag}_panama_stability_rollout.png")
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(horizons, mses, "o-", color="tab:red", label="Forecast MSE")
    ax1.set_xlabel("FCM Inference Horizon (t steps)")
    ax1.set_ylabel("Forecast MSE (norm)", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(horizons, max_deltas, "s--", color="tab:blue", label="Mean ||a(t) - a(t-1)||_inf")
    ax2.set_ylabel("State Change ||a(t) - a(t-1)||_inf", color="tab:blue")
    plt.title("Panama Extended Rollout: Dynamical Stability vs. Forecast Drift")
    fig.tight_layout()
    plt.savefig(rollout_fig_path, dpi=600)
    plt.close()

    # Plot 2: Concept state value trajectories per t
    traj_fig_path = os.path.join(out_dir, f"{tag}_panama_state_trajectories.png")
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left panel: Target concept (nat_demand) across representative samples + test mean ± std
    target_traj = state_history[:, :, -1]  # (T+1, M)
    sample_indices = np.linspace(0, len(x0) - 1, 5, dtype=int)
    for idx in sample_indices:
        ax_left.plot(t_axis, target_traj[:, idx], marker="o", markersize=3, alpha=0.85, label=f"Sample #{idx}")

    mean_target = np.mean(target_traj, axis=1)
    std_target = np.std(target_traj, axis=1)
    ax_left.plot(t_axis, mean_target, color="black", linewidth=2.2, linestyle="--", label="Test Mean")
    ax_left.fill_between(t_axis, mean_target - std_target, mean_target + std_target, color="gray", alpha=0.18, label="±1 Std")
    ax_left.set_xlabel("FCM Iteration (t)")
    ax_left.set_ylabel(f"State Value ({concept_names[-1]})")
    ax_left.set_title("Target Concept Trajectories Across Test Samples")
    ax_left.set_ylim(0, 1.05)
    ax_left.grid(True, alpha=0.3)
    ax_left.legend(fontsize=8, ncol=2)

    # Right panel: All concepts evolving for one representative sample (middle of test set)
    rep_idx = len(x0) // 2
    for c_idx in range(n_concepts - 1):
        ax_right.plot(t_axis, state_history[:, rep_idx, c_idx], alpha=0.65, linewidth=1.2, label=concept_names[c_idx])
    ax_right.plot(
        t_axis, state_history[:, rep_idx, -1], color="black", linewidth=2.5, marker="o", markersize=4, label=f"{concept_names[-1]} (target)"
    )
    ax_right.set_xlabel("FCM Iteration (t)")
    ax_right.set_ylabel("Concept State Value a_i(t)")
    ax_right.set_title(f"All Concept Trajectories (Test Sample #{rep_idx})")
    ax_right.set_ylim(0, 1.05)
    ax_right.grid(True, alpha=0.3)
    ax_right.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.tight_layout()
    plt.savefig(traj_fig_path, dpi=600, bbox_inches="tight")
    plt.close()

    logger.log(f"\n- Saved figure: `{rollout_fig_path}`")

    # Plot 3: Representative sample initial inputs a(0) + generated weight matrix W_rep
    W_rep = W_all[rep_idx]       # shape (N, N)
    x0_rep = x0[rep_idx]         # shape (N,)
    aT_rep = state_history[-1, rep_idx, :]  # final state at t = max_horizon

    # Save raw arrays for reproducibility / re-plotting
    np.save(os.path.join(out_dir, f"{tag}_panama_W_sample_{rep_idx}.npy"), W_rep)
    np.save(os.path.join(out_dir, f"{tag}_panama_x0_sample_{rep_idx}.npy"), x0_rep)

    # Log initial inputs, final states, and incoming weights to the target concept
    logger.log(f"\n### Representative Sample Details (Test Sample #{rep_idx})\n")
    logger.log("| Concept | Initial Input $a_i(0)$ (norm) | Final State $a_i(T)$ (norm) | Weight to Target $W_{i,\\text{target}}$ |")
    logger.log("|---|---:|---:|---:|")
    for c_idx, cname in enumerate(concept_names):
        logger.log(
            f"| `{cname}` | {x0_rep[c_idx]:.4f} | {aT_rep[c_idx]:.4f} | {W_rep[c_idx, -1]:+.4f} |"
        )

    details_fig_path = os.path.join(out_dir, f"{tag}_panama_rep_sample_{rep_idx}_weight_and_inputs.png")
    fig, (ax_in, ax_w) = plt.subplots(
        1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 2.2]}
    )

    # Left panel: Initial input vector a(0)
    y_pos = np.arange(n_concepts)
    colors = ["tab:blue"] * (n_concepts - 1) + ["tab:red"]
    ax_in.barh(y_pos, x0_rep, color=colors, alpha=0.85)
    ax_in.set_yticks(y_pos)
    ax_in.set_yticklabels(concept_names, fontsize=8)
    ax_in.invert_yaxis()  # match top-to-bottom row order of the heatmap
    ax_in.set_xlim(0, 1.05)
    ax_in.set_xlabel("Normalized Initial Value $a_i(0)$")
    ax_in.set_title(f"Initial Inputs (Sample #{rep_idx})")
    ax_in.grid(True, axis="x", alpha=0.3)
    for i, val in enumerate(x0_rep):
        ax_in.text(val + 0.02, i, f"{val:.2f}", va="center", fontsize=7.5)

    # Right panel: Instance-specific weight matrix W_rep
    im, _ = heatmap(
        W_rep, concept_names, concept_names, ax=ax_w, cmap="coolwarm", vmin=-1.0, vmax=1.0
    )
    annotate_heatmap(im, valfmt="{x:.2f}", size=6.5)
    ax_w.set_title(f"Generated Weight Matrix $W$ (Sample #{rep_idx})", pad=35)

    fig.tight_layout()
    plt.savefig(details_fig_path, dpi=600, bbox_inches="tight")
    plt.close()

    logger.log(f"\n- Saved figure: `{details_fig_path}`")
    logger.log(f"- Saved figure: `{traj_fig_path}`\n---\n")

    return {
        "horizons": horizons,
        "mses": mses,
        "max_deltas": max_deltas,
        "spectral_radii": spectral_radii,
    }


if __name__ == "__main__":
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("reviewer3_results", timestamp)
    report_path = os.path.join(out_dir, f"reviewer3_report_{timestamp}.md")
    logger = ReportLogger(report_path)

    try:
        gpus = tf.config.list_physical_devices("GPU")
        logger.log(f"# Neural-FCM Revision Experiments Report (Reviewer #3)\n")
        logger.log(f"- **Run timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"- **TensorFlow version:** {tf.__version__}")
        logger.log(f"- **GPUs detected:** {len(gpus)} ({[g.name for g in gpus]})")
        logger.log(f"- **Output directory:** `{out_dir}`\n---\n")

        # 1. Skiathos (Comment 1 & Comment 2)
        df_water = pd.read_csv("data/skiathos/data_water.csv", sep=";", decimal=",")
        run_expanding_window_skiathos(
            df_water, logger, out_dir, n_splits=5, step=1, batch=64, l_slope=1, patience=10
        )
        run_feature_permutation_test(
            df_water, target_col=df_water.columns[-1], logger=logger, n_perms=5, step=1, batch=64, l_slope=1, patience=10
        )

        # 2. Panama stability comparison: trained at t=1 vs trained at t=4 (Comment 4)
        # df_panama = pd.read_csv("data/panama/continuous dataset.csv", index_col="datetime")
        # cols = list(df_panama.columns[1:]) + [df_panama.columns[0]]
        # df_panama = df_panama[cols]
        # df_norm = min_max_scaling(df_panama)

        # panama_results = {}
        # for train_h in [1, 4]:
        #     tag = f"train_t{train_h}"
        #     x, y = split_input_target(df_norm, timesteps=train_h)
        #     train_p, test_p, train_y, test_y = split_train_test(x, y)

        #     nfcm_p = build_variant_neural_fcm(
        #         train_p.shape[-1], fcm_iter=train_h, l_slope=1, variant="standard"
        #     )
        #     nfcm_p.model.fit(
        #         train_p.astype(np.float32),
        #         train_y.astype(np.float32),
        #         batch_size=64,
        #         epochs=500,
        #         validation_split=0.2,
        #         callbacks=[
        #             keras.callbacks.EarlyStopping(
        #                 monitor="val_loss", patience=10, restore_best_weights=True
        #             )
        #         ],
        #         verbose=0,
        #     )
        #     panama_results[train_h] = run_panama_stability_analysis(
        #         nfcm_p, test_p, logger, out_dir, max_horizon=12, l_slope=1,
        #         concept_names=list(df_panama.columns), tag=tag
        #     )

        # # Side-by-side comparison plot: train_t1 vs train_t4
        # comp_fig_path = os.path.join(out_dir, "panama_comparison_t1_vs_t4.png")
        # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        # for train_h, style in [(1, "o-"), (4, "s--")]:
        #     res = panama_results[train_h]
        #     ax1.plot(res["horizons"], res["mses"], style, label=f"Trained at t={train_h}")
        #     ax2.plot(res["horizons"], res["max_deltas"], style, label=f"Trained at t={train_h}")

        # ax1.set_xlabel("Rollout Horizon (t steps)")
        # ax1.set_ylabel("Forecast MSE (norm)")
        # ax1.set_title("Forecast Error Across Rollout Horizons")
        # ax1.grid(True, alpha=0.3)
        # ax1.legend()

        # ax2.set_xlabel("Rollout Horizon (t steps)")
        # ax2.set_ylabel("Mean ||a(t) - a(t-1)||_inf")
        # ax2.set_title("Dynamical Convergence Across Rollout Horizons")
        # ax2.grid(True, alpha=0.3)
        # ax2.legend()

        # fig.tight_layout()
        # plt.savefig(comp_fig_path, dpi=600)
        # plt.close()
        # logger.log(f"- Saved side-by-side comparison figure: `{comp_fig_path}`\n---\n")

        elapsed = time.time() - start_time
        
        logger.log(f"**Total runtime:** {elapsed:.1f} seconds")
        print(f"\nFull report saved to: {report_path}")
    finally:
        logger.close()