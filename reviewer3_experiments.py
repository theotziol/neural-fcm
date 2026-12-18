import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt
from dynamic_fcm import neural_fcm
from fcm_libr_tensorflow import sigmoid
from preprocessing import split_input_target, split_train_test, min_max_scaling


def fit_transform_minmax(train_df, test_df):
    """Leak-free min-max scaling fitted strictly on train_df."""
    min_vals = train_df.min()
    max_vals = train_df.max()
    denom = (max_vals - min_vals).replace(0, 1.0)
    return (train_df - min_vals) / denom, (test_df - min_vals) / denom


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
        x = keras.layers.Conv2D(input_shape**2, (3, 3), padding="same", activation="relu", kernel_regularizer=reg)(r)
        out = keras.layers.Conv2D(1, (1, 1), padding="same", activation="tanh")(x)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    nfcm.model = keras.Model(inputs=inpt, outputs=out)
    nfcm.initialize_loss_and_compile("regression")
    return nfcm


def run_expanding_window_skiathos(df_water, n_splits=5, step=1, batch=64, l_slope=1):
    """
    Chronological expanding-window validation on Skiathos across
    'standard', 'low_capacity', and 'regularized' variants.
    """
    n = len(df_water)
    fold_size = n // (n_splits + 1)
    df_norm = min_max_scaling(df_water)

    for variant in ["standard", "low_capacity", "regularized"]:
        mses, maes = [], []
        for fold in range(1, n_splits + 1):
            train_end = fold_size * fold
            test_end = min(fold_size * (fold + 1), n)
            

            train_df = df_norm.iloc[:train_end]
            test_df = df_norm.iloc[train_end:test_end]
            

            train_x, train_y = split_input_target(train_df, timesteps=step)
            test_x, test_y = split_input_target(test_df, timesteps=step)

            nfcm = build_variant_neural_fcm(train_x.shape[-1], fcm_iter=step, l_slope=l_slope, variant=variant)
            cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)]
            history = nfcm.model.fit(
                train_x.astype(np.float32), train_y.astype(np.float32),
                batch_size=batch, epochs=500, validation_split=0.2, callbacks=cb, verbose=0
            )

            preds = nfcm.predict_regression(test_x.astype(np.float32)).numpy()
            y_true = test_y[:, -1].astype(np.float32)
            mses.append(np.mean((preds - y_true) ** 2))
            maes.append(np.mean(np.abs(preds - y_true)))

            # Save learning curve for the final fold of the standard model
            if variant == "standard" and fold == n_splits:
                plt.figure(figsize=(6, 4))
                plt.plot(history.history["loss"], label="Train Loss")
                plt.plot(history.history["val_loss"], label="Val Loss")
                plt.xlabel("Epochs")
                plt.ylabel("Composite Loss")
                plt.title("Skiathos Learning Curve (Final Expanding Fold)")
                plt.legend()
                plt.tight_layout()
                plt.savefig("skiathos_learning_curve.png", dpi=600)
                plt.close()

        print(f"[{variant}] Expanding-Window MSE: {np.mean(mses):.5f} ± {np.std(mses):.5f} | "
              f"MAE: {np.mean(maes):.5f} ± {np.std(maes):.5f}")


def run_feature_permutation_test(df, target_col, n_perms=5, step=1, batch=64, l_slope=1):
    """
    Randomly permutes input feature column order (keeping target_col last)
    to test whether the 1D->2D reshape + 3x3 Conv2D is sensitive to feature order.
    """
    feature_cols = [c for c in df.columns if c != target_col]
    rng = np.random.default_rng(42)
    mses, maes = [], []

    for p in range(n_perms):
        perm_features = list(rng.permutation(feature_cols)) if p > 0 else feature_cols
        df_perm = df[perm_features + [target_col]]

        split_idx = int(0.8 * len(df_perm))
        df_norm = min_max_scaling(df_perm)
        x, y = split_input_target(df_norm, step)

        train_x, test_x, train_y, test_y = split_train_test(x,y)

        nfcm = build_variant_neural_fcm(train_x.shape[-1], fcm_iter=step, l_slope=l_slope, variant="standard")
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)]
        nfcm.model.fit(
            train_x.astype(np.float32), train_y.astype(np.float32),
            batch_size=batch, epochs=500, validation_split=0.2, callbacks=cb, verbose=0
        )

        preds = nfcm.predict_regression(test_x.astype(np.float32)).numpy()
        y_true = test_y[:, -1].astype(np.float32)
        mse = np.mean((preds - y_true) ** 2)
        mae = np.mean(np.abs(preds - y_true))
        mses.append(mse)
        maes.append(mae)
        print(f"Perm {p} ({'original' if p == 0 else 'shuffled'}): MSE={mse:.5f}, MAE={mae:.5f}")

    print(f"\nAcross {n_perms} orderings -> MSE: {np.mean(mses):.5f} ± {np.std(mses):.5f} | "
          f"MAE: {np.mean(maes):.5f} ± {np.std(maes):.5f}")


def run_panama_stability_analysis(nfcm_trained, test_norm_df, max_horizon=12, l_slope=1):
    """
    Evaluates (1) spectral radius & Frobenius norm of predicted W_i matrices,
    and (2) state-change convergence ||a(t+1) - a(t)||_inf vs forecasting MSE
    over extended rollout horizons t = 1..max_horizon.
    """
    data = np.asarray(test_norm_df, dtype=np.float32)
    x0 = data[:-max_horizon]
    W_all = nfcm_trained.model.predict(x0, verbose=0)[:, :, :, 0]  # shape (M, N, N)

    # 1. Weight matrix spectral diagnostics
    spectral_radii = [np.max(np.abs(np.linalg.eigvals(W))) for W in W_all]
    frob_norms = np.linalg.norm(W_all, axis=(1, 2))
    print(f"Spectral radius ρ(W): mean={np.mean(spectral_radii):.4f} ± {np.std(spectral_radii):.4f}, "
          f"max={np.max(spectral_radii):.4f}")
    print(f"Frobenius norm ||W||_F: mean={np.mean(frob_norms):.4f} ± {np.std(frob_norms):.4f}")

    # 2. Extended rollout: state delta (stability) vs forecasting MSE
    a = tf.convert_to_tensor(x0, dtype=tf.float32)
    W_tf = tf.convert_to_tensor(W_all, dtype=tf.float32)
    horizons, max_deltas, mses = [], [], []

    for t in range(1, max_horizon + 1):
        a_next = a[:, None, :] + tf.linalg.matmul(a[:, None, :], W_tf)
        a_next = sigmoid(a_next, l_slope)[:, 0, :]

        delta = tf.reduce_mean(tf.reduce_max(tf.abs(a_next - a), axis=-1)).numpy()
        y_true_t = data[t : t + len(x0), -1]
        mse_t = np.mean((a_next[:, -1].numpy() - y_true_t) ** 2)

        horizons.append(t)
        max_deltas.append(delta)
        mses.append(mse_t)
        a = a_next
        print(f"t={t:2d} | Mean max state change ||a(t)-a(t-1)||_inf = {delta:.5f} | Forecast MSE = {mse_t:.5f}")

    # Plot stability vs error
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(horizons, mses, "o-", color="tab:red", label="Forecast MSE")
    ax1.set_xlabel("FCM Inference Horizon (t steps)")
    ax1.set_ylabel("Forecast MSE (norm)", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(horizons, max_deltas, "s--", color="tab:blue", label="Mean ||a(t) - a(t-1)||_inf")
    ax2.set_ylabel("State Change ||a(t) - a(t-1)||_inf", color="tab:blue")
    plt.title("Panama Extended Rollout: Dynamical Stability vs. Forecast Drift")
    fig.tight_layout()
    plt.savefig("panama_stability_rollout.png", dpi=600)
    plt.close()


if __name__ == "__main__":
    # 1. Skiathos (Comment 1 & Comment 2)
    df_water = pd.read_csv("data/skiathos/data_water.csv", sep=";", decimal=",")
    run_expanding_window_skiathos(df_water, n_splits=5, step=1, batch=64, l_slope=1)
    run_feature_permutation_test(df_water, target_col=df_water.columns[-1], n_perms=5, step=1, batch=64, l_slope=1)

    # 2. Panama stability (Comment 4)
    df_panama = pd.read_csv("data/panama/continuous dataset.csv", index_col="datetime")
    cols = list(df_panama.columns[1:]) + [df_panama.columns[0]]
    df_panama = df_panama[cols]
    split_idx = int(0.8 * len(df_panama))
    df_norm = min_max_scaling(df_panama)
    x, y = split_input_target(df_norm, timesteps=1)
    train_p, test_p, train_y, test_y = split_train_test(x,y)
    # train_p, test_p = fit_transform_minmax(df_panama.iloc[:split_idx], df_panama.iloc[split_idx:])
    # tr_x, tr_y = split_input_target(train_p, timesteps=1)
    nfcm_p = build_variant_neural_fcm(train_p.shape[-1], fcm_iter=1, l_slope=1, variant="standard")
    nfcm_p.model.fit(
        train_p.astype(np.float32), train_y.astype(np.float32),
        batch_size=64, epochs=500, validation_split=0.2,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=0
    )
    run_panama_stability_analysis(nfcm_p, test_p, max_horizon=12, l_slope=1)