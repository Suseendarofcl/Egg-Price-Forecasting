"""
gru_model.py
------------
Recurrent neural network candidate (GRU) for next-day egg price forecasting.

Each sample is the previous `window` days of one zone (price level, daily
change, feed, fuel, weather, outbreak flag, calendar signals, zone one-hot);
the network predicts the next day's price CHANGE in zone-standardised units,
which is then added back to yesterday's price.

TensorFlow is optional. If it is not installed (or --retrain-gru is not
passed), the pipeline re-uses the cached GRU predictions shipped in
models/cache/, so the comparison tables stay complete and reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FESTIVAL_MONTHS, ZONES
from modeling import SEED, TARGET

SEQ_CONT = ["Maize_Price", "Diesel_Price", "Temperature", "Humidity"]
VAL_FRACTION = 0.15      # last 15% of the training dates -> early-stopping validation


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def _scalers(panel: pd.DataFrame, fit_end: pd.Timestamp) -> dict:
    fit = panel[panel["Date"] <= fit_end]
    return {
        "zone_mean": fit.groupby("Zone")[TARGET].mean().to_dict(),
        "zone_std": fit.groupby("Zone")[TARGET].std().to_dict(),
        "cont_mean": fit[SEQ_CONT].mean().to_dict(),
        "cont_std": fit[SEQ_CONT].std().to_dict(),
    }


def make_sequences(panel: pd.DataFrame, window: int, fit_end: pd.Timestamp):
    """Return X (n, window, n_features), y (scaled change), and a meta frame (Zone, Date, last, std)."""
    sc = _scalers(panel, fit_end)
    X, y, meta = [], [], []
    for zi, zone in enumerate(ZONES):
        z = panel[panel["Zone"] == zone].sort_values("Date").reset_index(drop=True)
        price = z[TARGET].to_numpy()
        zstd = sc["zone_std"][zone]
        month = z["Date"].dt.month.to_numpy()
        feats = [
            (price - sc["zone_mean"][zone]) / zstd,
            np.r_[0.0, np.diff(price)] / zstd,
        ]
        feats += [((z[c] - sc["cont_mean"][c]) / sc["cont_std"][c]).to_numpy() for c in SEQ_CONT]
        feats += [z["Bird_Flu"].to_numpy(float),
                  np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
                  np.isin(month, FESTIVAL_MONTHS).astype(float)]
        onehot = np.zeros((len(z), len(ZONES)))
        onehot[:, zi] = 1.0
        F = np.column_stack(feats + [onehot])
        for t in range(window, len(z)):
            X.append(F[t - window:t])
            y.append((price[t] - price[t - 1]) / zstd)
            meta.append((zone, z.at[t, "Date"], price[t - 1], zstd, price[t]))
    meta = pd.DataFrame(meta, columns=["Zone", "Date", "Last_Price", "Zone_Std", "Actual"])
    return np.asarray(X, dtype="float32"), np.asarray(y, dtype="float32"), meta


def build_gru(n_features: int, window: int, units: int, dropout: float, lr: float):
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, n_features)),
        tf.keras.layers.GRU(units, dropout=dropout),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mae")
    return model


def fit_predict(panel: pd.DataFrame, train_end: pd.Timestamp, predict_from: pd.Timestamp,
                predict_to: pd.Timestamp, first_target: pd.Timestamp, *, window: int = 30,
                units: int = 32, dropout: float = 0.0, lr: float = 1e-3, epochs: int = 60,
                patience: int = 8, seed: int = SEED):
    """Train on targets in [first_target, train_end] and predict targets in [predict_from, predict_to].

    The last VAL_FRACTION of the training dates is held out for early stopping.
    Returns (predictions frame, history dict, fit-period predictions frame).
    """
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)

    X, y, meta = make_sequences(panel, window, fit_end=train_end)
    is_fit = ((meta["Date"] >= first_target) & (meta["Date"] <= train_end)).to_numpy()
    fit_dates = np.sort(meta.loc[is_fit, "Date"].unique())
    val_start = fit_dates[int(len(fit_dates) * (1 - VAL_FRACTION))]
    tr = is_fit & (meta["Date"] < val_start).to_numpy()
    va = is_fit & (meta["Date"] >= val_start).to_numpy()
    te = ((meta["Date"] >= predict_from) & (meta["Date"] <= predict_to)).to_numpy()

    model = build_gru(X.shape[2], window, units, dropout, lr)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                            restore_best_weights=True)
    hist = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=epochs,
                     batch_size=64, shuffle=True, verbose=0, callbacks=[stop])

    def to_price(mask):
        m = meta[mask].copy()
        m["Pred"] = m["Last_Price"] + model.predict(X[mask], verbose=0).ravel() * m["Zone_Std"]
        return m[["Zone", "Date", "Actual", "Pred"]]

    val = to_price(va)
    history = {"loss": [float(v) for v in hist.history["loss"]],
               "val_loss": [float(v) for v in hist.history["val_loss"]],
               "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
               "val_mae_inr": float(np.mean(np.abs(val["Actual"] - val["Pred"]))),
               "n_params": int(model.count_params())}
    return to_price(te), history, to_price(tr | va)
