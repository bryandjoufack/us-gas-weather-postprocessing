import numpy as np
from scipy.stats import norm

def mean_bias(y_true, y_pred) -> float:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return float(np.mean(y_pred - y_true))

def mae(y_true, y_pred) -> float:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true)))

def rmse(y_true, y_pred) -> float:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

def crps_gaussian(y_true, mu, sigma) -> np.ndarray:

    y_true = np.asarray(y_true, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    safe_sigma = np.where(sigma>0, sigma, 1.0)
    z = (y_true - mu)/ safe_sigma

    crps_normal = safe_sigma * (
        z * (2.0 * norm.cdf(z) - 1.0) 
        + 2.0 * norm.pdf(z) 
        - 1.0 / np.sqrt(np.pi)
    )

    return np.where(sigma > 0, crps_normal, np.abs(y_true - mu))

def mean_crps_gaussian(y_true, mu, sigma) -> float:

    return float(np.mean(crps_gaussian(y_true, mu, sigma)))

def score_summary(df, target_col="realized_pwhdd", mu_col="ens_mean_pwhdd", sigma_col="ens_std_pwhdd") -> dict:

    y = df[target_col]
    mu = df[mu_col]
    sigma = df[sigma_col]

    return {
        "n_obs": len(df),
        "bias": mean_bias(y, mu),
        "mae": mae(y, mu),
        "rmse": rmse(y, mu),
        "crps": mean_crps_gaussian(y, mu, sigma),
    }

#SANITY CHECKS

if __name__ == "__main__":
    # 1. Zero-variance limit: CRPS must equal |y - mu|
    c_zero = crps_gaussian(y_true=[10.0, 0.0], mu=[8.0, 0.0], sigma=[0.0, 0.0])
    assert np.allclose(c_zero, [2.0, 0.0]), f"Expected [2.0, 0.0], got {c_zero}"

    # 2. Exact analytical value when y == mu
    sigma_test = 4.0
    expected = sigma_test * (np.sqrt(2.0) - 1.0) / np.sqrt(np.pi)
    c_center = crps_gaussian(y_true=20.0, mu=20.0, sigma=sigma_test)
    assert np.isclose(c_center, expected), f"Expected {expected:.6f}, got {c_center:.6f}"

    # 3. Overconfidence penalty: being off by 5 with sigma=0.5 hurts more than sigma=5.0
    c_overconfident = crps_gaussian(y_true=25.0, mu=20.0, sigma=0.5)
    c_honest = crps_gaussian(y_true=25.0, mu=20.0, sigma=5.0)
    assert c_overconfident > c_honest, "Overconfident forecast should have a higher (worse) CRPS!"

    print("All metrics sanity checks passed!")
    print(f"  Zero-sigma CRPS : {c_zero}")
    print(f"  Centered CRPS   : {c_center:.4f} (analytical: {expected:.4f})")
    print(f"  Overconfident   : {c_overconfident:.4f} vs Honest spread: {c_honest:.4f}")