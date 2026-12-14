import os
import numpy as np

from src.data import load_split_data, domain_setup
from src.spectral import fit_empirical_spectra
from src.validation import (generate_ensemble, variogram_report,
                            make_pairs, make_bins, empirical_variogram)

def main():
    from src.config import SCHEMA, GROUP, zarr_url, plot_dir, run_args
    name, SEED = run_args()
    out_dir = plot_dir(name, "validation")
    ZARR_URL = zarr_url(name)
    N_FREQ, N_REAL, VAL_FRACTION = 64, 200, 0.3

    print(f"Loading data from {ZARR_URL}...")
    d = load_split_data(ZARR_URL, SCHEMA, GROUP, VAL_FRACTION, SEED)
    print(f"Split: train={len(d.train_idx)}, validation={len(d.val_idx)}")

    x, L, w = domain_setup(d.barycenters)
    print(f"Physical domain size L = {L:.3f}")

    print("Estimating spectrum from TRAINING data only (non-parametric)...")
    specs = fit_empirical_spectra(x, d.z_train, w, L, N_FREQ, target_variance=1.0)

    # Calculate Cholesky decomposition of the component correlation matrix
    print("Calculating component cross-correlations (Cholesky decomposition)...")
    z_flat = d.z_train.reshape(-1, 6)
    corr_matrix = np.corrcoef(z_flat, rowvar=False)
    L_matrix = np.linalg.cholesky(corr_matrix)

    print(f"Generating synthetic fields ({N_REAL} realizations, FINUFFT type 2)...")
    z_synth = generate_ensemble(x, specs, n_real=N_REAL, L_matrix=L_matrix)

    # nugget calibration from TRAINING data only
    i, j, dist = make_pairs(d.barycenters)
    bins = make_bins(dist)
    g_tr, cnt = empirical_variogram(d.z_train, i, j, dist, bins)
    z_smooth = z_synth                                  # coupled smooth part
    g_sy = np.mean([empirical_variogram(z, i, j, dist, bins)[0] for z in z_smooth], axis=0)
    k0 = int(np.flatnonzero(cnt > 0)[0])
    tau = np.clip((g_tr[k0] - g_sy[k0]) / (1.0 - g_sy[k0]), 0.0, 0.9)
    print(f"  nugget tau per component (bin {k0}):", np.round(tau, 3))

    rng = np.random.default_rng(123)
    eps = rng.standard_normal(z_smooth.shape) @ L_matrix.T   # coupled nugget
    z_synth = np.sqrt(1.0 - tau) * z_smooth + np.sqrt(tau) * eps
    
    print("Computing variograms and comparing with validation data...")
    from src.spectral import mean_periodogram, radial_profile

    print("\nSpectral closure test (synth/train power ratio per shell):")
    print("comp | " + " ".join(f"s{s:<5d}" for s in range(6)))
    for c, comp in enumerate(["xx", "yy", "zz", "xy", "xz", "yz"]):
        P_tr = mean_periodogram(x, d.z_train[:, :, c:c + 1], w, L, N_FREQ)
        P_sy = mean_periodogram(x, z_synth[:40, :, c:c + 1], w, L, N_FREQ)
        _, S_tr, _ = radial_profile(P_tr, N_FREQ)
        _, S_sy, _ = radial_profile(P_sy, N_FREQ)
        print(f"{comp:>4} | " + " ".join(f"{S_sy[s] / S_tr[s]:6.2f}" for s in range(6)))
    _, _, _, _, m = variogram_report(d.z_train, d.z_val, z_synth, d.barycenters, out_dir,
                                 tag=f"_seed{SEED}", title=f"{name}, split seed {SEED}")

    comps = ["xx", "yy", "zz", "xy", "xz", "yz"]
    print("\nVariogram RMSE (lower = better):")
    for c, comp in enumerate(comps):
        print(f"  {comp}: synth vs val = {m['rmse_synth_vs_val'][c]:.4f} | "
              f"train vs val (noise floor) = {m['rmse_train_vs_val'][c]:.4f} | "
              f"var synth = {m['var_synth'][c]:.3f}, var val = {m['var_val'][c]:.3f}")
        
    print("std of per-sample spatial mean, val  :", np.round(d.z_val.mean(axis=1).std(axis=0), 2))
    print("std of per-sample spatial mean, synth:", np.round(z_synth.mean(axis=1).std(axis=0), 2))
    print("std of per-sample spatial mean, train:", np.round(d.z_train.mean(axis=1).std(axis=0), 2))
    print(f"\nFull validation plot saved to: {out_dir}/validation_variograms_seed{SEED}.png")

if __name__ == "__main__":
    main()