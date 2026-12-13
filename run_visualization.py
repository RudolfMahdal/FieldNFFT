import os
import numpy as np
import matplotlib.pyplot as plt
from src.data import load_split_data, domain_setup
from src.spectral import fit_empirical_spectra
from src.validation import generate_ensemble
COMPS = ["xx", "yy", "zz", "xy", "xz", "yz"]
def main():
    from src.config import SCHEMA, GROUP, zarr_url, plot_dir, dataset_from_args

    name = dataset_from_args()
    out_dir = plot_dir(name, "visualization")
    ZARR_URL = zarr_url(name)
    
    print("Loading data...")
    d = load_split_data(ZARR_URL, SCHEMA, GROUP, val_fraction=0.3, seed=7)
    x, L, w = domain_setup(d.barycenters)
    
    print("Calculating spectra and cross-correlations (Cholesky)...")
    specs = fit_empirical_spectra(x, d.z_train, w, L, N_freq=64, target_variance=1.0)
    
    # Cholesky matrix from training data (binds tensor components for physical consistency)
    z_flat = d.z_train.reshape(-1, 6)
    L_matrix = np.linalg.cholesky(np.corrcoef(z_flat, rowvar=False))
    
    print("Generating 1 synthetic sample...")
    z_synth = generate_ensemble(x, specs, n_real=1, seed=42, L_matrix=L_matrix)
    
    # Denormalization - returning to raw physical values
    v_synth_raw = z_synth[0] * d.sd + d.mu
    v_real_raw = d.z_val[0] * d.sd + d.mu  # First sample from the validation set
    
    # Plotting
    print("Plotting 3D comparison...")
    fig = plt.figure(figsize=(16, 10))
    px, py, pz = x[:, 0], x[:, 1], x[:, 2]

    def plot_scatter(ax_idx, data, title, cmap, vmin, vmax):
        ax = fig.add_subplot(2, 2, ax_idx, projection='3d')
        scatter = ax.scatter(px, py, pz, c=data, cmap=cmap, s=5, alpha=0.8, vmin=vmin, vmax=vmax)
        fig.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
        ax.set_title(title)
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        
    for row, comp, cmap in [(0, 0, "viridis"), (1, 3, "plasma")]:
        lo, hi = np.percentile(v_real_raw[:, comp], [1, 99])
        plot_scatter(2 * row + 1, v_real_raw[:, comp], f"Validation sample, {COMPS[comp]}", cmap, lo, hi)
        plot_scatter(2 * row + 2, v_synth_raw[:, comp], f"Synthetic sample, {COMPS[comp]}", cmap, lo, hi)

    plt.tight_layout()
    plot_path = f"{out_dir}/real_vs_synth_3d.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Done! Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()