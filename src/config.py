"""Dataset registry: location, stored component order, and output folders."""
import argparse
import os

BUCKET = "s3://random-tensor-fields"
SCHEMA, GROUP = "data_schema.yaml", "tensors"
CANONICAL = ["xx", "yy", "zz", "xy", "xz", "yz"]   # order used everywhere in the code

# component order as STORED in each dataset
DATASETS = {
    "homogenization_sampling_01.zarr": ["xx", "yy", "zz", "xy", "xz", "yz"],
    "homogenization_sampling_02.zarr": ["xx", "yy", "zz", "yz", "xz", "xy"],  # fixed Voigt
}
DEFAULT = "homogenization_sampling_01.zarr"


def zarr_url(name):
    return f"{BUCKET}/{name}"


def canonical_perm(url):
    """Index array that reorders stored components into CANONICAL order."""
    stored = DATASETS[url.rstrip("/").split("/")[-1]]
    return [stored.index(c) for c in CANONICAL]


def plot_dir(name, *sub):
    """plots/<dataset>/<sub...>, created on demand."""
    path = os.path.join("plots", name, *sub)
    os.makedirs(path, exist_ok=True)
    return path


def dataset_from_args():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", nargs="?", default=DEFAULT, choices=list(DATASETS))
    return p.parse_args().dataset

def run_args():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", nargs="?", default=DEFAULT, choices=list(DATASETS))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    return a.dataset, a.seed