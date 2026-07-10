"""
Public water-quality Raman data loaders.

Primary source: Duong et al. (2022) — SERS titrations of mineral water hardness
(Evian, Volvic, Contrex) on Zenodo (CC-BY 4.0).

Secondary source: Fornasaro et al. (2020) adenine SERS concentrations via RamanSPy
(auto-download from Zenodo) — useful for analyte-quantification demos.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WATER_DIR = PROJECT_ROOT / "data" / "water_quality"

ZENODO_HARDNESS_RECORD = "6980619"
HARDNESS_CSV_785 = "MD150 to 155_Master_df_785_corrected_mod_v02.csv"
HARDNESS_DOWNLOAD_URL = (
    "https://zenodo.org/api/records/6980619/files/"
    "MD150%20to%20155_Master_df_785_corrected_mod_v02.csv/content"
)

META_COLUMNS = 14
WATER_BRANDS: tuple[str, ...] = ("Evian", "Volvic", "Contrex")

TaskType = Literal["brand", "hardness_titration"]


@dataclass(frozen=True)
class WaterQualityDataset:
    """Container for water-quality Raman tensors."""

    spectral_data: np.ndarray
    labels: np.ndarray
    wavenumbers: np.ndarray
    class_names: list[str]
    split: str
    task: str
    metadata_df: pd.DataFrame

    @property
    def n_samples(self) -> int:
        return int(self.spectral_data.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.spectral_data.shape[1])


def get_default_water_dir() -> Path:
    return DEFAULT_WATER_DIR


def ensure_mineral_water_dataset(data_dir: Path | None = None) -> Path:
    """Download Zenodo mineral-water hardness CSV if missing."""
    target = Path(data_dir) if data_dir is not None else get_default_water_dir()
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / "mineral_water_hardness_785.csv"

    if csv_path.exists():
        logger.info("Water hardness dataset found at %s", csv_path)
        return csv_path

    logger.info("Downloading mineral water hardness Raman data from Zenodo (~5 MB)...")
    try:
        urllib.request.urlretrieve(HARDNESS_DOWNLOAD_URL, csv_path)
        logger.info("Download complete: %s", csv_path)
        return csv_path
    except Exception as exc:
        manual = (
            f"Automatic download failed: {exc}\n"
            f"Manual: https://zenodo.org/records/{ZENODO_HARDNESS_RECORD}\n"
            f"Save as: {csv_path}"
        )
        raise RuntimeError(manual) from exc


def load_mineral_water_hardness(
    data_dir: Path | None = None,
    task: TaskType = "brand",
    test_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[WaterQualityDataset, WaterQualityDataset]:
    """
    Load open mineral-water SERS hardness titration spectra.

    Parameters
    ----------
    data_dir : Path, optional
        Cache directory for the Zenodo CSV.
    task : {'brand', 'hardness_titration'}
        ``brand`` classifies Evian / Volvic / Contrex (3 classes).
        ``hardness_titration`` bins EDTA titration stage (low/med/high hardness proxy).
    test_fraction : float
        Stratified hold-out fraction.
    random_state : int
        RNG seed for splitting.

    Returns
    -------
    train, test : WaterQualityDataset
    """
    csv_path = ensure_mineral_water_dataset(data_dir)
    df = pd.read_csv(csv_path, sep=";")

    wavenumber_cols = df.columns[META_COLUMNS:]
    wavenumbers = np.array([float(col) for col in wavenumber_cols], dtype=np.float64)
    spectral_data = df[wavenumber_cols].values.astype(np.float64)

    if task == "brand":
        class_names = list(WATER_BRANDS)
        brand_to_id = {name: index for index, name in enumerate(class_names)}
        labels = np.array([brand_to_id[str(b)] for b in df["water_sample"]], dtype=np.int64)
    elif task == "hardness_titration":
        edta = df["C_EDTA (microM)"].values.astype(float)
        tertiles = np.quantile(edta, [0.33, 0.66])
        labels = np.zeros(len(edta), dtype=np.int64)
        labels[edta > tertiles[0]] = 1
        labels[edta > tertiles[1]] = 2
        class_names = ["Low EDTA (harder water)", "Medium titration", "High EDTA (softer)"]
    else:
        raise ValueError(f"Unknown task: {task}")

    train_idx, test_idx = _stratified_split(labels, test_fraction, random_state)

    train = WaterQualityDataset(
        spectral_data=spectral_data[train_idx],
        labels=labels[train_idx],
        wavenumbers=wavenumbers,
        class_names=class_names,
        split="train",
        task=task,
        metadata_df=df.iloc[train_idx].reset_index(drop=True),
    )
    test = WaterQualityDataset(
        spectral_data=spectral_data[test_idx],
        labels=labels[test_idx],
        wavenumbers=wavenumbers,
        class_names=class_names,
        split="test",
        task=task,
        metadata_df=df.iloc[test_idx].reset_index(drop=True),
    )

    logger.info(
        "Loaded water quality '%s': train=%d test=%d bands=%d (%.0f–%.0f cm⁻¹)",
        task,
        train.n_samples,
        test.n_samples,
        train.n_bands,
        wavenumbers.min(),
        wavenumbers.max(),
    )
    return train, test


def load_adenine_concentration(
    max_samples: int | None = None,
    n_concentration_bins: int = 5,
    random_state: int = 42,
) -> tuple[WaterQualityDataset, WaterQualityDataset]:
    """
    Load RamanSPy adenine SERS dataset (aqueous analyte concentrations).

    Bins continuous adenine concentrations into classes for classification demos.
    Requires network access on first run (Zenodo download via RamanSPy).
    """
    import ramanspy as rp
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    adenine_csv = project_root / "ILSdata.csv"
    if adenine_csv.exists():
        spectra_df, _extra, concentration_labels = rp.datasets.adenine(
            file=str(adenine_csv), download=False
        )
    else:
        spectra_df, _extra, concentration_labels = rp.datasets.adenine(download=True)

    wavenumbers = np.array([float(col) for col in spectra_df.columns], dtype=np.float64)
    spectral_data = spectra_df.values.astype(np.float64)
    concentrations = np.asarray(concentration_labels, dtype=np.float64)

    bin_edges = np.quantile(
        concentrations, np.linspace(0, 1, n_concentration_bins + 1)
    )
    bin_edges[-1] += 1e-6
    labels = np.digitize(concentrations, bin_edges[1:-1], right=True)
    class_names = [
        f"Adenine bin {index + 1} ({bin_edges[index]:.2g}–{bin_edges[index + 1]:.2g})"
        for index in range(n_concentration_bins)
    ]

    if max_samples and max_samples < spectral_data.shape[0]:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(spectral_data.shape[0], size=max_samples, replace=False)
        spectral_data = spectral_data[indices]
        labels = labels[indices]
        concentrations = concentrations[indices]

    meta = pd.DataFrame({"adenine_concentration": concentrations})
    train_idx, test_idx = _stratified_split(labels, 0.25, random_state)

    train = WaterQualityDataset(
        spectral_data=spectral_data[train_idx],
        labels=labels[train_idx],
        wavenumbers=wavenumbers,
        class_names=class_names,
        split="train",
        task="adenine_concentration",
        metadata_df=meta.iloc[train_idx].reset_index(drop=True),
    )
    test = WaterQualityDataset(
        spectral_data=spectral_data[test_idx],
        labels=labels[test_idx],
        wavenumbers=wavenumbers,
        class_names=class_names,
        split="test",
        task="adenine_concentration",
        metadata_df=meta.iloc[test_idx].reset_index(drop=True),
    )
    return train, test


def summarize_water_dataset(dataset: WaterQualityDataset) -> str:
    """Human-readable dataset summary."""
    unique, counts = np.unique(dataset.labels, return_counts=True)
    names = [dataset.class_names[int(label)] for label in unique]
    return "\n".join(
        [
            f"Domain: Water quality ({dataset.task})",
            f"Split: {dataset.split}",
            f"Samples: {dataset.n_samples:,} | Bands: {dataset.n_bands}",
            f"Wavenumber range: {dataset.wavenumbers.min():.1f}-{dataset.wavenumbers.max():.1f} cm-1",
            f"Classes: {', '.join(names)}",
            f"Counts: {dict(zip(names, counts.tolist()))}",
        ]
    )


def _stratified_split(
    labels: np.ndarray,
    test_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for class_id in np.unique(labels):
        class_idx = np.flatnonzero(labels == class_id)
        rng.shuffle(class_idx)
        n_test = max(1, int(len(class_idx) * test_fraction))
        test_indices.extend(class_idx[:n_test].tolist())
        train_indices.extend(class_idx[n_test:].tolist())
    return np.array(train_indices, dtype=np.int64), np.array(test_indices, dtype=np.int64)
