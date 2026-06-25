"""
Data loading utilities for the Ho et al. (2019) bacterial Raman dataset.

The Ho et al. corpus contains >80k single-cell Raman spectra from 30 bacterial
and yeast reference isolates acquired in the fingerprint region (~380–1800 cm⁻¹).
RamanSPy wraps these arrays as :class:`ramanspy.core.SpectralContainer` objects
with ``spectral_data`` of shape (N, B) and integer strain labels.

Reference
---------
Ho, C.S., Jean, N., Hogan, C.A. et al. Rapid identification of pathogenic
bacteria using Raman spectroscopy and deep learning. Nat Commun 10, 4927 (2019).
"""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import ramanspy as rp

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "bacteria"

DROPBOX_DATA_URL = (
    "https://www.dropbox.com/sh/gmgduvzyl5tken6/AABtSWXWPjoUBkKyC2e7Ag6Da?dl=1"
)

REQUIRED_FILES: tuple[str, ...] = (
    "X_reference.npy",
    "y_reference.npy",
    "X_test.npy",
    "y_test.npy",
    "wavenumbers.npy",
)

CLINICAL_FILES: tuple[str, ...] = (
    "X_2018clinical.npy",
    "y_2018clinical.npy",
    "X_2019clinical.npy",
    "y_2019clinical.npy",
)

DatasetSplit = Literal["train", "test", "val", "clinical2018", "clinical2019"]

CLINICAL_SPLITS: tuple[str, ...] = ("clinical2018", "clinical2019")

# Five-species cohort present in Ho et al. clinical acquisitions (2018/2019).
CLINICAL_SPECIES_LABELS: tuple[int, ...] = (0, 2, 3, 5, 6)


def clinical_species_names(metadata: "BacteriaMetadata") -> dict[int, str]:
    """Return species names for the five clinical cohort label indices."""
    return {label: metadata.species_names[label] for label in CLINICAL_SPECIES_LABELS}


@dataclass(frozen=True)
class BacteriaDataset:
    """
    Container for a loaded bacteria Raman split.

    Attributes
    ----------
    spectral_data : np.ndarray, shape (N, B)
        Raw intensity matrix (a.u.) for N single-cell spectra across B wavenumbers.
    labels : np.ndarray, shape (N,)
        Zero-based integer indices mapping each spectrum to one of 30 isolates.
    wavenumbers : np.ndarray, shape (B,)
        Raman shift axis in cm⁻¹ (fingerprint region).
    split : str
        Dataset partition identifier (``train``, ``test``, or ``val``).
    """

    spectral_data: np.ndarray
    labels: np.ndarray
    wavenumbers: np.ndarray
    split: str

    @property
    def n_samples(self) -> int:
        return int(self.spectral_data.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.spectral_data.shape[1])


@dataclass(frozen=True)
class BacteriaMetadata:
    """Human-readable pathogen and antibiotic labels for the 30 reference classes."""

    species_names: list[str]
    antibiotic_names: list[str]


def get_default_data_dir() -> Path:
    """Return the canonical on-disk location for Ho et al. ``.npy`` archives."""
    return DEFAULT_DATA_DIR


def _missing_files(data_dir: Path, filenames: Sequence[str] | None = None) -> list[str]:
    targets = filenames if filenames is not None else REQUIRED_FILES
    return [name for name in targets if not (data_dir / name).exists()]


def ensure_bacteria_dataset(data_dir: Path | None = None, force_download: bool = False) -> Path:
    """
    Verify that required Ho et al. files exist locally, downloading if necessary.

    RamanSPy does not bundle the bacteria corpus; authors distribute it via
    Dropbox. This helper retrieves the shared folder as a ZIP archive and
    extracts the ``.npy`` tensors expected by :func:`ramanspy.datasets.bacteria`.

    Parameters
    ----------
    data_dir : Path, optional
        Target directory for extracted arrays. Defaults to ``data/bacteria/``.
    force_download : bool, default=False
        Re-download even when all required files are already present.

    Returns
    -------
    Path
        Directory containing the extracted dataset files.

    Raises
    ------
    RuntimeError
        If automatic download or extraction fails.
    """
    target = Path(data_dir) if data_dir is not None else get_default_data_dir()
    target.mkdir(parents=True, exist_ok=True)

    missing = _missing_files(target)
    if not missing and not force_download:
        logger.info("Ho et al. bacteria dataset found at %s", target)
        return target

    zip_path = target / "bacteria_data.zip"
    logger.warning(
        "Missing bacteria dataset files (%s). Attempting download from Ho et al. Dropbox mirror.",
        ", ".join(missing) if missing else "force_download=True",
    )

    try:
        logger.info("Downloading archive (~600 MB). This may take several minutes...")
        urllib.request.urlretrieve(DROPBOX_DATA_URL, zip_path)
        logger.info("Download complete (%0.1f MB). Extracting...", zip_path.stat().st_size / 1e6)

        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(target)

        still_missing = _missing_files(target)
        if still_missing:
            raise RuntimeError(
                f"Download succeeded but required files remain missing: {still_missing}"
            )

        logger.info("Dataset ready at %s", target)
        return target

    except Exception as exc:
        manual = (
            f"\nAutomatic download failed: {exc}\n"
            "Manual setup:\n"
            f"  1. Download: {DROPBOX_DATA_URL}\n"
            f"  2. Extract all .npy files into: {target.resolve()}\n"
            f"  3. Required files: {', '.join(REQUIRED_FILES)}"
        )
        logger.error(manual)
        raise RuntimeError(manual) from exc


def load_bacteria_labels() -> BacteriaMetadata:
    """
    Load species and antibiotic metadata for the 30 reference isolates.

    Returns
    -------
    BacteriaMetadata
        Species names (e.g. ``E. coli 1``, ``MRSA 2``) and associated antibiotics.
    """
    species_names, antibiotic_names = rp.datasets.bacteria("labels")
    return BacteriaMetadata(
        species_names=list(species_names),
        antibiotic_names=list(antibiotic_names),
    )


def load_clinical_datasets(
    data_dir: Path | None = None,
    auto_download: bool = True,
    max_samples: int | None = None,
) -> dict[str, BacteriaDataset]:
    """
    Load both Ho et al. clinical acquisition splits (2018 and 2019).

    Clinical spectra originate from patient isolates spanning five species
    (labels 0, 2, 3, 5, 6 in the reference taxonomy). These partitions
    evaluate model generalisation beyond the reference-strain training corpus.

    Returns
    -------
    dict
        Keys ``clinical2018`` and ``clinical2019`` mapping to :class:`BacteriaDataset`.
    """
    return {
        split: load_bacteria_split(
            split,
            data_dir=data_dir,
            auto_download=auto_download,
            max_samples=max_samples,
        )
        for split in CLINICAL_SPLITS
    }


def load_bacteria_split(
    split: DatasetSplit = "train",
    data_dir: Path | None = None,
    auto_download: bool = True,
    max_samples: int | None = None,
    random_state: int = 42,
) -> BacteriaDataset:
    """
    Load a Ho et al. bacteria split via RamanSPy.

    Parameters
    ----------
    split : {'train', 'test', 'val', 'clinical2018', 'clinical2019'}, default='train'
        Which published partition to load. ``train`` holds 60k reference spectra;
        ``test`` and ``val`` each hold 3k spectra (100 per isolate).
        ``clinical2018`` / ``clinical2019`` hold patient-isolate spectra across
        five species (see :data:`CLINICAL_SPECIES_LABELS`).
    data_dir : Path, optional
        Folder containing ``X_*.npy`` arrays. Defaults to ``data/bacteria/``.
    auto_download : bool, default=True
        Attempt Dropbox download when files are absent.
    max_samples : int, optional
        Optionally subsample spectra (stratified by label) for faster prototyping.
    random_state : int, default=42
        RNG seed used when ``max_samples`` is set.

    Returns
    -------
    BacteriaDataset
        Raw spectra, labels, and wavenumber axis ready for preprocessing.
    """
    folder = Path(data_dir) if data_dir is not None else get_default_data_dir()

    if auto_download and _missing_files(folder):
        ensure_bacteria_dataset(folder)

    try:
        container, labels = rp.datasets.bacteria(split, folder=str(folder))
    except FileNotFoundError as exc:
        message = (
            f"Could not load bacteria split '{split}' from {folder}. "
            f"Run ensure_bacteria_dataset() or download manually. Details: {exc}"
        )
        logger.error(message)
        raise FileNotFoundError(message) from exc
    except Exception as exc:
        message = f"Unexpected error loading bacteria split '{split}': {exc}"
        logger.exception(message)
        raise RuntimeError(message) from exc

    spectral_data = np.asarray(container.spectral_data, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    wavenumbers = np.asarray(container.spectral_axis, dtype=np.float64)

    if max_samples is not None and max_samples < spectral_data.shape[0]:
        spectral_data, labels = _stratified_subsample(
            spectral_data, labels, max_samples, random_state
        )

    logger.info(
        "Loaded bacteria '%s': %d spectra x %d bands (%.0f–%.0f cm⁻¹)",
        split,
        spectral_data.shape[0],
        spectral_data.shape[1],
        wavenumbers.min(),
        wavenumbers.max(),
    )

    return BacteriaDataset(
        spectral_data=spectral_data,
        labels=labels,
        wavenumbers=wavenumbers,
        split=split,
    )


def load_train_test_datasets(
    data_dir: Path | None = None,
    train_max_samples: int | None = None,
    auto_download: bool = True,
) -> tuple[BacteriaDataset, BacteriaDataset, BacteriaMetadata]:
    """
    Convenience loader returning train/test tensors and label metadata.

    Parameters
    ----------
    data_dir : Path, optional
        Root folder for ``.npy`` files.
    train_max_samples : int, optional
        Cap training spectra (stratified) to accelerate model fitting.
    auto_download : bool, default=True
        Download dataset automatically when missing.

    Returns
    -------
    train, test, metadata : tuple
        Training set, held-out test set, and species/antibiotic names.
    """
    train = load_bacteria_split(
        "train",
        data_dir=data_dir,
        auto_download=auto_download,
        max_samples=train_max_samples,
    )
    test = load_bacteria_split("test", data_dir=data_dir, auto_download=False)
    metadata = load_bacteria_labels()
    return train, test, metadata


def species_name_for_label(label_index: int, metadata: BacteriaMetadata) -> str:
    """Map a zero-based class index to its pathogen species name."""
    if label_index < 0 or label_index >= len(metadata.species_names):
        raise IndexError(f"Label index {label_index} outside 0–{len(metadata.species_names) - 1}")
    return metadata.species_names[label_index]


def _stratified_subsample(
    spectral_data: np.ndarray,
    labels: np.ndarray,
    max_samples: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a balanced subset preserving all classes present in ``labels``."""
    rng = np.random.default_rng(random_state)
    classes = np.unique(labels)
    per_class = max(1, max_samples // len(classes))

    selected: list[int] = []
    for class_id in classes:
        class_indices = np.flatnonzero(labels == class_id)
        pick = min(per_class, class_indices.size)
        chosen = rng.choice(class_indices, size=pick, replace=False)
        selected.extend(chosen.tolist())

    selected_array = np.array(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected_array)
    return spectral_data[selected_array], labels[selected_array]


def summarize_dataset(dataset: BacteriaDataset, metadata: BacteriaMetadata) -> str:
    """Return a human-readable summary string for logging or UI display."""
    unique, counts = np.unique(dataset.labels, return_counts=True)
    species_list = ", ".join(species_name_for_label(int(label), metadata) for label in unique)
    lines = [
        f"Split: {dataset.split}",
        f"Samples: {dataset.n_samples:,} | Bands: {dataset.n_bands}",
        f"Wavenumber range: {dataset.wavenumbers.min():.1f}–{dataset.wavenumbers.max():.1f} cm⁻¹",
        f"Classes represented: {len(unique)} / {len(metadata.species_names)}",
        f"Median spectra per class: {int(np.median(counts))}",
        f"Species: {species_list}",
    ]
    return "\n".join(lines)
