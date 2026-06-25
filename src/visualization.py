"""
Spectral dimensionality reduction and visualization utilities.

PCA projects high-dimensional Raman fingerprint vectors into interpretable
2D/3D latent spaces, revealing strain-level separation and major sources of
spectral variance (e.g. protein vs. nucleic-acid dominated axes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data_loader import BacteriaDataset, BacteriaMetadata, species_name_for_label


@dataclass
class PCAResult:
    """Container for PCA coordinates and variance statistics."""

    coordinates: np.ndarray
    labels: np.ndarray
    species_names: list[str]
    explained_variance_ratio: np.ndarray
    explained_variance_cumulative: np.ndarray
    loadings: np.ndarray
    wavenumbers: np.ndarray
    n_components: int
    dataframe: pd.DataFrame


def compute_pca_embedding(
    dataset: BacteriaDataset,
    metadata: BacteriaMetadata,
    features: np.ndarray | None = None,
    n_components: int = 3,
    max_points: int | None = 3000,
    random_state: int = 42,
) -> PCAResult:
    """
    Fit PCA on processed spectral features and return embedding coordinates.

    Features are standardized before decomposition so principal axes reflect
    covariance structure rather than absolute band intensity scale.

    Parameters
    ----------
    dataset : BacteriaDataset
        Source dataset (used for labels, wavenumbers, and optional subsampling).
    metadata : BacteriaMetadata
        Species name mapping for plotting.
    features : array, shape (N, B), optional
        Preprocessed feature matrix. Computed externally when ``None``.
    n_components : int, default=3
        Number of principal components to retain.
    max_points : int, optional
        Stratified subsample cap for interactive plotting performance.
    random_state : int, default=42
        RNG seed for subsampling.

    Returns
    -------
    PCAResult
        PCA coordinates, loadings, and Plotly-ready dataframe.
    """
    if features is None:
        raise ValueError("features matrix is required (preprocessed spectra).")

    labels = dataset.labels
    if max_points is not None and features.shape[0] > max_points:
        indices = _stratified_indices(labels, max_points, random_state)
        features = features[indices]
        labels = labels[indices]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    n_components = min(n_components, scaled.shape[0], scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=random_state)
    coordinates = pca.fit_transform(scaled)

    species = [species_name_for_label(int(label), metadata) for label in labels]
    columns = {f"PC{i + 1}": coordinates[:, i] for i in range(n_components)}
    columns["label_index"] = labels
    columns["species"] = species
    dataframe = pd.DataFrame(columns)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    return PCAResult(
        coordinates=coordinates,
        labels=labels,
        species_names=species,
        explained_variance_ratio=explained,
        explained_variance_cumulative=cumulative,
        loadings=pca.components_,
        wavenumbers=dataset.wavenumbers,
        n_components=n_components,
        dataframe=dataframe,
    )


def plot_pca_scatter(
    pca_result: PCAResult,
    x_component: int = 1,
    y_component: int = 2,
    color_by: str = "species",
) -> go.Figure:
    """
    Build an interactive 2D PCA scatter coloured by pathogen species.

    Parameters
    ----------
    pca_result : PCAResult
        Output from :func:`compute_pca_embedding`.
    x_component, y_component : int
        1-based principal component indices for axes.
    color_by : str
        Column in ``pca_result.dataframe`` used for colour encoding.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    x_col = f"PC{x_component}"
    y_col = f"PC{y_component}"
    variance = pca_result.explained_variance_ratio

    fig = px.scatter(
        pca_result.dataframe,
        x=x_col,
        y=y_col,
        color=color_by,
        hover_data=["label_index", "species"],
        title="PCA of Processed Raman Fingerprints",
        labels={
            x_col: f"PC{x_component} ({variance[x_component - 1]:.1%} variance)",
            y_col: f"PC{y_component} ({variance[y_component - 1]:.1%} variance)",
        },
        template="plotly_white",
        height=620,
    )
    fig.update_traces(marker=dict(size=7, opacity=0.72, line=dict(width=0.5, color="white")))
    fig.update_layout(margin=dict(l=40, r=20, t=60, b=40), legend=dict(title="Species"))
    return fig


def plot_pca_variance(pca_result: PCAResult) -> go.Figure:
    """Bar chart of per-component explained variance with cumulative overlay."""
    components = [f"PC{i + 1}" for i in range(pca_result.n_components)]
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=components,
            y=pca_result.explained_variance_ratio,
            name="Explained variance",
            marker_color="#636EFA",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=components,
            y=pca_result.explained_variance_cumulative,
            name="Cumulative variance",
            mode="lines+markers",
            line=dict(color="#EF553B", width=2),
        ),
        secondary_y=True,
    )

    fig.update_yaxes(title_text="Fraction of variance", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative variance", range=[0, 1.05], secondary_y=True)
    fig.update_layout(
        title="PCA Explained Variance Spectrum",
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_pca_loadings(
    pca_result: PCAResult,
    component: int = 1,
    top_n: int = 5,
) -> go.Figure:
    """
    Plot Raman loading vector for a principal component across wavenumbers.

    Highlights the vibrational bands that drive separation along the chosen PC.
    """
    index = component - 1
    loading = pca_result.loadings[index]
    wavenumbers = pca_result.wavenumbers

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wavenumbers,
            y=loading,
            mode="lines",
            name=f"PC{component} loading",
            line=dict(color="#00CC96", width=1.5),
        )
    )

    peak_indices = np.argsort(np.abs(loading))[-top_n:]
    fig.add_trace(
        go.Scatter(
            x=wavenumbers[peak_indices],
            y=loading[peak_indices],
            mode="markers+text",
            name="Dominant bands",
            marker=dict(color="#AB63FA", size=9),
            text=[f"{wavenumbers[i]:.0f}" for i in peak_indices],
            textposition="top center",
        )
    )

    fig.update_layout(
        title=f"PC{component} Spectral Loadings ({pca_result.explained_variance_ratio[index]:.1%} variance)",
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title="Loading weight",
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def _stratified_indices(labels: np.ndarray, max_points: int, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    classes = np.unique(labels)
    per_class = max(1, max_points // len(classes))
    selected: list[int] = []
    for class_id in classes:
        class_indices = np.flatnonzero(labels == class_id)
        pick = min(per_class, class_indices.size)
        selected.extend(rng.choice(class_indices, size=pick, replace=False).tolist())
    selected_array = np.array(selected[:max_points], dtype=np.int64)
    rng.shuffle(selected_array)
    return selected_array
