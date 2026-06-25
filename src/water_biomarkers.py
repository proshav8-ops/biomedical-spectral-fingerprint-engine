"""
Water-quality Raman biomarker regions for interpretable spectral reports.

Assignments focus on mineral content, hardness titration indicators, and
common aqueous vibrational modes relevant to drinking-water monitoring.
"""

from __future__ import annotations

from src.biomarkers import BiomarkerBand, match_peaks_to_biomarkers

WATER_BIOMARKER_DATABASE: tuple[BiomarkerBand, ...] = (
    BiomarkerBand(
        "O-H bending / water matrix",
        1640.0,
        40.0,
        "Water",
        "Broad water and hydrogen-bonding envelope in aqueous SERS matrices.",
        "Duong et al., Zenodo 6980619",
    ),
    BiomarkerBand(
        "Carbonate / CO₃²⁻",
        1065.0,
        25.0,
        "Mineral",
        "Carbonate symmetric stretch — elevated in hard mineral waters (e.g. Contrex).",
        "Edwards et al., TrAC 2019",
    ),
    BiomarkerBand(
        "Sulfate SO₄²⁻",
        980.0,
        20.0,
        "Mineral",
        "Sulfate vibration; varies with mineral composition of bottled waters.",
        "Burikov et al., J. Raman Spectrosc. 2014",
    ),
    BiomarkerBand(
        "Aromatic C=C (EBT indicator)",
        1590.0,
        30.0,
        "Titration indicator",
        "Eriochrome Black T dye signal used in complexometric hardness titration.",
        "Duong et al., Zenodo 6980619",
    ),
    BiomarkerBand(
        "Nitrate NO₃⁻",
        1045.0,
        20.0,
        "Pollutant",
        "Nitrate band — relevant for agricultural runoff monitoring.",
        "Gonçalves et al., Water Res. 2016",
    ),
    BiomarkerBand(
        "Adenine ring breathing",
        732.0,
        15.0,
        "Analyte",
        "Adenine nucleobase mode in aqueous SERS analyte detection.",
        "Fornasaro et al., Anal. Chem. 2020",
    ),
)


def match_water_peaks(peak_wavenumbers: list[float] | tuple[float, ...]) -> list[dict]:
    """Match peaks against water-quality biomarker database."""
    combined = WATER_BIOMARKER_DATABASE
    matches: list[dict] = []
    for peak in peak_wavenumbers:
        best = None
        best_delta = float("inf")
        for band in combined:
            delta = abs(peak - band.wavenumber_cm)
            if delta <= band.tolerance_cm and delta < best_delta:
                best = band
                best_delta = delta
        if best:
            matches.append(
                {
                    "detected_cm": float(peak),
                    "biomarker": best.name,
                    "molecule_class": best.molecule_class,
                    "biological_role": best.biological_role,
                    "reference": best.reference,
                }
            )
        else:
            generic = match_peaks_to_biomarkers([peak])
            matches.append(generic[0] if generic else {"detected_cm": peak, "biomarker": "Unassigned"})
    return matches
