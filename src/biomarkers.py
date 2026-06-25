"""
Curated Raman biomarker database for interpretable pathogen fingerprinting.

Each entry maps a wavenumber window to a molecular assignment and biological
context, enabling peak-level explanations linked to published band assignments.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BiomarkerBand:
    """A literature-backed Raman biomarker region."""

    name: str
    wavenumber_cm: float
    tolerance_cm: float
    molecule_class: str
    biological_role: str
    reference: str


# Canonical fingerprint-region assignments (cm⁻¹).
BIOMARKER_DATABASE: tuple[BiomarkerBand, ...] = (
    BiomarkerBand(
        "Nucleic acids (ring breathing)",
        782.0,
        15.0,
        "DNA/RNA",
        "Nucleic acid backbone vibrations; enriched in bacteria with high DNA/RNA content.",
        "Maquelin et al., J. Microbiol. Methods 2002",
    ),
    BiomarkerBand(
        "Phenylalanine",
        1003.0,
        12.0,
        "Amino acid",
        "Conserved aromatic ring breathing mode in proteins; ubiquitous bacterial marker.",
        "De Gelder et al., Vib. Spectrosc. 2007",
    ),
    BiomarkerBand(
        "Carbohydrates / C-O stretch",
        1120.0,
        20.0,
        "Polysaccharide",
        "Cell-wall carbohydrate and phosphodiester contributions.",
        "Schie et al., Analyst 2014",
    ),
    BiomarkerBand(
        "Nucleic acids (PO₂⁻ symmetric stretch)",
        1095.0,
        18.0,
        "DNA/RNA",
        "Phosphate backbone mode; discriminates nucleic-acid-rich spectra.",
        "Jarvis & Goodacre, Anal. Chem. 2004",
    ),
    BiomarkerBand(
        "Lipids / CH₂ deformation",
        1450.0,
        20.0,
        "Lipid",
        "Fatty-acid chain vibrations from membrane lipids.",
        "Huang et al., Anal. Bioanal. Chem. 2004",
    ),
    BiomarkerBand(
        "Amide II (protein)",
        1550.0,
        25.0,
        "Protein",
        "N-H bending and C-N stretching in peptide bonds.",
        "Ryzhikova et al., Sci. Rep. 2019",
    ),
    BiomarkerBand(
        "Amide I (α-helix / protein)",
        1655.0,
        25.0,
        "Protein",
        "C=O stretching in proteins; sensitive to secondary structure.",
        "Bergholt et al., Chem. Soc. Rev. 2019",
    ),
    BiomarkerBand(
        "Carotenoids / pigments",
        1520.0,
        30.0,
        "Pigment",
        "Optional pigment bands in some bacterial species.",
        "Parab & Tewari, J. Biophotonics 2011",
    ),
)


def match_peaks_to_biomarkers(
    peak_wavenumbers: list[float] | tuple[float, ...],
    tolerance_scale: float = 1.0,
) -> list[dict]:
    """
    Assign detected peaks to the nearest curated biomarker entries.

    Parameters
    ----------
    peak_wavenumbers : sequence of float
        Detected peak positions in cm⁻¹.
    tolerance_scale : float
        Multiplier on each band's tolerance window (looser matching when > 1).

    Returns
    -------
    list of dict
        Match records with biomarker metadata and wavenumber delta.
    """
    matches: list[dict] = []
    for peak in peak_wavenumbers:
        best: BiomarkerBand | None = None
        best_delta = float("inf")
        for band in BIOMARKER_DATABASE:
            delta = abs(peak - band.wavenumber_cm)
            limit = band.tolerance_cm * tolerance_scale
            if delta <= limit and delta < best_delta:
                best = band
                best_delta = delta
        if best is not None:
            matches.append(
                {
                    "detected_cm": float(peak),
                    "biomarker": best.name,
                    "reference_cm": best.wavenumber_cm,
                    "delta_cm": float(best_delta),
                    "molecule_class": best.molecule_class,
                    "biological_role": best.biological_role,
                    "reference": best.reference,
                }
            )
        else:
            matches.append(
                {
                    "detected_cm": float(peak),
                    "biomarker": "Unassigned",
                    "reference_cm": None,
                    "delta_cm": None,
                    "molecule_class": "—",
                    "biological_role": "No curated match within tolerance.",
                    "reference": "—",
                }
            )
    return matches
