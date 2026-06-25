# Biomedical Spectral Fingerprint Engine

Production-ready Raman pathogen identification with **explainability, antibiotic prediction, uncertainty gating, clinical fine-tuning, open benchmarking, and mathematical simulations**.

## What makes this different

| Capability | Module |
|------------|--------|
| Peak-level molecular explanations | `src/explainability.py` + `src/biomarkers.py` |
| Antibiotic class prediction | `src/antibiotics.py` |
| Report vs. escalate-to-culture gating | `src/uncertainty.py` |
| Full diagnostic workflow | `src/diagnostics.py` |
| Clinical fine-tuning (2018→2019) | `src/clinical_finetune.py` |
| Open benchmark + leaderboard | `src/benchmark.py` |
| Synthetic spectra & Monte Carlo | `src/simulation.py` |

## Project layout

```
├── app.py                     # 7-page Streamlit dashboard
├── scripts/
│   ├── train_model.py
│   ├── benchmark.py           # Full open benchmark
│   ├── finetune_clinical.py   # Clinical adaptation
│   └── simulate.py            # Export simulation plots
├── src/
│   ├── data_loader.py
│   ├── processing.py
│   ├── model.py
│   ├── visualization.py
│   ├── biomarkers.py
│   ├── explainability.py
│   ├── uncertainty.py
│   ├── antibiotics.py
│   ├── clinical_finetune.py
│   ├── benchmark.py
│   ├── simulation.py
│   └── diagnostics.py
└── benchmarks/leaderboard.jsonl
```

## Water quality mode (public data)

Classify **mineral water brands** or **hardness titration stages** using open SERS Raman data:

- **Source:** Duong et al. (2022), Zenodo [6980619](https://zenodo.org/records/6980619) (CC-BY 4.0)
- **Samples:** Evian, Volvic, Contrex (432 spectra, auto-download ~5 MB)
- **CLI:** `python scripts/train_water.py`
- **Dashboard:** Select **Water quality** in the sidebar domain switch

```bash
python scripts/train_water.py --task brand
streamlit run app.py   # → sidebar → Water quality
```

```bash
pip install -r requirements.txt

# Train + CV + clinical + antibiotic + PCA
python scripts/train_model.py --train-samples 6000 --cross-validate --evaluate-clinical

# Clinical fine-tune (reference model ~3% → fine-tuned ~80% on patient data)
python scripts/finetune_clinical.py

# Open benchmark
python scripts/benchmark.py --train-samples 3000

# Mathematical simulations
python scripts/simulate.py

# Dashboard (7 pages)
streamlit run app.py
```

## Dashboard pages

1. **Dashboard** — Full diagnostic: species + antibiotic + action gate
2. **Explain & Decide** — Biomarker peaks, band drivers, narrative
3. **Antibiotics** — ML antibiotic prediction + lookup table
4. **Clinical Adapt** — Fine-tune vs. reference comparison
5. **Analytics** — CV, PCA, reference test metrics
6. **Simulations** — Synthetic spectra, Monte Carlo SNR, SG sweep
7. **Benchmark** — Run protocol + leaderboard

## Reference

Ho, C.S. et al. *Nat Commun* 10, 4927 (2019). Data via [RamanSPy](https://ramanspy.readthedocs.io/).
