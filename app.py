"""
Streamlit dashboard — Biomedical Spectral Fingerprint Engine (full edition).

Pages: Dashboard, Explain & Decide, Antibiotics, Clinical Adapt, Analytics,
Simulations, Open Benchmark.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.antibiotics import predict_antibiotic, species_to_antibiotic_map, train_antibiotic_classifier
from src.benchmark import append_to_leaderboard, load_leaderboard, run_full_benchmark
from src.clinical_finetune import compare_reference_vs_finetuned, finetune_clinical_model
from src.data_loader import (
    CLINICAL_SPECIES_LABELS,
    load_clinical_datasets,
    load_train_test_datasets,
    species_name_for_label,
    summarize_dataset,
)
from src.diagnostics import run_full_diagnostic
from src.explainability import batch_permutation_importance, explain_spectrum
from src.model import (
    ModelConfig,
    cross_validate_model,
    evaluate_clinical_splits,
    evaluate_model,
    prepare_features,
    save_model,
    train_model,
)
from src.processing import BIOMARKER_REGIONS, ProcessingConfig, process_spectrum
from src.simulation import (
    generate_synthetic_spectrum,
    monte_carlo_noise_study,
    savgol_parameter_sweep,
    simulate_preprocessing_recovery,
)
from src.uncertainty import make_diagnostic_decision
from src.visualization import compute_pca_embedding, plot_pca_loadings, plot_pca_scatter, plot_pca_variance
from src.water_biomarkers import WATER_BIOMARKER_DATABASE, match_water_peaks
from src.water_loader import load_mineral_water_hardness, summarize_water_dataset
from src.water_model import evaluate_water_model, predict_water_sample, train_water_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "spectral_fingerprint_engine.joblib"

st.set_page_config(page_title="Spectral Fingerprint Engine", page_icon="🧬", layout="wide")


def _spectrum_figure(processed, wavenumbers, title=""):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Raw + baseline", "Corrected fingerprint"))
    fig.add_trace(go.Scatter(x=wavenumbers, y=processed.raw, name="Raw"), row=1, col=1)
    fig.add_trace(go.Scatter(x=wavenumbers, y=processed.baseline, name="Baseline", line=dict(dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=wavenumbers, y=processed.normalized, name="Fingerprint", line=dict(color="#00CC96")), row=2, col=1)
    if processed.peak_wavenumbers.size:
        fig.add_trace(go.Scatter(x=processed.peak_wavenumbers, y=processed.peak_heights,
                                 mode="markers", name="Peaks", marker=dict(color="#AB63FA")), row=2, col=1)
    for name, (lo, hi) in BIOMARKER_REGIONS.items():
        fig.add_vrect(x0=lo, x1=hi, fillcolor="rgba(255,193,7,0.1)", line_width=0, row=2, col=1)
    fig.update_layout(height=700, template="plotly_white", title=title)
    return fig


@st.cache_resource(show_spinner="Training full diagnostic engine...")
def bootstrap_engine(train_max, classifier, n_estimators, cv_folds, cv_samples, run_clinical):
    train, test, metadata = load_train_test_datasets(train_max_samples=train_max)
    cfg = ProcessingConfig()
    mcfg = ModelConfig(classifier=classifier, n_estimators=n_estimators, processing=cfg)

    cv_result = cross_validate_model(train, mcfg, n_folds=cv_folds, max_samples=min(cv_samples, train.n_samples))
    pipeline = train_model(train, mcfg)
    evaluation = evaluate_model(pipeline, test, metadata, cfg)

    ab_pipeline, ab_encoder = train_antibiotic_classifier(train, metadata, cfg, mcfg)
    clinical_bundle = None
    if run_clinical:
        clinical_bundle = evaluate_clinical_splits(
            pipeline, load_clinical_datasets(auto_download=False), metadata, cfg
        )

    finetune = finetune_clinical_model(processing_config=cfg, n_estimators=n_estimators,
                                       train_max_samples=min(2000, train_max))
    comparison = compare_reference_vs_finetuned(pipeline, finetune.pipeline, metadata, cfg)

    train_features = prepare_features(train, cfg)
    pca_result = compute_pca_embedding(train, metadata, features=train_features, n_components=3,
                                         max_points=min(3000, train.n_samples))
    band_importance = batch_permutation_importance(pipeline, train_features, train.labels, train.wavenumbers)

    save_model(pipeline, MODEL_PATH, processing_config=cfg, model_config=mcfg,
               antibiotic_pipeline=ab_pipeline, antibiotic_encoder=ab_encoder,
               clinical_pipeline=finetune.pipeline)

    return dict(
        pipeline=pipeline, ab_pipeline=ab_pipeline, ab_encoder=ab_encoder,
        clinical_pipeline=finetune.pipeline, finetune=finetune, comparison=comparison,
        processing_config=cfg, model_config=mcfg, train=train, test=test,
        metadata=metadata, evaluation=evaluation, cv_result=cv_result,
        clinical_bundle=clinical_bundle, pca_result=pca_result, band_importance=band_importance,
    )


@st.cache_resource(show_spinner="Loading public water-quality Raman data...")
def bootstrap_water_engine(task: str):
    train, test = load_mineral_water_hardness(task=task)
    cfg = ProcessingConfig()
    pipeline = train_water_model(train, processing_config=cfg)
    evaluation = evaluate_water_model(pipeline, test, cfg)

    class _Meta:
        species_names = test.class_names

    from src.water_model import _dataset_adapter

    train_features = prepare_features(_dataset_adapter(train), cfg)
    pca_result = compute_pca_embedding(
        _dataset_adapter(train),
        _Meta(),
        features=train_features,
        n_components=3,
        max_points=train.n_samples,
    )

    return dict(
        pipeline=pipeline,
        train=train,
        test=test,
        processing_config=cfg,
        evaluation=evaluation,
        pca_result=pca_result,
        task=task,
    )


def page_water_dashboard(engine):
    test = engine["test"]
    st.header("Water Quality Dashboard")
    st.caption(
        "Public data: Duong et al. (2022) — SERS Raman titrations of Evian, Volvic, Contrex "
        "[Zenodo 6980619](https://zenodo.org/records/6980619) (CC-BY 4.0)."
    )
    col_a, col_b = st.columns([1, 2])
    with col_a:
        idx = st.number_input("Sample index", 0, test.n_samples - 1, 0, key="wq_idx")
        raw = test.spectral_data[idx]
        true_name = test.class_names[int(test.labels[idx])]
        pred, conf, probs = predict_water_sample(
            engine["pipeline"], raw, test.wavenumbers, test.class_names, engine["processing_config"]
        )
        decision = make_diagnostic_decision(test.class_names, np.array(list(probs.values())))
        st.metric("Predicted water", pred)
        st.metric("Confidence", f"{conf:.1%}")
        st.metric("True label", true_name)
        st.markdown(f"**Action:** {decision.action_label}")
        st.caption(decision.reason)
    with col_b:
        processed = process_spectrum(raw, test.wavenumbers, engine["processing_config"])
        st.plotly_chart(_spectrum_figure(processed, test.wavenumbers, pred), use_container_width=True)


def page_water_explain(engine):
    st.header("Water Peak Explanation")
    test = engine["test"]
    idx = st.slider("Sample", 0, test.n_samples - 1, 0, key="wq_explain")
    raw = test.spectral_data[idx]
    processed = process_spectrum(raw, test.wavenumbers, engine["processing_config"])
    matches = match_water_peaks(processed.peak_wavenumbers.tolist())
    st.dataframe(pd.DataFrame(matches), hide_index=True, use_container_width=True)
    st.subheader("Water biomarker reference bands")
    st.dataframe(
        pd.DataFrame(
            [{"band": b.name, "cm-1": b.wavenumber_cm, "class": b.molecule_class, "role": b.biological_role}
             for b in WATER_BIOMARKER_DATABASE]
        ),
        hide_index=True,
        use_container_width=True,
    )


def page_water_analytics(engine):
    st.header("Water Quality Analytics")
    ev = engine["evaluation"]
    c1, c2 = st.columns(2)
    c1.metric("Test accuracy", f"{ev.accuracy:.1%}")
    c2.metric("Macro F1", f"{ev.f1_macro:.1%}")
    st.dataframe(ev.report_dataframe, hide_index=True, use_container_width=True)
    st.text(summarize_water_dataset(engine["train"]))
    st.text(summarize_water_dataset(engine["test"]))
    st.plotly_chart(plot_pca_scatter(engine["pca_result"]), use_container_width=True)


def run_water_app():
    st.sidebar.title("Water Quality Mode")
    task = st.sidebar.selectbox(
        "Classification task",
        ["brand", "hardness_titration"],
        format_func=lambda x: "Water brand (Evian/Volvic/Contrex)" if x == "brand" else "Hardness titration stage",
    )
    page = st.sidebar.radio("Navigate", ["Dashboard", "Explain", "Analytics"])
    key = f"water_{task}"
    if st.session_state.get("water_key") != key:
        bootstrap_water_engine.clear()
        st.session_state.water_engine = bootstrap_water_engine(task)
        st.session_state.water_key = key
    engine = st.session_state.water_engine
    pages = {
        "Dashboard": page_water_dashboard,
        "Explain": page_water_explain,
        "Analytics": page_water_analytics,
    }
    pages[page](engine)


def page_dashboard(engine):
    test, metadata = engine["test"], engine["metadata"]
    st.header("Interactive Diagnostic Dashboard")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        idx = st.number_input("Test index", 0, test.n_samples - 1, 0)
        if st.button("Random sample"):
            st.session_state.dash_idx = int(np.random.default_rng().integers(0, test.n_samples))
            idx = st.session_state.dash_idx
        raw = test.spectral_data[idx]
        true_label = int(test.labels[idx])
        true_species = species_name_for_label(true_label, metadata)

        report = run_full_diagnostic(
            engine["pipeline"], engine["ab_pipeline"], engine["ab_encoder"],
            raw, test.wavenumbers, metadata, engine["processing_config"],
        )
        action_color = "green" if report.decision.action == "report" else "orange"
        st.metric("Pathogen", report.species)
        st.metric("Confidence", f"{report.species_confidence:.1%}")
        st.metric("Antibiotic", report.antibiotic)
        st.markdown(f"**Action:** :{action_color}[{report.decision.action_label}]")
        st.caption(report.decision.reason)
        st.text(f"True: {true_species}")

    with col_b:
        processed = process_spectrum(raw, test.wavenumbers, engine["processing_config"])
        st.plotly_chart(_spectrum_figure(processed, test.wavenumbers, report.species), use_container_width=True)


def page_explain(engine):
    st.header("Explain & Decide — Molecular Reasoning")
    test, metadata = engine["test"], engine["metadata"]
    idx = st.slider("Spectrum", 0, test.n_samples - 1, 0)
    raw = test.spectral_data[idx]
    probs = engine["pipeline"].predict_proba(
        process_spectrum(raw, test.wavenumbers, engine["processing_config"]).normalized.reshape(1, -1)
    )[0]
    label = int(np.argmax(probs))
    conf = float(probs[label])
    explanation = explain_spectrum(engine["pipeline"], raw, test.wavenumbers, metadata, label, conf,
                                   engine["processing_config"])
    decision = make_diagnostic_decision(metadata.species_names, probs)

    st.code(explanation.narrative)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Peak → Biomarker Matches")
        st.dataframe(explanation.peak_matches, hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Band Drivers")
        st.dataframe(explanation.top_wavenumber_drivers, hide_index=True, use_container_width=True)
    st.subheader("Global Band Importance (cohort)")
    st.dataframe(engine["band_importance"], hide_index=True, use_container_width=True)
    st.info(f"Decision: **{decision.action_label}** — {decision.reason}")


def page_antibiotics(engine):
    st.header("Antibiotic Class Prediction")
    st.caption("Direct spectrum → antibiotic ML, cross-checked against species lookup table.")
    test, metadata = engine["test"], engine["metadata"]
    lookup = species_to_antibiotic_map(metadata)
    st.dataframe(pd.DataFrame(list(lookup.items()), columns=["Species", "Reference antibiotic"]),
                 hide_index=True, use_container_width=True, height=300)
    idx = st.slider("Test spectrum", 0, test.n_samples - 1, 0, key="ab_idx")
    raw = test.spectral_data[idx]
    species_pred = species_name_for_label(int(engine["pipeline"].predict(
        process_spectrum(raw, test.wavenumbers, engine["processing_config"]).normalized.reshape(1, -1)
    )[0]), metadata)
    ab = predict_antibiotic(engine["ab_pipeline"], engine["ab_encoder"], raw, test.wavenumbers,
                            metadata, species_pred, engine["processing_config"])
    c1, c2, c3 = st.columns(3)
    c1.metric("ML antibiotic", ab.predicted_antibiotic)
    c2.metric("ML confidence", f"{ab.confidence:.1%}")
    c3.metric("Lookup (from species)", ab.from_species_lookup or "—")
    probs = sorted(ab.all_probabilities.items(), key=lambda x: x[1], reverse=True)
    fig = px.bar(pd.DataFrame(probs, columns=["Antibiotic", "Probability"]), x="Antibiotic", y="Probability",
                 title="Antibiotic probabilities", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


def page_clinical(engine):
    st.header("Clinical Domain Adaptation")
    ft = engine["finetune"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fine-tune train", f"{ft.train_split} ({ft.train_samples:,})")
    c2.metric("Fine-tune test accuracy", f"{ft.accuracy:.1%}")
    c3.metric("Macro F1", f"{ft.f1_macro:.1%}")
    st.subheader("Reference vs. Fine-tuned on clinical2019")
    st.dataframe(engine["comparison"].style.format({"accuracy": "{:.1%}"}), hide_index=True, use_container_width=True)
    st.dataframe(ft.report_dataframe, hide_index=True, use_container_width=True)
    if engine.get("clinical_bundle"):
        st.subheader("Reference model on clinical splits (no fine-tune)")
        st.dataframe(engine["clinical_bundle"].summary_dataframe.style.format(
            {"accuracy": "{:.1%}", "f1_macro": "{:.1%}"}), hide_index=True, use_container_width=True)


def page_analytics(engine):
    st.header("Analytics — CV, PCA, Reference Test")
    tab_cv, tab_pca, tab_test = st.tabs(["Cross-Validation", "PCA", "Reference Test"])
    with tab_cv:
        cv = engine["cv_result"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CV Accuracy", f"{cv.accuracy_mean:.1%}", f"± {cv.accuracy_std:.1%}")
        c2.metric("CV F1", f"{cv.f1_macro_mean:.1%}")
        st.dataframe(cv.fold_dataframe.style.format({"accuracy": "{:.1%}", "f1_macro": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
    with tab_pca:
        pca = engine["pca_result"]
        st.plotly_chart(plot_pca_scatter(pca), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_pca_variance(pca), use_container_width=True)
        with c2:
            st.plotly_chart(plot_pca_loadings(pca, component=1), use_container_width=True)
    with tab_test:
        ev = engine["evaluation"]
        st.metric("Test accuracy", f"{ev.accuracy:.1%}")
        st.dataframe(ev.report_dataframe, hide_index=True, use_container_width=True)


def page_simulations(engine):
    st.header("Mathematical Simulations")
    tab_syn, tab_mc, tab_sg = st.tabs(["Synthetic Spectrum", "Monte Carlo SNR", "SG Parameter Sweep"])
    wn = engine["test"].wavenumbers
    with tab_syn:
        synthetic = generate_synthetic_spectrum(wn)
        traces = simulate_preprocessing_recovery(synthetic)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=wn, y=synthetic.observed, name="Synthetic observed"))
        fig.add_trace(go.Scatter(x=wn, y=synthetic.clean, name="True peaks", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=wn, y=traces["normalized"], name="Recovered"))
        fig.update_layout(title="Forward Model → Preprocessing Recovery", template="plotly_white", height=450)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Combines Lorentzian peaks + fluorescence + Poisson/Gaussian noise + cosmic rays.")
    with tab_mc:
        idx = st.slider("Label for MC test", 0, 29, 3, key="mc_label")
        if st.button("Run Monte Carlo (30 trials)"):
            with st.spinner("Running..."):
                mc = monte_carlo_noise_study(wn, idx, engine["pipeline"], n_trials=30, n_snr_levels=5)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=mc.dataframe["snr_db"], y=mc.dataframe["accuracy"],
                                     error_y=dict(type="data", array=mc.dataframe["accuracy_std"]),
                                     mode="lines+markers"))
            fig.update_layout(xaxis_title="SNR (dB)", yaxis_title="Classification accuracy",
                              title="Monte Carlo noise robustness", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
    with tab_sg:
        sample = engine["test"].spectral_data[0]
        sweep = savgol_parameter_sweep(sample, wn)
        fig = px.scatter(sweep, x="window_length", y="residual_rms", color="polyorder",
                         size="peak_correlation", title="Savitzky-Golay parameter sweep")
        st.plotly_chart(fig, use_container_width=True)


def page_benchmark(engine):
    st.header("Open Benchmark & Leaderboard")
    st.caption("Standardised protocol: reference test + CV + clinical + antibiotic + fine-tune.")
    if st.button("Run benchmark & append to leaderboard"):
        with st.spinner("Running full benchmark..."):
            report = run_full_benchmark(train_max_samples=engine["train"].n_samples,
                                        classifier=engine["model_config"].classifier,
                                        n_estimators=engine["model_config"].n_estimators)
            append_to_leaderboard(report.scores)
        st.dataframe(report.summary_dataframe, hide_index=True, use_container_width=True)
    lb = load_leaderboard()
    if lb.empty:
        st.info("No leaderboard entries yet. Click above to run the first benchmark.")
    else:
        st.dataframe(lb.style.format({
            "reference_test_accuracy": "{:.1%}", "clinical_finetune_accuracy": "{:.1%}",
            "cv_accuracy_mean": "{:.1%}", "antibiotic_test_accuracy": "{:.1%}",
        }), hide_index=True, use_container_width=True)


def main():
    st.sidebar.title("Spectral Fingerprint Engine")
    domain = st.sidebar.radio("Dataset domain", ["Pathogens (bacteria)", "Water quality"])

    if domain == "Water quality":
        run_water_app()
        return

    page = st.sidebar.radio("Navigate", [
        "Dashboard", "Explain & Decide", "Antibiotics", "Clinical Adapt",
        "Analytics", "Simulations", "Benchmark",
    ])
    train_max = st.sidebar.select_slider("Training spectra", [1500, 3000, 6000, 15000, 60000], value=3000)
    classifier = st.sidebar.selectbox("Classifier", ["random_forest", "svm_rbf"])
    n_est = st.sidebar.slider("RF trees", 100, 500, 200)
    cv_folds = st.sidebar.slider("CV folds", 3, 10, 3)
    cv_samples = st.sidebar.select_slider("CV subsample", [1500, 3000, 6000], value=3000)
    run_clinical = st.sidebar.checkbox("Clinical eval", True)
    if st.sidebar.button("Retrain", type="primary"):
        bootstrap_engine.clear()

    key = f"{train_max}_{classifier}_{n_est}_{cv_folds}_{cv_samples}_{run_clinical}"
    if "engine_key" not in st.session_state or st.session_state.engine_key != key:
        bootstrap_engine.clear()
        st.session_state.engine = bootstrap_engine(train_max, classifier, n_est, cv_folds, cv_samples, run_clinical)
        st.session_state.engine_key = key
    engine = st.session_state.engine

    pages = {
        "Dashboard": page_dashboard, "Explain & Decide": page_explain,
        "Antibiotics": page_antibiotics, "Clinical Adapt": page_clinical,
        "Analytics": page_analytics, "Simulations": page_simulations,
        "Benchmark": page_benchmark,
    }
    pages[page](engine)


if __name__ == "__main__":
    main()
