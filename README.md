# CBWAE-Correlation-Based-Weighted-Average-Ensemble
 CBWAE: User &amp; Developer Manual Short repo description: A reproducible ensemble framework combining correlation-based diversity weighting with sample-wise entropy, attention-like meta-learner gating, wavelet/Welch features, and optional QML kernel hooks. Designed for EEG and general classification tasks.


Table of contents
Overview

All novel components (yours + mine) — full list, justification, and usage

Recommended repo & docs names

Full repository structure (folders, files, branches) — detailed mapping

Installation & environment (requirements)

Quick start — run experiments on 5 datasets

How to add new datasets / EEG data / experiments

How to run ablations and reproduce results for a paper

Contribution guide & branch strategy

License, citation, and acknowledgements

Appendix: file templates and example commands

1) Overview
This project develops a novel ensemble architecture for classification tasks, particularly suited for EEG / bio-signal analysis but general enough for standard tabular problems. The ensemble blends classic strength-of-model with instance-level uncertainty to produce robust predictions. It includes both algorithmic novelties and practical reproducibility tooling (experiment runner, logging, result table export).

2) All novelties (combined: yours + added) — justification & how each is used
Below is a comprehensive list of innovations present across your original files and the merged/enhanced implementation. Each item includes a short justification (why it matters / novelty) and how it's used/implemented in the code.

A. Core ensemble & weighting ideas
1. Correlation-based model weighting (existing in your code)
What: Compute pairwise error correlations between models, then use (1 − avg_error_correlation) as a diversity factor for weights.

Why novel / important: Ensembles benefit from diverse errors. Weighting models not only by accuracy but by how differently they err improves ensemble robustness. Many ensembles weight purely by accuracy — this explicitly rewards diverse mistakes.

How used: After training base models we compute their error vectors on a holdout/validation set, compute pairwise correlation matrix, compute average correlation per model, and use this to scale base weights.

2. Weighted-average ensemble (CBWAE baseline)
What: Weighted average of model probabilities where weights are based on performance and correlation.

Why: Probabilistic averaging is more informative than majority voting because it preserves confidence and allows soft blending.

How: weighted_probs = sum(global_weight_i * prob_i) (normalised).

B. Entropy & sample-wise weighting (my additions)
3. Sample-wise entropy-driven weighting (Correlation × Entropy)
What: Compute per-sample entropy of each model’s predicted probability vector; convert low entropy → high confidence. Multiply global weight (from correlation/F1) by sample confidence.

Why novel / important: Global weights are static across samples; they fail to capture whether a model is confident on a particular sample. Multiplying by per-sample confidence makes the ensemble adaptive per-instance: models who are certain for a sample get more influence.

How used: For each model and sample, compute ent = entropy(probs) and sample_conf = 1 − normalized(ent); final contribution = global_weight * sample_conf * probs. The script sums the contributions across models.

4. Entropy-based ensemble calibration & temperature-scaling stub
What: Provide hooks to compute calibration metrics and apply temperature scaling to logits.

Why: Probabilities from different models may not be calibrated — calibration helps make entropy meaningful and improves downstream decision thresholds.

How: Script includes calibration stubs and a recommended place to run temperature scaling per-model before entropy calculations.

C. Diversity regularizer and robustness
5. Diversity regularizer on weights (lambda parameter)
What: Penalize models with high average error correlation via a multiplicative term (1 − avg_corr)^lambda.

Why: Explicitly allows controlling the trade-off between accuracy-focused weights and diversity-focused weights (via lambda tuning).

How: When computing base weights from F1s, scale by the diversity factor and normalize.

D. Attention-like meta-learner & gating (major novelty)
6. Attention-like DNN meta-learner on model outputs + uncertainty features
What: A small neural meta-learner that takes as input the concatenation of: raw model probabilities (for each base model), the global/sample-wise weighted probability vector (ensemble-level), and per-model entropy features. The network learns to gate and combine models per-sample.

Why novel / important: Traditional stacking uses base predictions but not uncertainty signals. Feeding entropies and weighted-probs gives the meta-learner richer per-sample cues — this acts like a learned attention/gating mechanism that focuses on reliable models per sample.

How used: The meta-learner is trained on validation predictions (meta features) using a small MLP; predictions on test set use that meta-learner. The architecture, hyperparameters, and training are included in the experiment script.

E. Wavelet & Welch features (your cbwae file)
7. Wavelet decomposition features per channel (PyWavelets / db4)
What: Extract multi-level wavelet coefficients and summary statistics (energy, entropy, mean) per channel.

Why: For EEG and other nonstationary signals, wavelet features capture both time and frequency localized information that pure time-domain features miss.

How used: Optional feature extraction function extracts wavelet coefficients then computes summary stats to feed the base learners.

8. Welch bandpower features
What: Compute bandpower for typical EEG bands via Welch's method.

Why: Bandpower is a standard, interpretable feature in EEG applications.

How used: Included as part of feature extraction pipeline; feeding the same model training and cross-validation.

F. Stacking & grid-search (from cbwae file)
9. Stacking baseline with logistic meta-estimator
What: Classic stacking implementation using sklearn's StackingClassifier.

Why: Provides a baseline and an ablation; useful to show gains from the attention-like meta-learner.

How used: The code exposes a stacking mode that trains stacking via OOF predictions.

10. Grid search & hyperparameter tuning for XGBoost
What: GridSearchCV to find XGBoost hyperparameters.

Why: Ensures at least one strong tuned base model. Provides reproducible baseline performance.

How used: Script includes a recommended grid/tuning pipeline before full ensemble runs.

G. Quantum kernel hook (QML) — optional
11. Optional Quantum Kernel feature embedding (PennyLane hook)
What: An optional feature extractor that, if pennylane is installed, computes a small quantum kernel-style transformed feature vector to append to meta-features.

Why novel / important: Adds a QML-flavored augment that can capture complex nonlinear feature embeddings and is useful to include as an experimental extension in a paper — it’s a hook not a requirement.

How used: The script provides a try/except wrapper; if PennyLane is available the optional quantum features are computed for a limited sample set and appended to meta features. If unavailable, the code gracefully skips it.

H. Experimental rigor & reproducibility
12. Reproducible experiment loop across 5 standard datasets (Iris, Wine, BreastCancer, Digits, Synthetic)
What: A full-run experiment loop producing a cbwae_experiment_summary.csv with metrics and row-level outputs.

Why: Demonstrates generalization beyond EEG and allows reviewers/readers to replicate results across public datasets.

How used: run_cbwae_on_dataset() automates splitting, scaling, training, meta-learner training, and evaluation. Results are aggregated and exported.

13. Defenses: fallback safe_predict_proba, robust shape checks, seed setting
What: Utility wrappers to handle models without predict_proba, handle decision_function shape differences, set random seeds, and avoid NaNs.

Why: Increases reproducibility and reduces failures across heterogeneous models and environments.

How used: Utility functions in the script (e.g., safe_predict_proba) and early checks.

14. Export & logging (CSV result exports + print summary)
What: Exports experiment summary to CSV, prints progress and per-dataset metrics.

Why: Simple but essential for experiments and paper reproduction.

How used: At the end of the experiment loop the script writes summary CSV and prints a human-readable summary.

I. Practical & deployment novelties
15. Predict-from-folder helper / deployable pipeline scaffold
What: Helper to predict on many CSVs in a folder with the trained pipeline.

Why: Makes the system usable by non-experts: drop data files into a folder and run predictions.

How used: predict_folder() utility reads CSVs, applies same scaler and model pipeline, writes outputs.

16. Modular design and notebook-friendly code
What: Functions separated for feature extraction / training / meta-training / evaluation.

Why: Enables easy replacement and ablation of components (swap meta-learner, change weighting).

How used: The provided script is modular; we recommend extracting functions to a cbwae package for production.
