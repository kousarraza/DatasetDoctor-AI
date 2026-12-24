# Devpost submission draft — DatasetDoctor AI

> Replace bracketed placeholders and verify every claim against the final working build before submission.

## Project name
DatasetDoctor AI

## Tagline
Diagnose. Clean. Analyze. Predict. Explain.

## Inspiration
Machine-learning projects often begin before researchers have checked whether their datasets are suitable for modelling. Missing values, duplicates, unusual numeric values, unsuitable identifiers and poorly chosen targets can undermine experiments. We wanted to create an approachable first-stop assistant that makes common dataset checks and baseline modelling easier to understand.

## What it does
DatasetDoctor AI is a browser-based tool for tabular dataset screening and machine-learning readiness. Users upload a CSV or Excel file, inspect a dataset profile, review common quality signals, receive transparent preprocessing recommendations, train a baseline classifier or regressor, and inspect evaluation metrics and permutation feature importance.

## How we built it
The prototype uses Python and Streamlit for the interface, Pandas and NumPy for data inspection, Matplotlib for charts, and scikit-learn pipelines for preprocessing and baseline models. Numeric and categorical columns are handled with separate preprocessing pipelines. The initial version runs without a paid LLM API.

## Challenges
[Describe the actual technical challenges encountered and how you solved them. Do not invent challenges.]

## What we learned
[Describe what the team learned during implementation, testing and user feedback.]

## What's next
- Add cross-validation and stronger baseline comparisons.
- Add configurable data-quality rules and domain-specific checks.
- Add subgroup fairness diagnostics where appropriate.
- Add reproducible experiment exports and model-card generation.
- Add optional local/private language-model explanations with source-grounded safeguards.

## Built with
Python, Streamlit, Pandas, NumPy, scikit-learn, Matplotlib.

## Links
- Live demo: [ADD DEPLOYED URL]
- GitHub: [ADD PUBLIC REPOSITORY URL]
- Demo video: [ADD VIDEO URL]

## Responsible AI and limitations
The quality score is a transparent heuristic, not a validated universal measure. Outlier and leakage checks are warnings for human review, not definitive findings. Model metrics are dependent on the dataset and split and should not be treated as production validation. Do not upload sensitive or confidential datasets to a public instance.
