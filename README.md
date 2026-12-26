# EASI: A Composite Index for Quantifying Enterprise Architecture Smells

EASI combines a Local Smell Score (LSS) and a Global Smell Score (GSS) for ArchiMate models. The study uses equal contributions from LSS and GSS (alpha = 0.5). Within each group, beta = 0.5 blends PCA-derived and uniform weights.

## Explore the results

Start with the [290 model scores](experiments/00_calibration/summary.csv) or the [calibrated weights](experiments/00_calibration/weights.json). The LSS and GSS Pearson correlation is 0.160. EASI and SmellCount share 14 of their 29 highest-ranked models.

| Analysis | Files |
| --- | --- |
| Calibration | [Features, model IDs, SHA-256 digests and scores](experiments/00_calibration/) |
| Sensitivity to alpha and beta | [Mean correlations and ranking overlap](experiments/01_results_sensitivity/sensitivity_means.csv) |
| Correlation | [Pearson, Spearman and partial correlation](experiments/02_results_correlation/) |
| Score distribution | [Histogram, statistics and top 29](experiments/03_results_distribution/) |
| Participant assessments | [Ratings and EASI scores for 12 models](experiments/04_Expert_Evaluation/EASI_Expert.xlsx) |
| Controlled smell injection | [ArchiMetal and Archisurance results](experiments/05_Smell%20Injection/) |

## Run EASI

The package contains one Python script, [run_easi.py](src/run_easi.py). The archived CSV files and Excel workbooks include sensitivity, correlation and distribution analyses. Separate scripts to regenerate those analyses are outside this release.

Use an isolated Python environment and run the commands below from the repository root. The pinned versions were tested on Python 3.14 on Windows.

~~~sh
python -m pip install -r requirements.txt
python src/run_easi.py --help
~~~

## Score your own models

~~~sh
python src/run_easi.py --mode fixed --input path/to/models
~~~

Provide ArchiMate Exchange XML files. Results appear in src/results_fixed/summary.csv and EASI_fixed.xlsx in the same folder. The script uses the published weights unless a local calibration exists at src/results_calibration/weights.json. Each run replaces outputs for the selected mode.

## Recompute from the source models

The study selected 290 models from the Extended EA ModelSet described by [Glaser, Sallinger and Bork (2025)](https://doi.org/10.1007/s10270-025-01278-1). Match the model IDs and file digests in [features.csv](experiments/00_calibration/features.csv) before running the command below. The full source collection, participant model set and injection variants are separate inputs and are not bundled in this package.

~~~sh
python src/run_easi.py --mode calibration --input path/to/reference
~~~

Calibration requires exactly 290 reference models and writes the scores, feature table, workbook and weights to src/results_calibration. Compare the generated summary.csv with the archived [reference scores](experiments/00_calibration/summary.csv).

## Additional study modes

~~~sh
python src/run_easi.py --mode expert --input path/to/12-models
python src/run_easi.py --mode injection --input path/to/paired-models
~~~

The expert mode scores 12 models. Human ratings are separate observations. For injection, place each baseline and its variants in the same directory, for example Case.xml, Case-Noisy.xml and Case-Noisy-2.xml. Run each strategy separately and preserve its outputs before starting the next run.

## Use

This repository is made available for research and academic use. Please cite the accompanying EASI manuscript and the source dataset when using these materials.
