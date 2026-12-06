# Reproducible DDoS detection research — PR6

Random Forest benchmark using the synthetic dataset from PR4–PR5 (10,000 rows, 24 features, binary labels). This is a controlled classification experiment, not real network traffic or evidence of operational DDoS detection performance.

## Reproduce locally
Use Python 3.13.5 and the pinned local dependencies:
```bash
python -m pip install -r requirements-local.txt
python scripts/generate_data.py
python scripts/verify_data.py
python train.py --local-only
```
The generator uses seed 42. Its regenerated file was verified locally against the exact original size, MD5 and SHA-256. Random Forest uses 100 trees, stratified 80/20 split, median imputation and StandardScaler. Results are written to results/; original local metrics are in evidence/.

## Docker and MLflow
After generating and verifying the dataset, run `bash reproduce.sh` or `./reproduce.ps1` on Windows with Docker installed. Open http://localhost:5000 to inspect MLflow runs. Docker uses Python 3.10 and requirements.txt. Docker/MLflow and DVC CLI were not validated in the original execution environment; cross-version bitwise equality is not guaranteed.

## Data and DVC
The synthetic dataset is reproducibly generated rather than committed directly. The original DVC pointer and checksums are included. No remote DVC storage has been published. To populate a DVC cache, install DVC and run dvc add data/dataset.csv and dvc status after verification.

## Evidence
Two original local runs yielded macro-F1 0.84060201489243, accuracy 0.8905 and ROC-AUC 0.9347973624289414 with identical prediction SHA-256. Logs refer to the original local Git commit b30d74c296343c1902c45cd76e3fd23423bccae4, not to the new GitHub commit. They are local results, not MLflow server logs.

## Publication
Zenodo metadata and citation information are included; no Zenodo DOI or GitHub release is claimed until actually published. MIT license. The original local artifact archive contains the original Git history, dataset, models and predictions.
