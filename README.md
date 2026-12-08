# Classification de plans échographiques fœtaux (`FETAL_PLANES_DB`)

Pipeline ML reproductible pour la classification en 6 classes de plans échographiques fœtaux sur `FETAL_PLANES_DB`.

## Structure du projet

```text
data/raw/            CSV brut et images PNG (ignorés par Git)
notebooks/           Notebooks exploratoires (TODO)
src/
  data/              Inspection du jeu de données et utilitaires
  models/            Architectures de modèles (TODO)
  training/          Pipeline d'entraînement (TODO)
  evaluation/        Scripts d'évaluation (TODO)
  deployment/        Export ONNX / TensorRT et inférence (TODO)
results/eda/         Sorties de l'analyse exploratoire (EDA)
models/              Modèles exportés au format ONNX (TODO)
reports/             Rapport final de l'évaluation technique (TODO)
```

## Inspection du jeu de données (EDA)

Placer `FETAL_PLANES_DB_data_no_train.csv` dans `data/raw/` et les images PNG dans `data/raw/images/`, puis exécuter :

```bash
python src/data/inspect_dataset.py
```

Options disponibles : `--csv`, `--images-dir`, `--out-dir`.

## Découpage par patient, diagnostics et cache PyTorch
Ordre d'exécution reproductible : `make_split` -> `build_cache` -> `sanity_check_dataset` (et scripts de diagnostic associés) :

```bash
python src/data/make_split.py
python src/data/check_resolution.py
python src/data/split_diagnostics.py
python src/evaluation/metadata_baseline.py
python src/data/build_cache.py
python src/data/sanity_check_dataset.py
```

## Entraînement et vérification locale
Exemples de lancement de l'entraînement (`train` et `val` uniquement) et de vérification d'un checkpoint :

```bash
python src/training/train.py --model efficientnet_b0 --run-name <run_name> --class-weights
python src/training/verify_checkpoint.py --checkpoint models/<run_name>/best.pt --run-name <run_name>
```

Voir `python src/training/train.py --help` pour toutes les options (`--epochs`, `--lr`, `--weight-decay`, `--hflip`, `--subset`, etc.).

Pour lancer les expériences GPU sur Kaggle (cloner le dépôt, lier le cache pré-calculé `cache_240x336.npy`, puis exécuter le script) :

```bash
git clone https://github.com/ReddaOutkida/DeepEcho-Fetal-Classification.git
cd DeepEcho-Fetal-Classification
mkdir -p data/processed
ln -s /kaggle/input/<dataset-cache>/cache_240x336.npy data/processed/cache_240x336.npy
bash scripts/experiments.sh gpu_smoke
bash scripts/experiments.sh effb0_cw_s42
```

Expériences disponibles : `gpu_smoke`, `effb0_cw_s42`, `effb0_nocw_s42`, `dn121_cw_s42`, `effb0_cw_hflip_s42`, `effb0_cw_noaug_s42`, `effb0_cw_s43`, `effb0_cw_s44`.

## Évaluation
TODO

## Déploiement ONNX et TensorRT
TODO
