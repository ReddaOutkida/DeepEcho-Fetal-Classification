# Classification de plans échographiques fœtaux (`FETAL_PLANES_DB`)

Pipeline complet et reproductible de classification en 6 classes (`Fetal abdomen`, `Fetal brain`, `Fetal femur`, `Fetal thorax`, `Maternal cervix`, `Other`) sur `FETAL_PLANES_DB`, de l'audit des données jusqu'au déploiement ONNX / TensorRT.

## Structure du projet

```text
data/raw/                     CSV brut et images PNG (ignorés par Git)
data/processed/               Cache 240x336 uint8 (.npy, ignoré par Git)
scripts/
  experiments.sh              Suite des 7 expériences d'entraînement (+ gpu_smoke)
src/
  data/                       EDA, découpage par patient, diagnostics, cache et Dataset
  models/                     Fabrique PyTorch (efficientnet_b0, densenet121)
  training/                   Entraînement, courbes (plot_run.py) et parité checkpoint
  evaluation/                 Évaluation complète, comparaison inter-runs et Grad-CAM
  deployment/                 Export ONNX, parité CPU, benchmark TensorRT et CLI d'inférence
models/
  fetal_planes_effb0.onnx     Modèle final exporté en ONNX (opset 17, 15,31 MiB ; .pt et .engine ignorés)
results/
  eda/                        Statistiques, hachages et résolutions du dataset
  split/                      Découpage patient train/val/test et poids de classes
  runs/                       Logs config.json, epochs.csv et curves.png des 7 runs
  comparison/                 Tableau comparatif inter-runs sur validation
  eval/                       Rapports détaillés val et test, tranches, erreurs et Grad-CAM
  test_eval/LOCK.json         Verrou garantissant l'évaluation unique sur test
  export/                     Parité PyTorch vs ONNX Runtime sur validation (CPU)
  benchmark/                  Comparatif GPU Tesla T4 (PyTorch / ORT GPU / TensorRT FP32 & FP16)
  env/                        Environnements Python et pip freeze Kaggle relevés
reports/
  report_en.pdf               Rapport technique (2 pages, anglais)
  report_fr.pdf               Rapport technique (2 pages, français)
environment.yml               Dépendances épinglées après l'ensemble des runs
```

## Installation et données

```bash
conda env create -f environment.yml
conda activate fetal-planes
```

Placer `FETAL_PLANES_DB_data_no_train.csv` dans `data/raw/` et les images PNG dans `data/raw/images/` pour reproduire l'EDA, le découpage et l'entraînement. Pour l'inférence seule sur de nouvelles images, seul le modèle suivi [models/fetal_planes_effb0.onnx](models/fetal_planes_effb0.onnx) est nécessaire (`onnxruntime`, `numpy`, `pillow`, sans PyTorch).

## Inférence autonome (ONNX Runtime, sans PyTorch)

Prédire sur une image ou un dossier d'images (prétraitement aligné avec l'entraînement : niveaux de gris → bicubique `240×336` → bilinéaire `224×320` → `/255` → 3 canaux → normalisation ImageNet) :

```bash
python src/deployment/predict.py --input path/to/image.png
python src/deployment/predict.py --input path/to/folder/ --out-csv predictions.csv
```

Options principales : `--model` (défaut `models/fetal_planes_effb0.onnx`), `--provider {cpu,cuda,auto}`, `--top-k`.

## Reproduction du pipeline

### 1. Préparation, découpage par patient et cache
```bash
python src/data/inspect_dataset.py
python src/data/make_split.py
python src/data/check_resolution.py
python src/data/split_diagnostics.py
python src/evaluation/metadata_baseline.py
python src/data/build_cache.py
python src/data/sanity_check_dataset.py
```
* Découpage strict au niveau patient (`1 792` patients, `12 400` images) : `train` `8 879` (`70 %`), `val` `1 845` (`15 %`), `test` `1 676` (`15 %`), `0` chevauchement de patients.

### 2. Entraînement GPU (Kaggle T4) et comparaison sur validation
```bash
bash scripts/experiments.sh effb0_cw_s42
python src/training/plot_run.py --run-name effb0_cw_s42
python src/training/verify_checkpoint.py --checkpoint models/effb0_cw_s42/best.pt --run-name effb0_cw_s42
python src/evaluation/compare_runs.py
```

| Run | Modèle | `class_weights` | `hflip` | `no_aug` | Seed | Époques (`best/run`) | `val macro-F1` | `val bal_acc` | Temps (min) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `effb0_cw_s42` *(final)* | `efficientnet_b0` | Oui | Non | Non | 42 | 12 / 15 | `0.950926` | `0.961751` | 9.55 |
| `effb0_cw_s43` | `efficientnet_b0` | Oui | Non | Non | 43 | 12 / 15 | `0.946795` | `0.956387` | 9.59 |
| `effb0_cw_s44` | `efficientnet_b0` | Oui | Non | Non | 44 | 9 / 14 | `0.955509` | `0.960295` | 8.95 |
| `effb0_nocw_s42` | `efficientnet_b0` | Non | Non | Non | 42 | 11 / 15 | `0.953638` | `0.957412` | 9.58 |
| `effb0_cw_hflip_s42` | `efficientnet_b0` | Oui | Oui | Non | 42 | 15 / 15 | `0.953943` | `0.958789` | 9.58 |
| `effb0_cw_noaug_s42` | `efficientnet_b0` | Oui | Non | Oui | 42 | 3 / 8 | `0.947999` | `0.956575` | 5.11 |
| `dn121_cw_s42` | `densenet121` | Oui | Non | Non | 42 | 7 / 12 | `0.945278` | `0.957764` | 14.01 |

* **Règle fixée avant résultats :** moyenne 3 graines `effb0_cw` = `0.951077 ± 0.004359`, étendue `0.008715`, seuil `M + R = 0.959791`. Aucune variante ne dépasse `0.959791` ; **`effb0_cw_s42`** est retenu comme modèle final unique pour le jeu `test`.

### 3. Évaluation finale sur `test` (passage unique verrouillé)
```bash
python src/evaluation/evaluate.py --run-name effb0_cw_s42 --split val
python src/evaluation/evaluate.py --run-name effb0_cw_s42 --split test --final-test
python src/evaluation/gradcam.py --run-name effb0_cw_s42 --split test
```

* **`test` (`1 676` images, `256` patients, verrouillé par `results/test_eval/LOCK.json`) :**
  * **Macro-F1 :** **`0.950239`** (IC 95 % bootstrap patient `2 000` tirages : `[0.938741, 0.961650]`)
  * **Balanced Accuracy :** **`0.969554`** (`[0.958593, 0.978275]`) | **Accuracy :** **`0.958234`** (`[0.948159, 0.968236]`)
  * **Calibration :** `NLL = 0.2120`, `ECE (15 bins) = 0.0319`, confiance moyenne = `0.9878`
  * **Principales limites observées :** `54/70` erreurs proviennent d'images `Other` prédites en plan anatomique (`23` vers fémur, `13` thorax, `13` abdomen) ; le rappel `Other` chute sur `Voluson E6` (`0.4333`, `26/60`) et `959x661` (`0.4808`, `25/52`) ; `1` erreur correspond à un doublon de hachage SHA-256 étiqueté à la fois `Other` et `Fetal thorax` (`Patient 1650`).

### 4. Export ONNX et comparatif GPU Tesla T4 (TensorRT 11.5)
```bash
python src/deployment/export_onnx.py
python src/deployment/parity_check.py
python src/deployment/benchmark_trt.py
```

Parité sur `val` (`n = 1 845`) et performances mesurées sur `Tesla T4` (`torch 2.11.0+cu130`, `onnxruntime-gpu 1.32.0`, `tensorrt 11.5.0.63`) :

| Backend | `val macro-F1` | Écart max logits | Désaccords | `b=1` E2E (ms / FPS) | `b=1` GPU-only (ms) | `b=32` E2E / GPU (img/s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (GPU) | `0.950926` | `0.000e+00` | `0` | `9.086` / `110.1` | `8.859` | `523.8` / `546.6` |
| ONNX Runtime GPU | `0.950926` | `5.054e-05` | `0` | `2.352` / `425.1` | `2.260` | `531.3` / `554.8` |
| TensorRT FP32 (`17.27 MiB`) | `0.950926` | `5.341e-05` | `0` | `3.283` / `304.6` | `2.957` | `744.5` / `825.2` |
| **TensorRT FP16 (`9.61 MiB`)** | **`0.950926`** | `2.222e-01` | **`0`** | **`1.706` / `586.1`** | **`1.348`** | **`1 628.8` / `2 086.5`** |

## Rapports techniques (2 pages)
* [Rapport technique — English (`reports/report_en.pdf`)](reports/report_en.pdf)
* [Rapport technique — Français (`reports/report_fr.pdf`)](reports/report_fr.pdf)
