# Mini projet MLOps - Personality Detection avec dataset Kaggle

## 1. Présentation du projet

Ce projet répond à l'énoncé du mini projet MLOps :
- entraîner un modèle
- exposer le modèle via une API
- conteneuriser l'application avec Docker
- automatiser le workflow avec une pipeline CI

Le dataset utilisé est le **MBTI Myers-Briggs Personality Type Dataset** publié sur Kaggle. La copie utilisée dans ce projet est stockée dans `data/mbti_1.csv`.

Dans ce rendu, le problème a été simplifié en **classification binaire** :
- `introvert`
- `extrovert`

La transformation est faite à partir de la première lettre du type MBTI :
- types commençant par `I` -> `introvert`
- types commençant par `E` -> `extrovert`

Ce choix permet de garder un cas NLP réaliste tout en conservant un pipeline MLOps léger et reproductible.

## 2. Dataset choisi

- **Nom** : MBTI Myers-Briggs Personality Type Dataset
- **Source** : Kaggle
- **Fichier** : `mbti_1.csv`
- **Colonnes** :
  - `type` : type MBTI
  - `posts` : ensemble de messages texte

## 3. Structure du projet

```bash
personality_detection_mlops_project_kaggle/
├── .github/
│   └── workflows/
│       └── ci.yml
├── assets/
├── data/
│   └── mbti_1.csv
├── models/
│   ├── metrics.json
│   └── model.pkl
├── report/
│   └── rapport_mini_projet_mlops.pdf
├── src/
│   ├── api.py
│   ├── train.py
│   └── utils.py
├── Dockerfile
├── README.md
└── requirements.txt
```

## 4. Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 5. Entraînement du modèle

Lancer :

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m src.train
```

Le script :
- charge le dataset Kaggle
- nettoie le texte
- transforme la cible MBTI en introvert / extrovert
- entraîne un pipeline `TF-IDF + LogisticRegression`
- évalue le modèle
- sauvegarde `model.pkl` et `metrics.json`

## 6. Lancer l'API

```bash
uvicorn src.api:app --reload
```

Endpoints disponibles :
- `GET /health`
- `GET /metrics`
- `POST /predict`

Exemple de requête :

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"I enjoy reading quietly at home and I need time alone to recharge."}'
```

## 7. Docker

Construction de l'image :

```bash
docker build -t personality-detection-api .
```

Exécution :

```bash
docker run -p 8000:8000 personality-detection-api
```

## 8. Pipeline CI

Le workflow GitHub Actions suit la logique suivante :
- push sur `feature/*` -> installation des dépendances + entraînement
- push sur `develop` -> installation des dépendances + entraînement + build Docker + push du conteneur

## 9. Remarques

- Le projet est volontairement simple et propre pour rester cohérent avec un mini projet MLOps.
- Dans un contexte réel, on pourrait conserver les 16 classes MBTI au lieu de réduire en binaire.
- Pour un rendu GitHub final, il faudra remplacer les secrets Docker Hub dans GitHub Actions.

## 10. Auteurs

- Nom / prénom : Sanae [à compléter]
- URL du dépôt Git : [à compléter]
