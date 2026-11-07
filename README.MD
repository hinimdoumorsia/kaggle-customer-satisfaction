# Kaggle Playground Series S-6E10 — Customer Satisfaction

## Introduction

Ce dépôt regroupe plusieurs notebooks d’expérimentation pour la compétition Kaggle Playground Series S-6E10 sur la satisfaction client. L’objectif principal est de prédire la variable cible `satisfaction` à partir d’un jeu de données composé de variables comportementales, de qualité de service, de données voyage, et d’indices de performance client.

L’approche adoptée dans ce projet repose sur une combinaison d’analyse exploratoire, d’ingénierie de features, d’optimisation hyperparamétrique, et d’ensembles de modèles. Les notebooks du dépôt documentent plusieurs versions successives du pipeline, avec des scores de validation comparables et une progression progressive vers une meilleure généralisation.

Le meilleur score observé dans ce dépôt est proche de 0.95848 au niveau ROC-AUC, avec un classement personnel autour de la position 2150/3734 selon les résultats obtenus pendant la compétition. Cette valeur est à considérer comme un point de référence expérimental, non comme une garantie de performance sur le leaderboard officiel à une date donnée.

---

## Competition information

- Competition: Playground Series S-6E10
- Goal: binary classification on customer satisfaction
- Evaluation metric: ROC-AUC
- Dataset: https://www.kaggle.com/competitions/playground-series-s6e10/data

---

## Repository structure

```text
kaggle-customer-satisfaction/
├── README.MD
├── notebooks/
│   ├── client-satisfaction.ipynb
│   ├── client-satisfaction_0.95818.ipynb
│   ├── client-satisfaction_0.95819.ipynb
│   ├── client-satisfaction_0.95849.ipynb
│   ├── client-satisfaction_0.95848_0,95763.ipynb
│   ├── client-satisfaction_0,95818.ipynb
│   ├── client-satisfaction_0,95841.ipynb
│   ├── client-satisfaction_0,95854.ipynb
│   ├── client-satisfaction_0,95864.ipynb
│   └── ...
└── outputs/
    └── (predictions, submissions, metrics if generated locally)
```

Chaque notebook correspond à une itération du travail : exploration, sélection des variables, transformations, validation croisée, et soumission finale.

---

## Overview of the different approaches

### 1) Base notebook: exploratory analysis and feature engineering

Le notebook principal (`client-satisfaction.ipynb`) sert de base méthodologique. Il couvre :

- chargement des données train/test,
- vérification des valeurs manquantes,
- visualisation de la cible selon les variables numériques et catégorielles,
- exploration de la distribution d’Age, Flight Distance et autres variables clés,
- création de features explicatives à partir des comportements clients.

Les transformations réalisées incluent notamment :

- remplissage des valeurs absentes sur `Arrival Delay in Minutes`,
- transformations de `Flight Distance` via standardisation, min-max, log1p et double log1p,
- statistiques groupées par âge et par classes d’utilisateurs,
- création de scores combinés sur l’expérience de voyage et le numérique,
- variables d’interaction entre variables catégorielles,
- binning d’âge et agrégats par groupe pour capter les structures latentes.

Cette étape permet de transformer les données en variables beaucoup plus informatives pour les modèles de classification.

### 2) LightGBM tuned with Optuna

Les notebooks avec suffixes de performance autour de 0.95818, 0.95819, 0.95841, 0.95849, 0.95854, 0.95864, etc., illustrent des optimisations de modèles de boosting.

Le pipeline principal suit une logique classique :

- séparation train/validation en cross-validation stratifiée,
- recherche d’hyperparamètres avec Optuna,
- entraînement de LightGBM sur plusieurs folds,
- prédictions OOF (out-of-fold),
- sélection du meilleur modèle selon ROC-AUC.

Les éléments clés de l’architecture sont :

- `StratifiedKFold` pour conserver la proportion de la cible,
- optimisation sur des paramètres comme : `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda`, `reg_alpha`,
- monitoring du score au fil des itérations,
- sauvegarde des prédictions de validation pour évaluer la robustesse du modèle.

### 3) Residual correction pipeline with logistic prior + XGBoost + LightGBM

Le notebook final (`client-satisfaction _0.95848_0,95763.ipynb`) contient l’approche la plus structurée et la plus performante :

- un modèle de régression logistique sert de base (`p_lr`),
- les erreurs résiduelles du modèle de base sont modélisées par des modèles de boosting,
- XGBoost et LightGBM sont entraînés sur le résidu,
- une optimisation génétique combine les sorties pour obtenir un mélange optimal,
- la prédiction finale est construite selon :

```text
p_lr + w1 * XGB_residual + w2 * LGB_residual
```

Cette approche a pour but d’ajouter une correction de la prédiction de base et d’exploiter les forces complémentaires de XGBoost et LightGBM. Elle est particulièrement adaptée à ce type de compétition où de petites améliorations de score peuvent faire la différence.

---

## Engineered features created

Les notebooks montrent une forte présence d’ingénierie de features, qui est probablement l’élément le plus important pour gagner en performance sur ce challenge.

### Features based on Age

- `Age_log`
- `Age_Group`
- statistiques groupées sur `Convenience_Score` par âge
- `Conv_grp_mean`, `Conv_grp_median`, `Conv_grp_std`, `Conv_grp_min`, `Conv_grp_max`
- `Conv_diff_grp_mean`, `Conv_diff_grp_median`
- `Conv_grp_cumsum`, `Conv_grp_cummin`, `Conv_grp_cummax`
- `age_bin` et groupes d’âge selon des règles statistiques

### Features based on Flight Distance

- `Flight Distance_std`
- `Flight Distance_minmax`
- `Flight Distance_log`
- `Flight Distance_loglog`
- agrégats par `age_bin` : minimum, maximum, médiane, écart-type
- `flight_distance_range_std_by_age_bin`

### Experience and service score features

- `Travel_Planning_Score`
- `Digital_Experience_Score`
- `Airport_Experience_Score`
- `Convenience_Score`
- `Digital_vs_Schedule`

### Interaction features

Les interactions entre variables catégorielles sont créées pour capter la structure sous-jacente des comportements clients, par exemple :

- `Gender_x_Customer_Type`
- `Gender_x_Type_of_Travel`
- `Gender_x_Class`
- `Customer_Type_x_Type_of_Travel`
- `Type_of_Travel_x_Class`

Ces variables permettent d’encoder les comportements qui ne sont pas visibles à travers les variables isolées.

---

## Validation methodology

Les notebooks utilisent des validations assez standard et rigoureuses pour éviter les biais de surapprentissage :

### 1) Cross-validation stratified

- `StratifiedKFold` avec plusieurs folds
- séparation selon la distribution de la cible
- évite les problèmes de déséquilibre de classe

### 2) OOF predictions

Les scores sont évalués sur des prédictions hors échantillon (out-of-fold) pour obtenir une estimation plus fiable de la généralisation du modèle.

### 3) ROC-AUC

Le metric d’évaluation principal est l’AUC ROC, ce qui correspond à la métrique de la compétition.

### 4) Report and diagnostics

Les notebooks incluent souvent :

- courbes ROC,
- matrices de confusion,
- classification reports,
- courbes d’évolution du score au fil des itérations,
- comparaisons entre modèles et entre variantes de features.

---

## Results summary

Les notebooks du dépôt couvrent plusieurs variantes de score autour de la zone de performance attendue. Les valeurs sont cohérentes avec la dynamique d’optimisation et la progression expérimentale.

| Notebook | Approx. score (ROC-AUC) | Notes |
|---|---:|---|
| `client-satisfaction.ipynb` | baseline / exploration | EDA + feature engineering |
| `client-satisfaction_0.95818.ipynb` | 0.95818 | optimized LightGBM variant |
| `client-satisfaction_0.95819.ipynb` | 0.95819 | boosted baseline |
| `client-satisfaction_0,95818.ipynb` | 0.95818 | alternate experiment |
| `client-satisfaction_0,95841.ipynb` | 0.95841 | later tuned iteration |
| `client-satisfaction_0,95854.ipynb` | 0.95854 | stronger model stability |
| `client-satisfaction_0,95864.ipynb` | 0.95864 | higher scoring run |
| `client-satisfaction_0.95849.ipynb` | 0.95849 | additional tuning |
| `client-satisfaction _0.95848_0,95763.ipynb` | 0.95848 | final ensemble attempt |

Le score le plus souvent cité dans le dépôt est un AUROC approché de 0.95848, ce qui place le résultat dans la zone très compétitive du leaderboard de la compétition.

---

## Advantages of the final approach

L’approche la plus mature du dépôt présente plusieurs avantages :

- elle combine le modèle de base avec un correctif de résidu, ce qui améliore la stabilité prédictive,
- elle exploite la complémentarité de XGBoost et LightGBM,
- elle utilise des features très spécifiques à la structure métier du dataset,
- elle applique une recherche d’hyperparamètres de manière rigoureuse,
- elle consolide les prédictions via une optimisation de pondération par algorithme génétique.

En pratique, l’innovation la plus importante n’est pas seulement le choix du modèle, mais surtout la transformation des données en features significatives et l’ajout d’une couche de correction sur la prédiction initiale.

---

## Reproducibility notes

Pour reproduire les résultats :

1. Charger le notebook correspondant au modèle souhaité.
2. Vérifier que les variables créées sont bien présentes dans train/test.
3. Sécuriser la pipeline de feature engineering avant d’entraîner les modèles.
4. Utiliser une validation cross-validation stratifiée.
5. Choisir l’approche selon le niveau de performance recherché :
   - baseline simple,
   - LightGBM optimisé,
   - ensemble résiduel final.

---

## Conclusion

Ce projet illustre bien le cycle de travail d’un notebook Kaggle performant : exploration, transformation des variables, optimisation du modèle, validation rigoureuse, et itérations successives sur les hypothèses. La puissance du pipeline ne vient pas uniquement des modèles, mais surtout de l’ingénierie des features, de la qualité de validation, et de la capacité à combiner plusieurs modèles complémentaires.

L’architecture finale du dépôt reflète une logique de progression scientifique :

- comprendre le dataset,
- isoler les signaux utiles,
- tester plusieurs modèles,
- enrichir les features,
- corriger les erreurs de prédiction,
- comparer et conserver la meilleure variante.

---

## Authors / project note

This repository is a personal Kaggle experimentation archive and not an official competition submission package. It is intended to document the modeling process, the architectures tested, the results obtained, and the feature engineering strategy used during the competition.

---

## License

This project is shared for educational and research purposes.
