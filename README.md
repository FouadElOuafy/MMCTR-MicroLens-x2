<div align="center">

# 🎬 MultiModal CTR Challenge : MicroLens_1M_x2

**Prédire si un utilisateur va cliquer sur une vidéo, en combinant son historique et le contenu (texte + image) des vidéos.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-FuxiCTR-ee4c2c)
![Dataset](https://img.shields.io/badge/Dataset-MicroLens__1M__x2-green)
![Métrique](https://img.shields.io/badge/Métrique-AUC-orange)
![GPU](https://img.shields.io/badge/GPU-Kaggle%20T4-76b900)

</div>

---

##  1. Le projet en bref

Ce dépôt présente notre travail sur le **MM-CTR Challenge** (WWW 2025, atelier EReL@MIR).
Le **CTR** (Click-Through Rate) est la probabilité qu'un utilisateur clique sur un contenu recommandé.
Le défi est découpé en deux tâches :

| Tâche | Objectif | Ce que l'on peut modifier |
|---|---|---|
| **Tâche 1** : Embedding multimodal | Fabriquer de meilleures représentations de 128 nombres pour chaque vidéo | Les embeddings (le modèle CTR reste fixe) |
| **Tâche 2** : Modèle CTR | Concevoir un meilleur modèle de prédiction | Le modèle (les embeddings fournis restent fixes) |
| **Tâche 1 + 2** | Optimiser les deux, en **deux modèles séparés** (approche en cascade) | Les deux |

**Métrique d'évaluation : AUC** (0,5 = hasard, 1 = parfait).

---

##  2. Les données

Nous utilisons **MicroLens_1M_x2**, la version corrigée du dataset.
La version x1 contenait une **fuite d'étiquettes** (un lien entre `views_level` / `likes_level` et `item_id` donnait indirectement un indice sur la réponse), ce qui gonflait artificiellement les scores. La version x2 corrige ce problème.

| Fichier | Lignes | Contenu |
|---|---|---|
| `train.parquet` | 6 155 540 | Interactions d'entraînement |
| `valid.parquet` | 340 220 | Validation |
| `test_unlabeled.parquet` | 343 025 | Test (sans étiquettes) |
| `item_info.parquet` | 91 718 | Informations et embeddings fournis (`item_emb_d128`) |
| `item_raw_feature.parquet` | 91 717 | Embeddings bruts : texte BERT (768 dim.) et image CLIP-RN50 (1024 dim.) |

> ⚠️ Les scores de la version x1 (par exemple 0,8655 pour la baseline officielle) ne sont **pas comparables** aux nôtres.

---

##  3. Les quatre expériences

```mermaid
flowchart LR
    A[Texte BERT 768] --> C[Standardisation + concaténation 1792]
    B[Image CLIP 1024] --> C
    C --> D[PCA vers 128 dimensions]
    D --> E[Embeddings Tâche 1]
    F[Embeddings fournis 128] --> G[Modèle CTR]
    E --> G
    G --> H[Probabilité de clic]
```

### 🔹 Baseline : DIN
**Deep Interest Network** : un mécanisme d'attention regarde l'historique de l'utilisateur et donne plus de poids aux vidéos proches de la vidéo candidate, puis un MLP calcule la probabilité de clic.
Embeddings : ceux fournis (`item_emb_d128`).

### 🔹 Tâche 1 : nouveaux embeddings
1. Standardisation (z-score) des embeddings texte BERT et image CLIP.
2. Concaténation : 768 + 1024 = **1792 dimensions**.
3. **PCA** vers **128 dimensions**.
4. Mise à l'échelle pour avoir le même écart-type que les embeddings d'origine (≈ 0,2909), afin que la comparaison soit équitable.
5. Même modèle DIN, seul le fichier d'embeddings change (`item_info_t1.parquet`).

### 🔹 Tâche 2 : DIN + DCNv2
Le fichier `src/DIN_DCN.py` ajoute au DIN un **réseau croisé DCNv2** (3 couches) **en parallèle** du MLP. Les deux sorties sont concaténées puis envoyées dans une couche linéaire finale. Le réseau croisé capture explicitement les interactions entre variables. Embeddings : ceux fournis.

### 🔹 Tâche 1 + 2 : cascade
Les embeddings PCA de la Tâche 1 sont utilisés avec le modèle DIN + DCNv2 de la Tâche 2. Les deux modèles sont **conçus et entraînés séparément**, comme le demande le règlement.

---

## ⚙️ 4. Paramètres d'entraînement

| Paramètre | Valeur |
|---|---|
| Dimension des embeddings catégoriels | 64 |
| Régularisation des embeddings | 1e-6 |
| MLP | [1024, 512, 256] |
| Dropout | 0,1 |
| Learning rate | 1e-3 |
| Batch size | 8192 |
| Attention DIN | softmax activé |
| Couches croisées (DCNv2) | 3 |
| Matériel | GPU Tesla T4 (Kaggle) |
| Durée | ≈ 8 à 10 minutes par époque |

| Expérience | Époques max | Patience (arrêt anticipé) |
|---|---|---|
| Baseline, Tâche 2 | 10 | 3 |
| Tâche 1, Tâche 1 + 2 | 5 | 2 |

L'arrêt anticipé surveille l'AUC de validation et conserve le **meilleur modèle**.

---

## 📊 5. Résultats (AUC de validation, meilleure époque)

| Modèle | Meilleure époque | AUC validation | Logloss |
|:--|:--:|:--:|:--:|
| Baseline DIN | 3 | 0,760411 | **0,427725** |
| Tâche 1 (embeddings PCA) | 4 | 0,759932 | 0,429366 |
| Tâche 2 (DIN + DCNv2) | 3 | **0,760860** | 0,428250 |
| Tâche 1 + 2 | 3 | 0,760725 | 0,428228 |

### AUC époque par époque

| Époque | Baseline | Tâche 1 | Tâche 2 | Tâche 1 + 2 |
|:--:|:--:|:--:|:--:|:--:|
| 1 | 0,7366 | 0,7352 | 0,7386 | 0,7397 |
| 2 | 0,7520 | 0,7494 | 0,7545 | 0,7542 |
| 3 | **0,7604** | 0,7584 | **0,7609** | **0,7607** |
| 4 | 0,7601 | **0,7599** | 0,7544 | 0,7549 |
| 5 | 0,7457 | 0,7576 | 0,7301 | 0,7322 |
| 6 | 0,7428 | n/a | 0,7278 | n/a |

![AUC par époque](results/auc_par_epoque.png)
![Meilleur AUC](results/meilleur_auc.png)

---

## 💡 6. Analyse et conclusions

1. **Les quatre modèles sont très proches** : moins de 0,001 d'AUC d'écart. Une telle différence est du même ordre que la variation entre deux entraînements avec des graines différentes. Nous n'avons entraîné qu'**une seule fois** chaque modèle, nous ne pouvons donc pas affirmer qu'un modèle est réellement meilleur.
2. **Le DCNv2 apporte un gain minime** (+0,0004 AUC) et un logloss légèrement moins bon : pas d'amélioration significative.
3. **Nos embeddings PCA ne dépassent pas ceux fournis** (−0,0005 AUC). Les embeddings officiels sont déjà très bons, et une simple PCA sur BERT + CLIP perd de l'information utile à la recommandation.
4. **Le surapprentissage est le vrai facteur limitant** : l'AUC atteint son maximum à l'époque 3 ou 4, puis chute (jusqu'à 0,73 pour le DCN). La régularisation compte davantage que la complexité du modèle.
5. Les configurations d'époques diffèrent entre expériences (voir section 4), mais le meilleur modèle est toujours à l'époque 3 ou 4, donc cette différence ne change pas la conclusion.

### 🔭 Pistes d'amélioration
- Plus de régularisation : dropout plus fort, learning rate plus bas, weight decay.
- Apprendre la projection vers 128 dimensions avec les données d'interaction (autoencodeur, MLP supervisé) plutôt qu'une PCA.
- Répéter chaque expérience avec plusieurs graines pour mesurer la variance.

### ⚠️ Limites
- Résultats mesurés sur la **validation** uniquement. Nous n'avons pas calculé d'AUC sur le jeu de test.
- Le nom de la colonne de prédiction est `Task1` (défini par `prediction.py`) : à vérifier sur Codabench avant toute soumission.

---

## 📁 7. Contenu du dépôt

```
MMCTR-MicroLens-x2/
├── README.md          Ce fichier
├── notebook.ipynb     Notebook Kaggle avec le code et les sorties
├── src/               Modèle DIN + DCNv2 (DIN_DCN.py)
├── config/            Configurations des expériences
├── logs/              Journaux d'entraînement (AUC par époque)
├── results/           Graphes et tableau de résultats
└── predictions/       Prédictions sur le test (343 025 lignes : ID, Task1)
    ├── prediction_baseline.csv
    ├── prediction_tache1.csv
    ├── prediction_dcn_tache2.csv
    └── prediction_tache1_2.csv
```

---

## 🚀 8. Reproduire les résultats

1. Ouvrir un notebook **Kaggle** avec **GPU T4** et **Internet** activés.
2. Cloner le code officiel et télécharger le dataset :
   ```bash
   git clone https://github.com/reczoo/WWW2025_MMCTR_Challenge.git MMCTR
   pip install modelscope fuxictr==2.3.10
   modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir MMCTR/data/MicroLens_1M_x2
   ```
3. Dans la config, remplacer `MicroLens_1M_x1` par `MicroLens_1M_x2` et `test.parquet` par `test_unlabeled.parquet`.
4. Copier `src/DIN_DCN.py` dans `MMCTR/src/`, l'ajouter à `src/__init__.py`, et utiliser les fichiers de `config/`.
5. Lancer un entraînement :
   ```bash
   python run_param_tuner.py --config config/DCN_task2_config.yaml --gpu 0
   ```
6. Générer les prédictions :
   ```bash
   python prediction.py --config config/DCN_task2_config --expid <expid_du_modèle> --gpu 0
   ```

Le notebook `notebook.ipynb` contient toutes les cellules exécutées.

---

## 🙏 9. Références

- [Code officiel du challenge (reczoo)](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [Page du challenge EReL@MIR](https://erel-mir.github.io/challenge/mmctr-track2/)
- FuxiCTR, bibliothèque de modèles CTR
- DIN : *Deep Interest Network for Click-Through Rate Prediction*
- DCNv2 : *Deep & Cross Network V2*

---

<div align="center">

**Auteur : Fouad EL OUAFY**

</div>