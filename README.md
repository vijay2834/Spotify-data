# 🎧 Spotify Genre Classification

Predicting a track's **genre from Spotify audio features alone**: danceability, energy, tempo, instrumentalness and nine others. The dataset has about 36k unique tracks across **15 electronic and hip-hop sub-genres**.

📓 **Notebook:** [`notebooks/genre_classification.ipynb`](notebooks/genre_classification.ipynb) (executed, with outputs)

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic regression (baseline) | 0.599 | 0.538 |
| **Histogram gradient boosting** | **0.705** | **0.660** |

Chance level with 15 classes is about 7%. The electronic genres are easy (dnb F1 0.97, psytrance 0.92, hardstyle 0.88). Hip-hop sub-genres (Hiphop, Rap, Trap Metal, Pop) overlap heavily.

| Median audio profile per genre | Permutation importance |
|---|---|
| ![](docs/genre_audio_profile.png) | ![](docs/feature_importance.png) |

![Confusion matrix](docs/confusion_matrix.png)

## Key findings

1. **Tempo is the single strongest feature.** Permuting it drops accuracy by 35 points. It is followed by instrumentalness, duration and danceability.
2. Most errors happen *within* a family (trap vs Dark Trap vs Underground Rap), where the difference is cultural or lyrical rather than acoustic.
3. A hierarchical model (family first, then sub-genre) or lyric embeddings would be the natural next step.

## Data

| File | Description |
|---|---|
| `genres_v2.csv` | 42,305 rows (35,877 unique track IDs) × 22 columns: audio features, genre, song name |
| `playlists.csv` | 39 source playlists and the genre each represents |

Source: Spotify Web API audio features, collected from genre playlists (Kaggle "Dataset of songs in Spotify").

## Run

```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/genre_classification.ipynb
```

**Tech:** Python · pandas · scikit-learn · matplotlib · seaborn
