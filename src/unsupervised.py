import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import numpy as np
from sklearn.metrics import silhouette_score
import itertools
import pandas as pd

from src import helper_functions as hp
from kmodes.kprototypes import KPrototypes


def save_fig(name, folder):
    """Save the current plot as outputs/plots/<folder>/<name>.png, then shows it."""
    path = Path("outputs/plots") / folder
    path.mkdir(parents=True, exist_ok=True)
    plt.savefig(path / f"{name}.png", bbox_inches="tight")
    plt.show()


def prepare(df, features, categorical_features):
    """Scale the numeric features only. Numeric columns first, categorical last."""
    numeric = [f for f in features if f not in categorical_features]
    scaled = df[features].copy()
    scaled[numeric] = MinMaxScaler().fit_transform(df[numeric])
    return scaled[numeric + categorical_features], numeric


def plot_scaled(df_before, df_after, numeric, name):
    """Before/after scaling histograms, side by side, one figure per numeric feature."""
    for col_name in numeric:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(x=df_before[col_name], ax=axes[0], color="green")
        axes[0].set_title("Pre-Processing")
        axes[0].set_xlabel(f"{col_name}")
        sns.histplot(x=df_after[col_name], ax=axes[1], color="royalblue")
        axes[1].set_title("Post-Processing")
        axes[1].set_xlabel(f"{col_name}")
        plt.suptitle(f"Visual Validation: {col_name} Processing")
        plt.tight_layout()
        save_fig(f"scaled_{col_name}", name)


def fit_model(scaled, k, categorical_features):
    """KMeans for numeric data, KPrototypes when there are categorical features."""
    if categorical_features:
        first_cat = len(scaled.columns) - len(categorical_features)
        model = KPrototypes(n_clusters=k, n_init=5, random_state=42)
        labels = model.fit_predict(
            scaled.to_numpy(dtype=object),
            categorical=list(range(first_cat, len(scaled.columns))),
        )
    else:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
    return model, labels


def find_k(df, features, name, categorical_features=None, max_k=10):
    """Step 1: elbow plot, to choose the number of clusters."""
    categorical_features = categorical_features or []
    scaled, numeric = prepare(df, features, categorical_features)
    plot_scaled(df, scaled, numeric, name)
    ks = list(range(2, max_k + 1))
    scores = []
    for k in ks:
        model, _ = fit_model(scaled, k, categorical_features)
        scores.append(model.cost_ if categorical_features else model.inertia_)
    plt.figure(figsize=(7, 4))
    plt.plot(ks, scores, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Cost")
    plt.title("Elbow method")
    save_fig("elbow", name)


def gower_distance(data, numeric, categorical):
    """Distance for mixed data: numeric = |a-b| / range, categorical = 0 if equal else 1."""
    total = np.zeros((len(data), len(data)), dtype=np.float32)
    for f in numeric:
        x = data[f].to_numpy(dtype=float)
        low, high = np.percentile(x, [1, 99])  # robust range, ignores extreme outliers
        total += np.minimum(np.abs(x[:, None] - x[None, :]) / ((high - low) or 1), 1)
    for f in categorical:
        x = pd.factorize(data[f])[0]
        total += x[:, None] != x[None, :]
    return total / (len(numeric) + len(categorical))


def silhouette_k(
    df, features, name, categorical_features=None, max_k=8, sample_size=3000
):
    """Optional step: silhouette score for each k (higher is better)."""
    categorical_features = categorical_features or []
    scaled, numeric = prepare(df, features, categorical_features)

    # The score is measured on a random sample of rows, to keep it fast
    rows = np.random.RandomState(42).choice(
        len(scaled), min(sample_size, len(scaled)), replace=False
    )
    sample = scaled.iloc[rows]
    if categorical_features:
        distances = gower_distance(sample, numeric, categorical_features)

    ks = list(range(2, max_k + 1))
    scores = []
    for k in ks:
        _, labels = fit_model(scaled, k, categorical_features)
        if categorical_features:
            scores.append(
                silhouette_score(distances, labels[rows], metric="precomputed")
            )
        else:
            scores.append(silhouette_score(sample, labels[rows]))
        print(f"k={k}: silhouette = {scores[-1]:.3f}", flush=True)

    best_k = ks[int(np.argmax(scores))]
    plt.figure(figsize=(7, 4))
    plt.plot(ks, scores, marker="o")
    plt.axvline(best_k, color="red", linestyle="--", label=f"best k = {best_k}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette score")
    plt.legend()
    save_fig("silhouette", name)
    return dict(zip(ks, scores))


def make_clusters(df, features, name, n_clusters, categorical_features=None):
    """Step 2: build the clusters, describe them and save the plots."""
    categorical_features = categorical_features or []
    scaled, numeric = prepare(df, features, categorical_features)
    _, labels = fit_model(scaled, n_clusters, categorical_features)

    result = df[features].copy()
    result["label"] = labels
    cluster = result["label"].astype(str)

    agg = {f: "mean" for f in numeric}
    agg.update({f: (lambda s: s.mode()[0]) for f in categorical_features})
    profile = result.groupby("label").agg(agg).T

    for f in numeric:
        plt.figure(figsize=(7, 4))
        sns.histplot(data=result, x=f, hue=cluster, bins=20, alpha=0.5)
        plt.title(f"{f} by cluster")
        save_fig(f"hist_{f}", name)
    for f in categorical_features:
        plt.figure(figsize=(7, 4))
        sns.countplot(data=result, x=f, hue=cluster)
        plt.title(f"{f} by cluster")
        save_fig(f"count_{f}", name)

    centers = result.groupby("label")[numeric].mean()
    for a, b in itertools.combinations(numeric, 2):
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=result, x=a, y=b, hue=cluster, alpha=0.6)
        plt.scatter(centers[a], centers[b], c="black", marker="X", s=200)
        plt.title(f"{a} vs {b}")
        save_fig(f"scatter_{a}_vs_{b}", name)

    return result, profile


# ----------------------------------------------------------------------------
# FIT / PREDICT (to reuse the clusters on the test set)
# ----------------------------------------------------------------------------
def fit_clusters(df, features, n_clusters, categorical_features=None):
    """Fit the scaler + clustering model on the TRAINING data and return everything in a dict
    (no plots), ready to be saved with joblib and reused on the test set.

    Uses the same fit_model / same parameters as make_clusters, so the
    training labels are identical to the ones seen in the notebook."""
    categorical_features = categorical_features or []
    numeric = [f for f in features if f not in categorical_features]

    scaler = MinMaxScaler().fit(df[numeric])
    scaled = df[features].copy()
    scaled[numeric] = scaler.transform(df[numeric])
    scaled = scaled[numeric + categorical_features]

    model, labels = fit_model(scaled, n_clusters, categorical_features)
    return {
        "features": list(features),
        "numeric": numeric,
        "categorical": list(categorical_features),
        "scaler": scaler,
        "model": model,
        "train_labels": labels,
    }


def predict_clusters(df, artefact):
    """Assign clusters to new data using the ALREADY trained scaler and model
    (never refits)."""
    numeric = artefact["numeric"]
    categorical = artefact["categorical"]

    scaled = df[artefact["features"]].copy()
    scaled[numeric] = artefact["scaler"].transform(df[numeric])
    scaled = scaled[numeric + categorical]

    if categorical:
        first_cat = len(scaled.columns) - len(categorical)
        return artefact["model"].predict(
            scaled.to_numpy(dtype=object),
            categorical=list(range(first_cat, len(scaled.columns))),
        )
    return artefact["model"].predict(scaled)
