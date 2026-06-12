"""Outils de visualisation pour les signaux ECG et les images 2D dérivées."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_signal_with_annotations(signal: np.ndarray, fs: float, annotation, title: str = "Signal ECG brut"):
    """Trace un signal ECG et, si disponible, superpose ses annotations."""

    times = np.arange(len(signal)) / float(fs)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(times, signal, lw=0.8)
    if annotation is not None and getattr(annotation, "sample", None) is not None:
        samples = annotation.sample
        symbols = getattr(annotation, "symbol", [None] * len(samples))
        valid_samples = [int(sample) for sample in samples if int(sample) < len(signal)]
        if valid_samples:
            ax.scatter(np.array(valid_samples) / fs, signal[valid_samples], c="red", s=10)
        for index, sample in enumerate(valid_samples[:50]):
            if index < len(symbols) and symbols[index] is not None:
                ax.text(sample / fs, signal[sample], symbols[index], color="red", fontsize=8)

    ax.set_xlabel("Temps (s)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_ecg_signal(signal: np.ndarray, fs: float, title: str = "Signal ECG 20 secondes"):
    """Trace un signal ECG 1D complet sans annotations."""

    times = np.arange(len(signal)) / float(fs)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(times, signal, lw=0.9, color="navy")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_fragment(fragment: np.ndarray, fs: float, title: str = "Fragment P-QRS-T"):
    """Trace un fragment ECG individuel et renvoie la figure associée."""

    times = np.arange(len(fragment)) / float(fs)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(times, fragment, lw=1)
    ax.set_xlabel("Temps (s)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_pca_scree(pca, title: str = "Courbe de variance expliquée"):
    """Affiche la variance expliquée par composante pour une ACP."""

    var = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=list(range(1, len(var) + 1)), y=var, color="steelblue", ax=ax)
    ax.set_xlabel("Composante")
    ax.set_ylabel("Part de variance expliquée")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_pca_scatter(X_pca, y, title: str = "Nuage ACP (2 premières composantes)"):
    """Trace un nuage de points des deux premières composantes principales."""

    df = pd.DataFrame({"pc1": X_pca[:, 0], "pc2": X_pca[:, 1], "label": y})
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(data=df, x="pc1", y="pc2", hue="label", legend=False, palette="tab20", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_signal_and_image(signal: np.ndarray, fs: float, image_array: np.ndarray, title: str):
    """
    Génère un graphique éducatif affichant le signal 1D de 20 secondes en haut,
    et sa transformation en spectrogramme 2D en bas.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Trace du signal 1D
    times = np.arange(len(signal)) / float(fs)
    ax1.plot(times, signal, color="navy", lw=1)
    ax1.set_title(f"1. Signal ECG original filtré (20 secondes) - {title}")
    ax1.set_xlabel("Temps (s)")
    ax1.set_ylabel("Amplitude")
    
    # Trace de l'image 2D
    ax2.imshow(image_array)
    ax2.set_title("2. Image 2D générée (Spectrogramme RVB 224x224)")
    ax2.axis('off')
    
    fig.tight_layout()
    return fig
