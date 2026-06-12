"""Traitement du signal ECG et conversion vers des images 2D standardisées."""

from __future__ import annotations
from typing import Tuple, Optional, List
import numpy as np
from PIL import Image
from scipy.signal import butter, filtfilt

from config import FILTER_HIGHCUT, FILTER_LOWCUT, FILTER_ORDER


def _as_float_array(signal: np.ndarray) -> np.ndarray:
    """Convertit proprement une entrée en vecteur flottant 1D."""

    array = np.asarray(signal, dtype=float)
    if array.ndim != 1:
        raise ValueError("Le signal ECG doit être un tableau 1D.")
    return array


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Centre et réduit le signal pour stabiliser la conversion spectrale."""

    array = _as_float_array(signal)
    mean_value = float(np.mean(array))
    std_value = float(np.std(array))
    if std_value == 0.0:
        return array - mean_value
    return (array - mean_value) / std_value


def extract_fragments(signal: np.ndarray, annotation, pre: int = 80, post: int = 170) -> List[np.ndarray]:
    """Extrait des fragments autour des annotations pour compatibilité ascendante."""

    fragments: List[np.ndarray] = []
    if annotation is None or getattr(annotation, "sample", None) is None:
        return fragments

    array = _as_float_array(signal)
    samples = annotation.sample
    symbols = getattr(annotation, "symbol", [None] * len(samples))

    for index, sample in enumerate(samples):
        symbol = symbols[index] if index < len(symbols) else None
        if isinstance(symbol, str) and symbol.lower() == "t":
            continue

        start = int(sample) - pre
        end = int(sample) + post
        if start >= 0 and end <= len(array):
            fragments.append(array[start:end].astype(float))

    return fragments


def fragments_to_image(fragments: List[np.ndarray], target_size: Tuple[int, int] = (224, 224)) -> Optional[np.ndarray]:
    """
    Convertit une liste de fragments 1D en une image 2D (Stacked Beat Image).
    Chaque fragment devient une ligne, puis l'image est redimensionnée et 
    convertie en 3 canaux (RVB) pour être compatible avec les CNN pré-entraînés.
    """
    if not fragments:
        return None

    # Empilement vertical des fragments (N_fragments x Longueur_fragment)
    stacked_matrix = np.vstack(fragments)

    # Normalisation des valeurs pour obtenir des pixels entre 0 et 255
    img_uint8 = _scale_to_uint8(stacked_matrix)

    # Conversion en objet Image PIL pour faciliter le redimensionnement
    img_pil = Image.fromarray(img_uint8, mode='L')
    
    # Redimensionnement à la taille attendue par le modèle (ex: 224x224)
    img_resized = img_pil.resize(target_size, Image.BILINEAR)

    # Duplication du canal gris sur 3 canaux pour simuler une image RVB
    img_rgb = Image.merge("RGB", (img_resized, img_resized, img_resized))

    return np.array(img_rgb)


def remove_baseline_wander(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Applique un filtre passe-bande Butterworth pour supprimer la dérive de base 
    et les bruits haute fréquence (mouvements, respiration).
    """
    array = np.asarray(signal, dtype=float)
    nyquist = 0.5 * fs
    low = max(FILTER_LOWCUT / nyquist, 1e-4)
    high = min(FILTER_HIGHCUT / nyquist, 0.99)
    
    b, a = butter(FILTER_ORDER, [low, high], btype="bandpass")
    return filtfilt(b, a, array)


def _scale_to_uint8(matrix: np.ndarray) -> np.ndarray:
    """
    Normalise une matrice mathématique sur l'intervalle [0, 255] 
    pour la convertir en pixels d'image.
    """
    array = np.asarray(matrix, dtype=float)
    valid = array[np.isfinite(array)]
    
    if valid.size == 0:
        return np.zeros_like(array, dtype=np.uint8)

    low = float(np.percentile(valid, 1))
    high = float(np.percentile(valid, 99))
    
    if high <= low:
        low, high = float(np.min(valid)), float(np.max(valid))

    clipped = np.clip(array, low, high)
    normalized = (clipped - low) / (high - low + 1e-8)
    return np.uint8(np.round(normalized * 255.0))

def signal_to_image(signal: np.ndarray, fs: float, target_size: Tuple[int, int] = (224, 224)) -> Optional[np.ndarray]:
    """
    Transforme les 20 secondes de signal ECG 1D en une image 2D (Spectrogramme).
    Le spectrogramme capture la distribution des fréquences cardiaques dans le temps,
    créant une "texture" visuelle unique pour le CNN.
    """
    if len(signal) == 0:
        return None

    # Calcul du spectrogramme (temps vs fréquence vs intensité)
    f_freqs, t_times, Sxx = spectrogram(signal, fs=fs, nperseg=128, noverlap=64)

    # Passage en échelle logarithmique pour mieux visualiser les contrastes
    Sxx_log = 10 * np.log10(Sxx + 1e-10)

    # Conversion en pixels [0-255]
    img_uint8 = _scale_to_uint8(Sxx_log)

    # Conversion en image PIL, redimensionnement et création des 3 canaux (RVB)
    img_pil = Image.fromarray(img_uint8, mode='L')
    img_resized = img_pil.resize(target_size, Image.BILINEAR)
    img_rgb = Image.merge("RGB", (img_resized, img_resized, img_resized))

    return np.array(img_rgb)