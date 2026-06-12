"""Module de chargement et de structuration des données ECG."""

from __future__ import annotations
from dataclasses import dataclass
import os
from typing import List, Optional
import numpy as np
import wfdb

from config import DATA_DIR, ECG_DURATION_SECONDS


@dataclass
class ECGRecord:
    """
    Structure de données représentant un enregistrement ECG.
    Contient le signal brut, les métadonnées, et facilitera le passage au format image.
    """
    dataset: str
    person_id: str
    record_name: str
    sampling_rate: float
    signals: List[np.ndarray]
    signal_names: List[str]
    annotation: Optional[object] = None

    @property
    def label(self) -> int:
        """
        Extrait l'identifiant du patient (1 à 90) à partir du nom de dossier 'Person_XX',
        et le convertit en étiquette de classe commençant à 0 pour le réseau de neurones.
        """
        try:
            return int(self.person_id.split("_")[1]) - 1
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Impossible de déduire l'étiquette depuis {self.person_id}") from exc


class ECGLoader:
    """
    Gestionnaire de chargement des fichiers WFDB du jeu de données `ecgiddb`.
    """

    def __init__(self, data_dir: str = DATA_DIR, dataset: str = "ecgiddb"):
        self.data_dir = data_dir
        self.dataset = dataset
        self.dataset_path = os.path.join(self.data_dir, self.dataset)

    def iter_person_folders(self):
        """Parcourt le dossier de données et retourne les dossiers des patients."""
        for name in sorted(os.listdir(self.dataset_path)):
            path = os.path.join(self.dataset_path, name)
            if os.path.isdir(path) and name.startswith("Person_"):
                yield name

    def iter_records(self):
        """Génère les identifiants complets de chaque enregistrement (ex: Person_01/rec_1)."""
        for person in self.iter_person_folders():
            person_path = os.path.join(self.dataset_path, person)
            for hea in sorted(os.listdir(person_path)):
                if hea.endswith('.hea'):
                    rec_name = hea.replace('.hea', '')
                    yield f"{person}/{rec_name}"

    def load_record(self, record_id: str, duration_seconds: Optional[float] = ECG_DURATION_SECONDS) -> ECGRecord:
        """
        Charge un enregistrement WFDB complet.
        Utilise un bloc try/except robuste pour ignorer les fichiers corrompus.
        """
        record_path = os.path.join(self.dataset_path, record_id)

        try:
            wfdb_rec = wfdb.rdrecord(record_path, sampfrom=0, sampto=None)
        except Exception as exc:
            raise FileNotFoundError(f"Impossible de lire le fichier {record_id} : {exc}") from exc

        fs = float(wfdb_rec.fs)
        p_signal = wfdb_rec.p_signal

        signals = []
        signal_names = []
        if p_signal is not None:
            for i in range(p_signal.shape[1]):
                signals.append(np.asarray(p_signal[:, i], dtype=float))
                name = wfdb_rec.sig_name[i] if hasattr(wfdb_rec, 'sig_name') else f"chan_{i}"
                signal_names.append(name)

        person_id, record_name = record_id.split('/')

        rec = ECGRecord(
            dataset=self.dataset,
            person_id=person_id,
            record_name=record_name,
            sampling_rate=fs,
            signals=signals,
            signal_names=signal_names
        )

        # Tronque le signal à la durée demandée (20 secondes)
        if duration_seconds is not None and len(signals) > 0:
            num_samples = int(min(duration_seconds * fs, signals[0].shape[0]))
            rec.signals = [s[:num_samples] for s in rec.signals]

        return rec