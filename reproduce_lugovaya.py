import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from ecg.loader import ECGLoader
from ecg.processing import remove_baseline_wander, extract_fragments
from ecg.visualize import plot_pca_scree, plot_pca_scatter, plot_signal_with_annotations
from config import PLOTS_DIR
import os


def load_ecg_id_dataset(dataset_name: str = "ecgiddb", duration_seconds: int = 10, pre: int = 80, post: int = 170):
    loader = ECGLoader(dataset=dataset_name)

    X = []
    Y = []
    record_map = []

    for record_id in loader.iter_records():
        try:
            rec = loader.load_record(record_id, duration_seconds=duration_seconds, read_annotation=True)
        except FileNotFoundError:
            continue

        # choisir le canal filtré si disponible (souvent le deuxième canal dans ecg-id)
        sig_idx = 1 if len(rec.signals) > 1 else 0
        signal = rec.signals[sig_idx]
        
        # pour le premier enregistrement, afficher le signal brut avec les annotations
        if len(X) == 0 and rec.annotation is not None and getattr(rec.annotation, 'sample', None) is not None:
            print(f"> Enregistrement d'exemple : {record_id}")
            print(f"> Durée : {duration_seconds} secondes")
            print(f"> Fréquence d'échantillonnage : {rec.sampling_rate} Hz")
            print(f"> Nombre d'annotations : {len(rec.annotation.sample)}")
            fig = plot_signal_with_annotations(signal, rec.sampling_rate, rec.annotation, title=f"ECG brut — {record_id}")
            fig.savefig(os.path.join(PLOTS_DIR, 'plot_raw_with_peaks.png'))
            plt.show(block=True)
            print(f"> Enregistré : {os.path.join(PLOTS_DIR, 'plot_raw_with_peaks.png')}\n")

        # supprimer la dérive de base (baseline wander)
        signal = remove_baseline_wander(signal, rec.sampling_rate)
        
        # pour le premier enregistrement, afficher le signal brut après correction de la ligne de base
        if len(X) == 0 and rec.annotation is not None and getattr(rec.annotation, 'sample', None) is not None:
            print(f"> Signal après correction de la ligne de base pour l'enregistrement d'exemple : {record_id}")
            fig = plot_signal_with_annotations(signal, rec.sampling_rate, rec.annotation, title=f"ECG après correction de la ligne de base — {record_id}")
            fig.savefig(os.path.join(PLOTS_DIR, 'plot_raw_after_baseline.png'))
            plt.show(block=True)
            print(f"> Enregistré : {os.path.join(PLOTS_DIR, 'plot_raw_after_baseline.png')}\n")

        fragments = extract_fragments(signal, rec.annotation, pre=pre, post=post)
        
        # pour le premier enregistrement, afficher sur une meme figure tous les fragments extraits surperposés, pour visualiser la variabilité
        if len(X) == 0 and len(fragments) > 0:
            print(f"> Fragments extraits pour l'enregistrement d'exemple : {record_id} (total : {len(fragments)})")
            fig, ax = plt.subplots(figsize=(12, 6))
            for frag in fragments:
                ax.plot(np.arange(len(frag)) / rec.sampling_rate, frag, alpha=0.5)
            ax.set_title(f"Fragments P-QRS-T superposés — {record_id}")
            ax.set_xlabel("Temps (s)")
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, 'plot_fragments_superposed.png'))
            plt.show(block=True)
            print(f"> Enregistré : {os.path.join(PLOTS_DIR, 'plot_fragments_superposed.png')}\n")
        
        for frag in fragments:
            # correction de la ligne de base (soustraction de la moyenne)
            frag = frag - np.mean(frag)
            X.append(frag)
            # déduire l'identifiant entier du patient à partir du dossier Person_XX
            pid = int(rec.person_id.split('_')[1])
            Y.append(pid)
            record_map.append(record_id)
        
        # pour le premier enregistrement, afficher sur une meme figure tous les fragments extraits surperposés après correction de la ligne de base, pour visualiser la variabilité
        if len(X) == len(fragments) and len(fragments) > 0:
            print(f"> Fragments après correction de la ligne de base pour l'enregistrement d'exemple : {record_id}")
            fig, ax = plt.subplots(figsize=(12, 6))
            for frag in X:
                ax.plot(np.arange(len(frag)) / rec.sampling_rate, frag, alpha=0.5)
            ax.set_title(f"Fragments P-QRS-T superposés après correction de la ligne de base — {record_id}")
            ax.set_xlabel("Temps (s)")
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, 'plot_fragments_superposed_after_baseline.png'))
            plt.show(block=True)
            print(f"> Enregistré : {os.path.join(PLOTS_DIR, 'plot_fragments_superposed_after_baseline.png')}\n")

    X = np.array(X)
    Y = np.array(Y)

    stats = {
        'total_records': len(set(record_map)),
        'total_fragments': len(X),
        'total_patients': len(set(Y))
    }
    print(f"Extraction terminée ! {stats['total_fragments']} fragments pour {stats['total_patients']} patients ({stats['total_records']} enregistrements).")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    return X, Y


def run_lugovaya_pipeline(n_components: int = 30):
    print("\n" + "-" * 50)
    print("Étape 1 — Acquisition des données")
    print("Étape 2 — Pré-traitement")
    print("Étape 3 — Extraction des caractéristiques")
    X, Y = load_ecg_id_dataset()
    print(f"Forme de la matrice de données : X={X.shape} (nb_fragments x longueur_fragment), Y={Y.shape}")

    # tableau statistique rapide
    df_stats = pd.DataFrame({'label': Y})
    stats = df_stats['label'].value_counts().sort_index().rename_axis('patient').reset_index(name='fragments')
    print('\nFragments du jeu de données par patient (10 premiers) :')
    print(stats.head(10).to_string(index=False))

    # séparation entraînement/test
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42, stratify=Y)
    print(f"\n📊 Répartition entraînement/test : {len(X_train)} entraînement, {len(X_test)} test.")

    # PCA
    print("\n" + "-" * 50)
    print("Étape 4 — Réduction de l'espace des caractéristiques\n")
    print(f"Dimension : 250 -> {n_components}")

    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    fig_scree = plot_pca_scree(pca, title='Variance expliquée par l’ACP')
    fig_scree.savefig(os.path.join(PLOTS_DIR, 'pca_scree.png'))
    plt.show(block=True)
    print(f"Enregistré : {os.path.join(PLOTS_DIR, 'pca_scree.png')}")

    print('Ratio de variance expliquée (10 premières composantes) :', np.round(pca.explained_variance_ratio_[:10], 4))

    if X_train_pca.shape[1] >= 2:
        # Figure C : nuage ACP pour un échantillon de patients
        unique_patients = np.unique(Y_train)
        selected = unique_patients[:8]  # sélectionner jusqu'à 8 patients à visualiser
        mask = np.isin(Y_train, selected)
        fig_scatter = plot_pca_scatter(X_train_pca[mask, :2], Y_train[mask], title='ACP : CP1 contre CP2 (patients échantillon)')
        fig_scatter.savefig(os.path.join(PLOTS_DIR, 'pca_scatter_sample.png'))
        plt.show(block=True)
        print(f"Enregistré : {os.path.join(PLOTS_DIR, 'pca_scatter_sample.png')}")

    # LDA (classification linéaire discriminante)
    print("\n" + "-" * 50)
    print("Étape 5 — Classification\n")
    
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train_pca, Y_train)

    print('Entraînement terminé.')

    preds = lda.predict(X_test_pca)
    acc = accuracy_score(Y_test, preds)
    print('\n' + '-' * 50)
    print(f"🏆 Exactitude de l’identification : {acc * 100:.2f}%")

if __name__ == '__main__':
    print("🚀 Reproduction du pipeline de Lugovaya (2005)")
    run_lugovaya_pipeline()
