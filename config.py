import os

# Chemins des dossiers (Assure-toi que le dossier data/ecgiddb existe)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
IMAGES_DIR = os.path.join(os.path.dirname(__file__), "images")
OUTPUT_DIR = os.path.dirname(__file__)

# Paramètres généraux
ECG_DURATION_SECONDS = 20.0
RANDOM_STATE = 42
NUM_PATIENTS = 90

# Paramètres pour les images 2D (Standard pour ResNet18)
IMAGE_SIZE = (224, 224)

# Paramètres d'entraînement Deep Learning (PyTorch)
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3

# Paramètres du filtre de signal
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 40.0
FILTER_ORDER = 4
