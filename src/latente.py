"""
Espacio latente y recuperación (UD8).

Entrena un AE y un VAE, genera embeddings del catalogo, busca el Top-5 de
prendas similares con distancia coseno, calcula Recall@5 y exporta t-SNE.

Para probarlo, usar:  python src/latente.py [--epocas 20] [--lote 64] [--lr 1e-3]
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Rutas del repo
RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
SALIDA = RAIZ / "artifacts" / "latente"   # pesos, índice y metricas
FIGURAS = RAIZ / "figures"

# Nombres de columnas de catalogo.csv
COL_ID, COL_RUTA, COL_CLASE, COL_SPLIT = "id", "ruta", "clase", "split"

SEMILLA = 42          # la misma semilla del equipo, para reproducir cifras
TAM_IMG = 64          # las imagenes se redimensionan a 64x64
DIM_LATENTE = 64      # tamano del vector latente
K = 5                 # Top-5
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(s=SEMILLA):
    """Fija todas las fuentes de azar para que las corridas se puedan repetir."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)