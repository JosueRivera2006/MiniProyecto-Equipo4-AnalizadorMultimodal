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

def cargar_catalogo():
    """Lee data/catalogo.csv y data/clases.json."""
    catalogo = pd.read_csv(DATA / "catalogo.csv")
    with open(DATA / "clases.json", encoding="utf-8") as f:
        clases = json.load(f)

    # clases.json puede venir como lista ["Camisa", "Zapato", ...] o como diccionario {"Camisa": 0, "Zapato": 1, ...}
    if isinstance(clases, dict):
        clase_a_idx = {c: int(i) for c, i in clases.items()}
    else:
        clase_a_idx = {c: i for i, c in enumerate(clases)}

    # catalogo.csv ya trae 'etiqueta' solo se verifica, que coincida con el orden de clases.json
    esperada = catalogo[COL_CLASE].map(clase_a_idx)
    assert esperada.notna().all(), "Hay clases en catalogo.csv que no están en clases.json"
    distintas = (esperada.astype(int) != catalogo["etiqueta"]).sum()
    assert distintas == 0, f"{distintas} filas tienen 'etiqueta' distinta a clases.json"
    catalogo["etiqueta"] = catalogo["etiqueta"].astype(int)
    return catalogo, clase_a_idx


def resolver_ruta(ruta):
    """Acepta rutas absolutas, relativas a la raíz del repo o relativas a data/."""
    ruta = Path(ruta)
    if ruta.is_absolute():
        return ruta
    return RAIZ / ruta if (RAIZ / ruta).exists() else DATA / ruta


def imagen_a_tensor(img):
    """PIL -> tensor 3xTAM_IMGxTAM_IMG con valores en [0, 1]."""
    img = img.convert("RGB").resize((TAM_IMG, TAM_IMG))
    x = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(x).permute(2, 0, 1)    # HWC -> CHW


class Prendas(Dataset):
    """Devuelve (imagen, etiqueta) para cada fila del catálogo."""

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        fila = self.df.iloc[i]
        img = Image.open(resolver_ruta(fila[COL_RUTA]))
        return imagen_a_tensor(img), int(fila["etiqueta"])


def cargador(df, tam_lote, mezclar):
    return DataLoader(Prendas(df), batch_size=tam_lote, shuffle=mezclar, num_workers=0)

def codificador():
    """3x64x64 -> 128x8x8 -> vector de 8192."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),     # 32x32x32
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 64x16x16
        nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),   # 128x8x8
        nn.Flatten(),
    )


def decodificador():
    """Vector latente -> imagen 3x64x64 con valores en [0, 1]."""
    return nn.Sequential(
        nn.Linear(DIM_LATENTE, 128 * 8 * 8), nn.ReLU(),
        nn.Unflatten(1, (128, 8, 8)),
        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),   # 64x16x16
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),    # 32x32x32
        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),  # 3x64x64
    )


class AE(nn.Module):
    """Autoencoder clasico: la imagen se comprime a un vector z y se reconstruye."""

    def __init__(self):
        super().__init__()
        self.enc = codificador()
        self.a_latente = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.dec = decodificador()

    def codificar(self, x):
        return self.a_latente(self.enc(x))

    def forward(self, x):
        z = self.codificar(x)
        return self.dec(z), z


class VAE(nn.Module):
    """Autoencoder variacional: el codificador produce media (mu) y log-varianza."""

    def __init__(self):
        super().__init__()
        self.enc = codificador()
        self.mu = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.logvar = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.dec = decodificador()

    def codificar(self, x):
        # Para buscar similares se usa la media: es determinista y estable
        return self.mu(self.enc(x))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        # Truco de reparametrización: z = mu + sigma * ruido
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(z), mu, logvar