"""Modelos AE/VAE y recuperación de prendas por similitud."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
PESOS = RAIZ / "models" / "latente"
INDICE = RAIZ / "backend" / "latente"

COL_ID, COL_RUTA, COL_CLASE, COL_SPLIT = "id", "ruta", "clase", "split"

SEMILLA = 42
TAM_IMG = 64
DIM_LATENTE = 64
K = 5
N_CLASES = 8          # clases del catalogo (clases.json)
DIM_RUIDO = 100       # tamano del ruido de entrada del generador de la cGAN
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_catalogo():
    catalogo = pd.read_csv(DATA / "catalogo.csv")
    pares = catalogo[[COL_CLASE, "etiqueta"]].drop_duplicates()
    repetidas = pares[COL_CLASE][pares[COL_CLASE].duplicated()].tolist()
    assert not repetidas, f"Estas clases tienen más de una etiqueta: {repetidas}"
    catalogo["etiqueta"] = catalogo["etiqueta"].astype(int)
    clase_a_idx = dict(zip(pares[COL_CLASE], pares["etiqueta"].astype(int)))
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

class Generador(nn.Module):
    """cGAN: ruido + clase -> imagen 3x64x64 de esa clase."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N_CLASES, DIM_RUIDO)      # la clase se vuelve un vector
        self.red = nn.Sequential(
            nn.Linear(DIM_RUIDO * 2, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, ruido, etiquetas):
        return self.red(torch.cat([ruido, self.emb(etiquetas)], dim=1))


class Discriminador(nn.Module):
    """cGAN: (imagen, clase) -> logit de 'real' o 'falsa'."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N_CLASES, TAM_IMG * TAM_IMG)   # la clase entra como un canal extra
        self.red = nn.Sequential(
            nn.Conv2d(4, 32, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(128 * 8 * 8, 1),
        )

    def forward(self, x, etiquetas):
        mapa = self.emb(etiquetas).view(-1, 1, TAM_IMG, TAM_IMG)
        return self.red(torch.cat([x, mapa], dim=1))

def top_k(Z_consulta, Z_galeria, k=K):
    """Para cada consulta, índices de las k prendas de la galeria mas parecidas (coseno)."""
    similitud = Z_consulta @ Z_galeria.T              # coseno, porque están normalizados
    idx = np.argsort(-similitud, axis=1)[:, :k]
    return idx, np.take_along_axis(similitud, idx, axis=1)


def cargar_indice():
    """Carga el modelo y el índice generados por experiments.entrenar_latente."""
    with open(INDICE / "elegido.json", encoding="utf-8") as f:
        nombre = json.load(f)["modelo"]
    modelo = (VAE() if nombre == "vae" else AE()).to(DISPOSITIVO)
    modelo.load_state_dict(torch.load(PESOS / f"{nombre}.pt", map_location=DISPOSITIVO))
    modelo.eval()
    Z_galeria = np.load(INDICE / "embeddings_galeria.npy")
    ids_galeria = pd.read_csv(INDICE / "ids_galeria.csv")
    return modelo, Z_galeria, ids_galeria


@torch.no_grad()
def buscar_similares(img_pil, modelo, Z_galeria, ids_galeria, k=K):
    """Recibe una imagen PIL y devuelve un DataFrame con los k IDs mas parecidos."""
    x = imagen_a_tensor(img_pil).unsqueeze(0).to(DISPOSITIVO)
    z = modelo.codificar(x).cpu().numpy()
    z = z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-8)
    idx, sim = top_k(z, Z_galeria, k)
    resultado = ids_galeria.iloc[idx[0]].copy()
    resultado["similitud"] = sim[0]
    return resultado
