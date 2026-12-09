"""Rol 2 - Clasificación de imágenes del catálogo.

Contiene:
  - CatalogoDataset: lee data/catalogo.csv, filtra por split y abre cada imagen.
  - transformaciones(): 64x64 + augmentation (flip y rotación leve) solo en train.
  - CNN: red convolucional pequeña con 8 salidas (una por clase).
  - gradcam(): mapa de calor que muestra qué zonas de la imagen usó la CNN.
  - prueba_formas(): comprueba que las formas de entrada y salida son las esperadas.

Uso rápido:  python src/vision.py   (corre la prueba de formas)
"""

import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CATALOGO = RAIZ / "data" / "catalogo.csv"
RUTA_CLASES = RAIZ / "data" / "clases.json"

TAM_IMAGEN = 64
N_CLASES = 8
MEDIA = (0.5, 0.5, 0.5)
DESV = (0.5, 0.5, 0.5)

# Usa la GPU si existe (por ejemplo en Colab); si no, la CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def nombres_clases():
    """Lista de clases en el orden de 'etiqueta' (0..7)."""
    with open(RUTA_CLASES, encoding="utf-8") as f:
        return json.load(f)["clases"]


# 1. TRANSFORMACIONES
def transformaciones(split):
    pasos = [transforms.Resize((TAM_IMAGEN, TAM_IMAGEN))]
    if split == "train":
        pasos += [
            transforms.RandomHorizontalFlip(p=0.5),
            # fill=255: las fotos tienen fondo blanco, así las esquinas no quedan negras
            transforms.RandomRotation(degrees=10, fill=255),
        ]
    pasos += [transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)]
    return transforms.Compose(pasos)


# 2. DATASET
class CatalogoDataset(Dataset):
    """Imágenes de un split del catálogo. Devuelve (imagen [3,64,64], etiqueta)."""

    def __init__(self, split, ruta_catalogo=RUTA_CATALOGO, transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split debe ser train, val o test (llegó '{split}')")
        catalogo = pd.read_csv(ruta_catalogo)
        self.df = catalogo[catalogo["split"] == split].reset_index(drop=True)
        self.split = split
        self.transform = transform if transform is not None else transformaciones(split)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        fila = self.df.iloc[i]
        # Algunas imágenes vienen en escala de grises o con paleta: se pasan a RGB.
        imagen = Image.open(RAIZ / fila["ruta"]).convert("RGB")
        return self.transform(imagen), int(fila["etiqueta"])


def cargadores(tam_lote=64, num_workers=0):
    """DataLoaders de train (barajado), val y test."""
    return {
        split: DataLoader(CatalogoDataset(split), batch_size=tam_lote,
                          shuffle=(split == "train"), num_workers=num_workers)
        for split in ("train", "val", "test")
    }


# 3. CNN
def bloque(entrada, salida):
    """conv -> batchnorm -> relu -> maxpool (divide el tamaño entre 2)."""
    return nn.Sequential(
        nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
        nn.BatchNorm2d(salida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """3x64x64 -> 32x32x32 -> 64x16x16 -> 128x8x8 -> promedio global 128 -> 8 logits.

    Se usa promedio global (AdaptiveAvgPool) en vez de aplanar 128*8*8:
    baja de ~1.1M a ~95k parámetros (menos sobreajuste con ~2,800 imágenes)
    y hace que Grad-CAM sea fiable, porque cada canal aporta igual en toda la imagen.
    """

    def __init__(self, n_clases=N_CLASES):
        super().__init__()
        self.features = nn.Sequential(
            bloque(3, 32),     # 64 -> 32
            bloque(32, 64),    # 32 -> 16
            bloque(64, 128),   # 16 -> 8
        )
        self.clasificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # promedio global: 128x8x8 -> 128
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_clases),
        )

    def forward(self, x):
        return self.clasificador(self.features(x))


# 4. GRAD-CAM
def gradcam(modelo, imagen, clase=None):
    """Grad-CAM sobre el último bloque convolucional (antes de su MaxPool).

    imagen: tensor [3,64,64] ya normalizado (como sale del Dataset).
    clase:  clase a explicar; si es None se usa la clase predicha.
    Devuelve (mapa [64,64] con valores 0..1, clase explicada, probabilidad).

    Idea: los gradientes de la clase respecto a los mapas de activación dicen
    cuánto importa cada canal; se promedian para obtener un peso por canal y
    se suma cada mapa multiplicado por su peso. ReLU deja solo lo que AUMENTA
    la puntuación de la clase.
    """
    modelo.eval()
    x = imagen.unsqueeze(0).to(next(modelo.parameters()).device)

    # Se recorre la red a mano para quedarse con las activaciones de 16x16:
    # bloque 1 -> bloque 2 -> (conv, batchnorm, relu) del bloque 3 -> maxpool -> clasificador
    bloque3 = modelo.features[2]
    h = modelo.features[1](modelo.features[0](x))
    activaciones = bloque3[:3](h)               # [1,128,16,16]
    activaciones.retain_grad()
    logits = modelo.clasificador(bloque3[3](activaciones))

    probs = logits.softmax(dim=1)[0]
    if clase is None:
        clase = int(probs.argmax())
    modelo.zero_grad()
    logits[0, clase].backward()

    pesos = activaciones.grad.mean(dim=(2, 3), keepdim=True)          # [1,128,1,1]
    mapa = F.relu((pesos * activaciones).sum(dim=1, keepdim=True))    # [1,1,16,16]
    mapa = F.interpolate(mapa, size=(TAM_IMAGEN, TAM_IMAGEN),
                         mode="bilinear", align_corners=False)[0, 0]
    mapa = mapa / (mapa.max() + 1e-8)
    return mapa.detach().cpu().numpy(), clase, float(probs[clase].detach())


def desnormalizar(imagen):
    """Tensor normalizado [3,H,W] -> arreglo [H,W,3] en 0..1 para dibujarlo."""
    media = torch.tensor(MEDIA).view(3, 1, 1)
    desv = torch.tensor(DESV).view(3, 1, 1)
    return (imagen.cpu() * desv + media).clamp(0, 1).permute(1, 2, 0).numpy()


# 5. PRUEBA DE FORMAS
def prueba_formas(tam_lote=4):
    """Comprueba formas con un tensor sintético y con un lote real de cada split."""
    modelo = CNN().eval()

    # a) Tensor sintético
    x = torch.randn(tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN)
    with torch.no_grad():
        y = modelo(x)
        f = modelo.features(x)
    assert f.shape == (tam_lote, 128, 8, 8), f"features: {tuple(f.shape)}"
    assert y.shape == (tam_lote, N_CLASES), f"salida: {tuple(y.shape)}"
    print(f"  Sintético: entrada {tuple(x.shape)} -> features {tuple(f.shape)} "
          f"-> salida {tuple(y.shape)}")

    # b) Lote real de cada split
    for split in ("train", "val", "test"):
        ds = CatalogoDataset(split)
        imgs, etiquetas = next(iter(DataLoader(ds, batch_size=tam_lote, shuffle=True)))
        assert imgs.shape == (tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN), tuple(imgs.shape)
        assert imgs.dtype == torch.float32
        assert etiquetas.dtype == torch.int64
        assert etiquetas.min() >= 0 and etiquetas.max() < N_CLASES
        with torch.no_grad():
            y = modelo(imgs)
        assert y.shape == (tam_lote, N_CLASES)
        print(f"  {split:5s}: {len(ds):4d} imágenes | lote {tuple(imgs.shape)} "
              f"rango [{imgs.min():.2f}, {imgs.max():.2f}] -> salida {tuple(y.shape)}")

    # c) Grad-CAM sobre la última imagen real
    mapa, clase, prob = gradcam(modelo, imgs[0])
    assert mapa.shape == (TAM_IMAGEN, TAM_IMAGEN), mapa.shape
    assert 0.0 <= mapa.min() and mapa.max() <= 1.0 + 1e-6
    print(f"  Grad-CAM: mapa {mapa.shape} | clase {clase} | prob {prob:.3f}")

    n_param = sum(p.numel() for p in modelo.parameters())
    print(f"  Parámetros de la CNN: {n_param:,}")
    print("  Prueba de formas OK")


if __name__ == "__main__":
    print("Prueba de formas")
    prueba_formas()
