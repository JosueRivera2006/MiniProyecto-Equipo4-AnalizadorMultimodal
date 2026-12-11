"""CNN y Grad-CAM. Ejecutá python -m backend.vision para comprobar las formas."""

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
RUTA_CHECKPOINT = RAIZ / "models" / "cnn.pt"

TAM_IMAGEN = 64
N_CLASES = 8
MEDIA = (0.5, 0.5, 0.5)
DESV = (0.5, 0.5, 0.5)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def nombres_clases():
    """Lista de clases en el orden de 'etiqueta' (0..7)."""
    with open(RUTA_CLASES, encoding="utf-8") as f:
        return json.load(f)["clases"]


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
    return {
        split: DataLoader(CatalogoDataset(split), batch_size=tam_lote,
                          shuffle=(split == "train"), num_workers=num_workers)
        for split in ("train", "val", "test")
    }


def bloque(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
        nn.BatchNorm2d(salida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """El promedio global reduce los parámetros del clasificador."""

    def __init__(self, n_clases=N_CLASES):
        super().__init__()
        self.features = nn.Sequential(
            bloque(3, 32),
            bloque(32, 64),
            bloque(64, 128),
        )
        self.clasificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_clases),
        )

    def forward(self, x):
        return self.clasificador(self.features(x))


def gradcam(modelo, imagen, clase=None):
    """Calcula Grad-CAM con las activaciones previas al último MaxPool.

    Recibe una imagen normalizada [3, 64, 64]. Si clase es None, usa la
    predicción. Devuelve el mapa [64, 64] en [0, 1], la clase y su probabilidad.
    """
    modelo.eval()
    x = imagen.unsqueeze(0).to(next(modelo.parameters()).device)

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


def guardar_checkpoint(modelo, ruta=RUTA_CHECKPOINT, config=None):
    """Guarda pesos, orden de clases y configuración de la corrida."""
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "estado": modelo.state_dict(),
        "clases": nombres_clases(),
        "tam_imagen": TAM_IMAGEN,
        "config": config or {},
    }, ruta)


def cargar_cnn(ruta=RUTA_CHECKPOINT):
    """Devuelve la CNN entrenada en modo evaluación."""
    datos = torch.load(ruta, map_location=DEVICE)
    modelo = CNN(n_clases=len(datos["clases"])).to(DEVICE)
    modelo.load_state_dict(datos["estado"])
    return modelo.eval()


def predecir(modelo, imagen):
    """Recibe una imagen PIL y devuelve un dict con clase, probabilidad y mapa Grad-CAM."""
    x = transformaciones("test")(imagen.convert("RGB"))
    mapa, clase, prob = gradcam(modelo, x)
    return {"clase": nombres_clases()[clase], "etiqueta": clase,
            "probabilidad": prob, "gradcam": mapa}


if __name__ == "__main__":
    print("Prueba de formas")
    prueba_formas()
