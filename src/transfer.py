import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from vision import N_CLASES, CatalogoDataset

TAM_IMAGEN = 128
MEDIA = (0.485, 0.456, 0.406)   # estadísticas de ImageNet, con las que se preentrenó ConvNeXt
DESV = (0.229, 0.224, 0.225)


# datos
def transformaciones(split):
    """Mismo aumento de datos que la CNN, para que la comparación sea justa."""
    pasos = [transforms.Resize((TAM_IMAGEN, TAM_IMAGEN))]
    if split == "train":
        pasos += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10, fill=255),
        ]
    pasos += [transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)]
    return transforms.Compose(pasos)


def cargadores(tam_lote=32, num_workers=0):
    """DataLoaders de train (barajado), val y test sobre el mismo catálogo del equipo."""
    return {
        split: DataLoader(CatalogoDataset(split, transform=transformaciones(split)),
                          batch_size=tam_lote, shuffle=(split == "train"),
                          num_workers=num_workers)
        for split in ("train", "val", "test")
    }


# modelo
def construir_modelo(n_clases=N_CLASES, preentrenado=True):
    """ConvNeXt-Tiny con el backbone congelado y una cabeza nueva de n_clases."""
    pesos = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if preentrenado else None
    modelo = convnext_tiny(weights=pesos)
    for p in modelo.parameters():
        p.requires_grad = False
    modelo.classifier[2] = nn.Linear(modelo.classifier[2].in_features, n_clases)
    return modelo


def contar_parametros(modelo):
    """Devuelve (parámetros entrenables, parámetros totales)."""
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    total = sum(p.numel() for p in modelo.parameters())
    return entrenables, total


# prueba de formas
def prueba_formas(tam_lote=4):
    """Comprueba la carga de pesos, las formas de entrada y salida y los parámetros entrenables."""
    modelo = construir_modelo().eval()

    x = torch.randn(tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN)
    with torch.no_grad():
        y = modelo(x)
    assert y.shape == (tam_lote, N_CLASES), f"salida: {tuple(y.shape)}"
    print(f"  Sintético: entrada {tuple(x.shape)} -> salida {tuple(y.shape)}")

    for split in ("train", "val", "test"):
        ds = CatalogoDataset(split, transform=transformaciones(split))
        imgs, etiquetas = next(iter(DataLoader(ds, batch_size=tam_lote, shuffle=True)))
        assert imgs.shape == (tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN), tuple(imgs.shape)
        assert etiquetas.min() >= 0 and etiquetas.max() < N_CLASES
        with torch.no_grad():
            y = modelo(imgs)
        assert y.shape == (tam_lote, N_CLASES)
        print(f"  {split:5s}: {len(ds):4d} imágenes | lote {tuple(imgs.shape)} "
              f"-> salida {tuple(y.shape)}")

    entrenables, total = contar_parametros(modelo)
    assert entrenables == sum(p.numel() for p in modelo.classifier[2].parameters())
    print(f"  Parámetros entrenables: {entrenables:,} de {total:,} "
          f"({100 * entrenables / total:.3f}%)")
    print("  Prueba de formas OK")


if __name__ == "__main__":
    print("Prueba de formas (ConvNeXt con cabeza)")
    prueba_formas()
