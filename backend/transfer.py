import copy
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.models.convnext import CNBlock

from backend.vision import DEVICE, N_CLASES, RAIZ, CatalogoDataset, nombres_clases

CARPETA_MODELOS = RAIZ / "models"
TAM_IMAGEN = 128
MEDIA = (0.485, 0.456, 0.406)   # estadísticas de ImageNet, con las que se preentrenó ConvNeXt
DESV = (0.229, 0.224, 0.225)
R_LORA = 8
ALPHA_LORA = 16     # la corrección se multiplica por alpha / r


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
    return {
        split: DataLoader(CatalogoDataset(split, transform=transformaciones(split)),
                          batch_size=tam_lote, shuffle=(split == "train"),
                          num_workers=num_workers)
        for split in ("train", "val", "test")
    }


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


class LoRALinear(nn.Module):
    """Linear congelada W más una corrección de rango bajo: W x + (alpha / r) * B(A(x))."""

    def __init__(self, base, r=R_LORA, alpha=ALPHA_LORA):
        super().__init__()
        self.base = base
        self.escala = alpha / r
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.B.weight)   # al inicio la corrección es 0: el modelo no cambia

    def forward(self, x):
        return self.base(x) + self.escala * self.B(self.A(x))


def insertar_lora(modelo, r=R_LORA, alpha=ALPHA_LORA):
    """Envuelve con LoRA las dos Linear del MLP de cada bloque de ConvNeXt."""
    bloques = [m for m in modelo.modules() if isinstance(m, CNBlock)]
    for bloque in bloques:
        for i, capa in enumerate(list(bloque.block)):
            if isinstance(capa, nn.Linear):
                bloque.block[i] = LoRALinear(capa, r, alpha)
    return modelo


def descongelar(modelo, etapa):
    """Etapas acumulativas de ConvNeXt-Tiny: cabeza, último bloque y dos últimos grupos."""
    if etapa not in (1, 2, 3):
        raise ValueError("Etapa de descongelación desconocida")
    modelo.requires_grad_(False)
    modelo.classifier[2].requires_grad_(True)
    if etapa >= 2:
        modelo.features[-1].requires_grad_(True)
    if etapa == 3:
        modelo.features[-3:].requires_grad_(True)


def construir_variante(variante, r=R_LORA, alpha=ALPHA_LORA, *, preentrenado=True):
    if variante not in ("cabeza", "lora", "full", "gradual"):
        raise ValueError(f"Variante desconocida: {variante}")
    modelo = construir_modelo(preentrenado=preentrenado)
    if variante == "full":
        return modelo.requires_grad_(True)
    return insertar_lora(modelo, r, alpha) if variante == "lora" else modelo


def pesos_entrenables(modelo):
    return {n: p.detach().cpu().clone() for n, p in modelo.named_parameters() if p.requires_grad}


def guardar_checkpoint(modelo, variante, ruta, entrenamiento):
    """Guarda los parámetros entrenados y la configuración de la base."""
    torch.save({
        "variante": variante,
        "pesos": pesos_entrenables(modelo),
        "config": {
            "modelo_base": "convnext_tiny",
            "pesos_base": ConvNeXt_Tiny_Weights.IMAGENET1K_V1.name,
            "tam_imagen": TAM_IMAGEN,
            "media": MEDIA,
            "desv": DESV,
            "r": R_LORA,
            "alpha": ALPHA_LORA,
            "clases": nombres_clases(),
            **entrenamiento,
        },
    }, ruta)


def cargar_modelo(ruta):
    """Reconstruye el modelo de un checkpoint: ConvNeXt base más lo entrenado, en modo evaluación."""
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    variante = checkpoint["variante"]
    modelo = construir_variante(variante, config["r"], config["alpha"], preentrenado=variante != "full")
    if variante == "gradual":
        descongelar(modelo, config["etapa"])
    esperados = {n for n, p in modelo.named_parameters() if p.requires_grad}
    if set(checkpoint["pesos"]) != esperados:
        raise ValueError(f"Pesos incompletos o incompatibles para {variante}")
    modelo.load_state_dict(checkpoint["pesos"], strict=variante == "full")
    return modelo.to(DEVICE).eval()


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


def prueba_lora(tam_lote=4):
    """Comprueba que LoRA no altera la salida al inicio y que solo se entrenan cabeza y adaptadores."""
    base = construir_modelo().eval()
    lora = insertar_lora(copy.deepcopy(base)).eval()

    n_bloques = sum(isinstance(m, CNBlock) for m in lora.modules())
    n_adaptadas = sum(isinstance(m, LoRALinear) for m in lora.modules())
    assert n_adaptadas == 2 * n_bloques, f"capas adaptadas: {n_adaptadas}"
    print(f"  LoRA (r={R_LORA}): {n_adaptadas} capas adaptadas en {n_bloques} bloques")

    x = torch.randn(tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN)
    with torch.no_grad():
        assert torch.allclose(base(x), lora(x), atol=1e-5), "LoRA cambia la salida inicial"
    print("  Salida inicial igual a la del modelo con cabeza")

    entrenables = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert all(n.startswith("classifier.2") or n.endswith(("A.weight", "B.weight"))
               for n in entrenables), "hay pesos del backbone sin congelar"

    lora(x).sum().backward()
    assert all(p.grad.abs().sum() > 0 for n, p in lora.named_parameters()
               if n.endswith("B.weight")), "algún adaptador no recibe gradiente"

    n_entrenables, total = contar_parametros(lora)
    print(f"  Parámetros entrenables: {n_entrenables:,} de {total:,} "
          f"({100 * n_entrenables / total:.3f}%)")
    print("  Prueba de LoRA OK")


def prueba_checkpoint(tam_lote=4):
    modelo = construir_variante("lora").to(DEVICE).eval()
    for capa in modelo.modules():
        if isinstance(capa, LoRALinear):
            nn.init.normal_(capa.B.weight, std=0.02)

    x = torch.randn(tam_lote, 3, TAM_IMAGEN, TAM_IMAGEN, device=DEVICE)
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "prueba.pt"
        guardar_checkpoint(modelo, "lora", ruta, {})
        tam_kb = ruta.stat().st_size / 1024
        recargado = cargar_modelo(ruta)

    with torch.no_grad():
        assert torch.allclose(modelo(x), recargado(x), atol=1e-5), "el checkpoint no reproduce la salida"
    print(f"  Checkpoint de {tam_kb:,.0f} KB reproduce la salida del modelo")
    print("  Prueba de checkpoint OK")


if __name__ == "__main__":
    print("Prueba de formas (ConvNeXt con cabeza)")
    prueba_formas()
    print("\nPrueba de LoRA")
    prueba_lora()
    print("\nPrueba de checkpoint")
    prueba_checkpoint()
