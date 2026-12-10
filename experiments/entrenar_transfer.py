import argparse
import time

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from backend.transfer import (
    CARPETA_MODELOS,
    cargadores,
    cargar_modelo,
    construir_variante,
    contar_parametros,
    guardar_checkpoint,
    pesos_entrenables,
)
from backend.vision import DEVICE, RAIZ

SEMILLA = 42
VARIANTES = ("cabeza", "lora")


def una_epoca(modelo, cargador, perdida_fn, optimizador):
    modelo.train()
    total, n = 0.0, 0
    for imgs, etiquetas in cargador:
        imgs, etiquetas = imgs.to(DEVICE), etiquetas.to(DEVICE)
        optimizador.zero_grad()
        perdida = perdida_fn(modelo(imgs), etiquetas)
        perdida.backward()
        optimizador.step()
        total += perdida.item() * len(etiquetas)
        n += len(etiquetas)
    return total / n


@torch.no_grad()
def evaluar(modelo, cargador, perdida_fn):
    modelo.eval()
    total, reales, predichas = 0.0, [], []
    for imgs, etiquetas in cargador:
        imgs, etiquetas = imgs.to(DEVICE), etiquetas.to(DEVICE)
        salida = modelo(imgs)
        total += perdida_fn(salida, etiquetas).item() * len(etiquetas)
        reales += etiquetas.tolist()
        predichas += salida.argmax(1).tolist()
    exactitud = accuracy_score(reales, predichas)
    f1 = f1_score(reales, predichas, average="macro")
    return total / len(reales), exactitud, f1


def entrenar(modelo, datos, perdida_fn, epocas, lr):
    """Entrena solo los parámetros libres y devuelve los pesos de la mejor época en validación."""
    libres = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.AdamW(libres, lr=lr)

    mejor_f1, mejor_epoca, mejores_pesos = -1.0, 0, None
    for epoca in range(1, epocas + 1):
        inicio = time.time()
        p_train = una_epoca(modelo, datos["train"], perdida_fn, optimizador)
        p_val, acc, f1 = evaluar(modelo, datos["val"], perdida_fn)
        print(f"  época {epoca} | train loss {p_train:.4f} | val loss {p_val:.4f} "
              f"| val acc {acc:.3f} | val F1 macro {f1:.3f} | {time.time() - inicio:.0f}s")
        if f1 > mejor_f1:
            mejor_f1, mejor_epoca, mejores_pesos = f1, epoca, pesos_entrenables(modelo)
    return mejores_pesos, mejor_epoca


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=10)
    parser.add_argument("--lote", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    CARPETA_MODELOS.mkdir(exist_ok=True)
    datos = cargadores(tam_lote=args.lote)
    perdida_fn = nn.CrossEntropyLoss()
    filas, f1_val = [], {}

    for variante in VARIANTES:
        print(f"\nVariante: {variante} (dispositivo: {DEVICE})")
        torch.manual_seed(SEMILLA)
        modelo = construir_variante(variante).to(DEVICE)
        n_entrenables, _ = contar_parametros(modelo)
        print(f"  Parámetros entrenables: {n_entrenables:,}")

        mejores_pesos, mejor_epoca = entrenar(modelo, datos, perdida_fn, args.epocas, args.lr)
        modelo.load_state_dict(mejores_pesos, strict=False)
        print(f"  Mejor época según validación: {mejor_epoca}")

        f1_split = {}
        for split in ("val", "test"):
            _, acc, f1 = evaluar(modelo, datos[split], perdida_fn)
            f1_split[split] = f1
            filas.append({"variante": variante, "split": split, "accuracy": acc,
                          "f1_macro": f1, "parametros_entrenables": n_entrenables,
                          "mejor_epoca": mejor_epoca})
        f1_val[variante] = f1_split["val"]

        ruta = CARPETA_MODELOS / f"convnext_{variante}.pt"
        guardar_checkpoint(modelo, variante, ruta, {
            "semilla": SEMILLA, "epocas": args.epocas, "lote": args.lote,
            "lr": args.lr, "mejor_epoca": mejor_epoca,
        })
        _, _, f1_recargado = evaluar(cargar_modelo(ruta), datos["test"], perdida_fn)
        print(f"  Checkpoint guardado en {ruta.name}: F1 macro test {f1_split['test']:.4f} "
              f"-> recargado {f1_recargado:.4f}")

    elegido = max(f1_val, key=f1_val.get)
    tabla = pd.DataFrame(filas)
    tabla["elegido"] = tabla["variante"] == elegido
    tabla.to_csv(RAIZ / "experiments" / "vision_transfer.csv", index=False)

    print("\nResultados")
    print(tabla.round(4).to_string(index=False))
    print(f"\nElegido en validación: {elegido}")


if __name__ == "__main__":
    main()
