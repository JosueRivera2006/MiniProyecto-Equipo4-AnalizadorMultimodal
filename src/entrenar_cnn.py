"""Rol 2 - Corrida corta de entrenamiento de la CNN con los datos reales.

Objetivo: confirmar que la pérdida de entrenamiento baja y que el F1 macro
de validación sube en pocas épocas (no es el entrenamiento final).

Uso:  python src/entrenar_cnn.py [--epocas 5]
"""

import argparse
import time

import torch
from sklearn.metrics import f1_score
from torch import nn

from vision import CNN, cargadores, prueba_formas

SEMILLA = 42


def una_epoca(modelo, cargador, perdida_fn, optimizador):
    modelo.train()
    total, n = 0.0, 0
    for imgs, etiquetas in cargador:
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
        salida = modelo(imgs)
        total += perdida_fn(salida, etiquetas).item() * len(etiquetas)
        reales += etiquetas.tolist()
        predichas += salida.argmax(1).tolist()
    perdida = total / len(reales)
    exactitud = sum(r == p for r, p in zip(reales, predichas)) / len(reales)
    f1 = f1_score(reales, predichas, average="macro")
    return perdida, exactitud, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=5)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(SEMILLA)
    print("Prueba de formas")
    prueba_formas()

    datos = cargadores(tam_lote=args.lote)
    modelo = CNN()
    perdida_fn = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr)

    # Época 0 = modelo sin entrenar, como referencia.
    _, acc0, f10 = evaluar(modelo, datos["val"], perdida_fn)
    print(f"\nCorrida corta ({args.epocas} épocas, CPU)")
    print(f"  época 0 | val acc {acc0:.3f}  val F1 macro {f10:.3f}")

    for epoca in range(1, args.epocas + 1):
        inicio = time.time()
        p_train = una_epoca(modelo, datos["train"], perdida_fn, optimizador)
        p_val, acc, f1 = evaluar(modelo, datos["val"], perdida_fn)
        print(f"  época {epoca} | train loss {p_train:.4f} | val loss {p_val:.4f} "
              f"| val acc {acc:.3f} | val F1 macro {f1:.3f} | {time.time() - inicio:.0f}s")


if __name__ == "__main__":
    main()
