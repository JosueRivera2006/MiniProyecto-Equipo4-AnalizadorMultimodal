import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    descongelar,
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
def evaluar(modelo, cargador, perdida_fn, *, predicciones=None):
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
    if predicciones is not None:
        predicciones.extend(predichas)
    return total / len(reales), exactitud, f1


def graficar_curvas(historial):
    """Pérdida y F1 de validación por época, una fila por variante."""
    fig, ejes = plt.subplots(len(VARIANTES), 2, figsize=(11, 4 * len(VARIANTES)), squeeze=False)
    for fila, variante in zip(ejes, VARIANTES):
        h = historial[historial["variante"] == variante]
        fila[0].plot(h["epoca"], h["train_loss"], marker="o", label="train")
        fila[0].plot(h["epoca"], h["val_loss"], marker="o", label="validación")
        fila[0].set(title=f"{variante}: pérdida", xlabel="Época", ylabel="Pérdida")
        fila[1].plot(h["epoca"], h["val_acc"], marker="o", label="val accuracy")
        fila[1].plot(h["epoca"], h["val_f1"], marker="o", label="val F1 macro")
        fila[1].set(title=f"{variante}: métricas", xlabel="Época", ylabel="Valor")
        for eje in fila:
            eje.grid(alpha=0.3)
            eje.legend()
    fig.tight_layout()
    ruta = RAIZ / "experiments" / "figures" / "transfer_curvas.png"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def entrenar(modelo, datos, perdida_fn, epocas, lr, *, guardar_estado=pesos_entrenables, gradual=False):
    """Entrena solo los parámetros libres y devuelve los pesos de la mejor época en validación."""
    if gradual:
        descongelar(modelo, 1)
    libres = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.AdamW(libres, lr=lr)

    mejor_f1, mejor_epoca, mejores_pesos = -1.0, 0, None
    historial = []
    for epoca in range(1, epocas + 1):
        if gradual and epoca in (2, 3):
            anteriores = {id(p) for p in libres}
            descongelar(modelo, epoca)
            nuevos = [p for p in modelo.parameters() if p.requires_grad and id(p) not in anteriores]
            optimizador.add_param_group({"params": nuevos, "lr": lr / 20})
            libres = libres + nuevos
        inicio = time.perf_counter()
        p_train = una_epoca(modelo, datos["train"], perdida_fn, optimizador)
        p_val, acc, f1 = evaluar(modelo, datos["val"], perdida_fn)
        segundos = time.perf_counter() - inicio
        print(f"  época {epoca} | train loss {p_train:.4f} | val loss {p_val:.4f} "
              f"| val acc {acc:.3f} | val F1 macro {f1:.3f} | {segundos:.1f}s", flush=True)
        historial.append({"epoca": epoca, "train_loss": p_train, "val_loss": p_val,
                          "val_acc": acc, "val_f1": f1, "segundos": segundos})
        if gradual:
            historial[-1].update(etapa=min(epoca, 3), parametros_entrenables=contar_parametros(modelo)[0])
        if f1 > mejor_f1:
            mejor_f1, mejor_epoca, mejores_pesos = f1, epoca, guardar_estado(modelo)
    return mejores_pesos, mejor_epoca, historial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=10)
    parser.add_argument("--lote", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    CARPETA_MODELOS.mkdir(exist_ok=True)
    datos = cargadores(tam_lote=args.lote)
    perdida_fn = nn.CrossEntropyLoss()
    filas, f1_val, historiales = [], {}, []

    for variante in VARIANTES:
        print(f"\nVariante: {variante} (dispositivo: {DEVICE})")
        torch.manual_seed(SEMILLA)
        modelo = construir_variante(variante).to(DEVICE)
        n_entrenables, total = contar_parametros(modelo)
        print(f"  Parámetros entrenables: {n_entrenables:,}")

        mejores_pesos, mejor_epoca, historial = entrenar(modelo, datos, perdida_fn,
                                                         args.epocas, args.lr)
        historiales += [{"variante": variante, **fila} for fila in historial]
        modelo.load_state_dict(mejores_pesos, strict=False)
        print(f"  Mejor época según validación: {mejor_epoca}")

        f1_split = {}
        for split in ("val", "test"):
            _, acc, f1 = evaluar(modelo, datos[split], perdida_fn)
            f1_split[split] = f1
            filas.append({"variante": variante, "split": split, "accuracy": acc,
                          "f1_macro": f1, "parametros_entrenables": n_entrenables,
                          "parametros_entrenables_pct": 100 * n_entrenables / total,
                          "segundos_por_epoca": sum(h["segundos"] for h in historial) / len(historial),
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

    historial = pd.DataFrame(historiales)
    carpeta = RAIZ / "experiments" / "transfer"
    carpeta.mkdir(parents=True, exist_ok=True)
    historial.to_csv(carpeta / "historial_transfer.csv", index=False)
    graficar_curvas(historial)

    elegido = max(f1_val, key=f1_val.get)
    tabla = pd.DataFrame(filas)
    tabla["elegido"] = tabla["variante"] == elegido
    tabla.to_csv(RAIZ / "experiments" / "vision_transfer.csv", index=False)

    print("\nResultados")
    print(tabla.round(4).to_string(index=False))
    print(f"\nElegido en validación: {elegido}")


if __name__ == "__main__":
    main()
