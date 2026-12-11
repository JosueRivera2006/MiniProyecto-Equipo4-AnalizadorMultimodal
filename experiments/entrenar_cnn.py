"""Uso: python -m experiments.entrenar_cnn [--epocas 5]"""

import argparse
import copy
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch import nn

from backend.vision import (DEVICE, RAIZ, RUTA_CHECKPOINT, CNN, CatalogoDataset, cargadores,
                            cargar_cnn, desnormalizar, gradcam, guardar_checkpoint,
                            nombres_clases, prueba_formas)

SEMILLA = 42
CARPETA_EXP = RAIZ / "experiments"
CARPETA_CNN = CARPETA_EXP / "cnn"
CARPETA_FIG = CARPETA_EXP / "figures"


def una_epoca(modelo, cargador, perdida_fn, optimizador):
    modelo.train()
    total, aciertos, n = 0.0, 0, 0
    for imgs, etiquetas in cargador:
        imgs, etiquetas = imgs.to(DEVICE), etiquetas.to(DEVICE)
        optimizador.zero_grad()
        salida = modelo(imgs)
        perdida = perdida_fn(salida, etiquetas)
        perdida.backward()
        optimizador.step()
        total += perdida.item() * len(etiquetas)
        aciertos += (salida.argmax(1) == etiquetas).sum().item()
        n += len(etiquetas)
    return total / n, aciertos / n


@torch.no_grad()
def evaluar(modelo, cargador, perdida_fn):
    """Devuelve pérdida, accuracy, F1 macro, etiquetas reales y predichas."""
    modelo.eval()
    total, reales, predichas = 0.0, [], []
    for imgs, etiquetas in cargador:
        imgs, etiquetas = imgs.to(DEVICE), etiquetas.to(DEVICE)
        salida = modelo(imgs)
        total += perdida_fn(salida, etiquetas).item() * len(etiquetas)
        reales += etiquetas.tolist()
        predichas += salida.argmax(1).tolist()
    exactitud = float(np.mean(np.array(reales) == np.array(predichas)))
    f1 = f1_score(reales, predichas, average="macro")
    return total / len(reales), exactitud, f1, reales, predichas

def graficar_curvas(historial):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    ejes[0].plot(historial["epoca"], historial["train_loss"], marker="o", label="train")
    ejes[0].plot(historial["epoca"], historial["val_loss"], marker="o", label="validación")
    ejes[0].set(title="Pérdida (entropía cruzada)", xlabel="Época", ylabel="Pérdida")
    ejes[1].plot(historial["epoca"], historial["train_acc"], marker="o", label="train acc")
    ejes[1].plot(historial["epoca"], historial["val_acc"], marker="o", label="val acc")
    ejes[1].plot(historial["epoca"], historial["val_f1"], marker="o", label="val F1 macro")
    ejes[1].set(title="Métricas", xlabel="Época", ylabel="Valor", ylim=(0, 1.02))
    for eje in ejes:
        eje.grid(alpha=0.3)
        eje.legend()
    fig.suptitle("CNN desde cero — curvas de entrenamiento")
    fig.tight_layout()
    fig.savefig(CARPETA_FIG / "cnn_curvas.png", dpi=120)
    plt.close(fig)

def graficar_matriz(reales, predichas, clases):
    matriz = confusion_matrix(reales, predichas, labels=range(len(clases)))
    fig, eje = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matriz, display_labels=clases).plot(
        ax=eje, cmap="Blues", xticks_rotation=45, colorbar=False)
    eje.set_title("CNN desde cero — matriz de confusión (test)")
    fig.tight_layout()
    fig.savefig(CARPETA_FIG / "cnn_matriz_confusion.png", dpi=120)
    plt.close(fig)


def graficar_gradcam(modelo, dataset, indices, reales, predichas, clases, titulo, archivo):
    """Fila de arriba: imagen original. Fila de abajo: Grad-CAM superpuesto."""
    if not indices:
        print(f"  (sin ejemplos para {archivo})")
        return
    fig, ejes = plt.subplots(2, len(indices), figsize=(2.3 * len(indices), 5), squeeze=False)
    for col, i in enumerate(indices):
        imagen, _ = dataset[i]
        mapa, _, prob = gradcam(modelo, imagen, clase=predichas[i])
        rgb = desnormalizar(imagen)
        ejes[0, col].imshow(rgb)
        ejes[0, col].set_title(f"real: {clases[reales[i]]}", fontsize=8)
        ejes[1, col].imshow(rgb)
        ejes[1, col].imshow(mapa, cmap="jet", alpha=0.45)
        ejes[1, col].set_title(f"pred: {clases[predichas[i]]} ({prob:.2f})", fontsize=8)
        for fila in (0, 1):
            ejes[fila, col].axis("off")
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(CARPETA_FIG / archivo, dpi=120)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=15)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    for carpeta in (CARPETA_CNN, CARPETA_FIG, RUTA_CHECKPOINT.parent):
        carpeta.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)
    print("Prueba de formas")
    prueba_formas()

    clases = nombres_clases()
    datos = cargadores(tam_lote=args.lote)
    modelo = CNN().to(DEVICE)
    n_param = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    perdida_fn = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr)

    print(f"\nEntrenamiento ({args.epocas} épocas, dispositivo: {DEVICE}, "
          f"parámetros entrenables: {n_param:,})")
    filas, tiempos = [], []
    mejor_f1, mejor_epoca, mejores_pesos = -1.0, 0, None
    for epoca in range(1, args.epocas + 1):
        inicio = time.time()
        p_train, acc_train = una_epoca(modelo, datos["train"], perdida_fn, optimizador)
        p_val, acc_val, f1_val, _, _ = evaluar(modelo, datos["val"], perdida_fn)
        segundos = time.time() - inicio
        tiempos.append(segundos)
        filas.append({"epoca": epoca, "train_loss": p_train, "train_acc": acc_train,
                      "val_loss": p_val, "val_acc": acc_val, "val_f1": f1_val,
                      "segundos": segundos})
        print(f"  epoca {epoca:2d} | train loss {p_train:.4f} | val loss {p_val:.4f} "
              f"| val acc {acc_val:.3f} | val F1 {f1_val:.3f} | {segundos:.0f}s")
        if f1_val > mejor_f1:
            mejor_f1, mejor_epoca = f1_val, epoca
            mejores_pesos = copy.deepcopy(modelo.state_dict())

    historial = pd.DataFrame(filas)
    historial.to_csv(CARPETA_CNN / "historial_cnn.csv", index=False)
    graficar_curvas(historial)

    modelo.load_state_dict(mejores_pesos)
    guardar_checkpoint(modelo, RUTA_CHECKPOINT, {
        "semilla": SEMILLA, "epocas": args.epocas, "lote": args.lote, "lr": args.lr,
        "optimizador": "Adam", "mejor_epoca": mejor_epoca,
    })
    print(f"\nMejor época según F1 macro en validación: {mejor_epoca} ({mejor_f1:.4f})")

    tabla, resultados = [], {}
    for split in ("val", "test"):
        _, acc, f1, reales, predichas = evaluar(modelo, datos[split], perdida_fn)
        resultados[split] = (reales, predichas)
        tabla.append({"variante": "cnn", "split": split, "accuracy": acc, "f1_macro": f1,
                      "parametros_entrenables": n_param, "mejor_epoca": mejor_epoca,
                      "segundos_por_epoca": float(np.mean(tiempos))})
    tabla = pd.DataFrame(tabla)
    tabla.to_csv(CARPETA_EXP / "vision_cnn.csv", index=False)

    reales, predichas = resultados["test"]
    graficar_matriz(reales, predichas, clases)
    ds_test = CatalogoDataset("test")
    errores = [i for i, (r, p) in enumerate(zip(reales, predichas)) if r != p]
    aciertos = [i for i, (r, p) in enumerate(zip(reales, predichas)) if r == p]
    pd.DataFrame([{"id": ds_test.df.loc[i, "id"], "ruta": ds_test.df.loc[i, "ruta"],
                   "clase_real": clases[reales[i]], "clase_predicha": clases[predichas[i]]}
                  for i in errores],
                 columns=["id", "ruta", "clase_real", "clase_predicha"]).to_csv(CARPETA_CNN / "errores_cnn.csv", index=False)

    un_acierto_por_clase = []
    for c in range(len(clases)):
        candidatos = [i for i in aciertos if reales[i] == c]
        if candidatos:
            un_acierto_por_clase.append(candidatos[0])
    graficar_gradcam(modelo, ds_test, un_acierto_por_clase, reales, predichas, clases,
                     "Grad-CAM — aciertos en test", "cnn_gradcam_aciertos.png")
    graficar_gradcam(modelo, ds_test, errores[:8], reales, predichas, clases,
                     "Grad-CAM — errores en test", "cnn_gradcam_errores.png")

    modelo_recargado = cargar_cnn()
    pesos_iguales = all(
        torch.equal(p_orig.cpu(), p_rec.cpu())
        for p_orig, p_rec in zip(modelo.state_dict().values(), modelo_recargado.state_dict().values())
    )
    print(f"Checkpoint {RUTA_CHECKPOINT.name}: F1 test {tabla.iloc[1]['f1_macro']:.4f} "
          f"| pesos idénticos: {pesos_iguales}")

    print("\nResultados")
    print(tabla.round(4).to_string(index=False))
    print(f"Errores en test: {len(errores)} de {len(reales)}")


if __name__ == "__main__":
    main()
