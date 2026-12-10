"""Uso: python -m experiments.entrenar_latente [--epocas N]"""

import argparse
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn

from backend.latente import (
    AE, VAE, COL_CLASE, COL_ID, COL_RUTA, COL_SPLIT, DIM_LATENTE, DISPOSITIVO,
    INDICE, K, PESOS, RAIZ, SEMILLA, TAM_IMG, cargar_catalogo, cargador, top_k,
)

RESULTADOS = RAIZ / "experiments" / "latente"
FIGURAS = RAIZ / "experiments" / "figures"


def fijar_semilla(s=SEMILLA):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)

def perdida(modelo, x, beta=1.0):
    """AE: error de reconstruccion. VAE: reconstruccion + beta * KL.
    Ambas se suman por imagen y se promedian por lote, para que sean comparables."""
    if isinstance(modelo, VAE):
        recon, mu, logvar = modelo(x)
        rec = nn.functional.mse_loss(recon, x, reduction="sum") / len(x)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
        return rec + beta * kl
    recon, _ = modelo(x)
    return nn.functional.mse_loss(recon, x, reduction="sum") / len(x)


@torch.no_grad()
def perdida_promedio(modelo, datos):
    modelo.eval()
    total, n = 0.0, 0
    for x, _ in datos:
        x = x.to(DISPOSITIVO)
        total += perdida(modelo, x).item() * len(x)
        n += len(x)
    return total / n


def entrenar(modelo, nombre, df_train, df_val, epocas, tam_lote, lr):
    """Entrena con train, guarda el mejor checkpoint según la perdida de validacion."""
    modelo.to(DISPOSITIVO)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    datos_train = cargador(df_train, tam_lote, mezclar=True)
    datos_val = cargador(df_val, tam_lote, mezclar=False)
    ruta_pesos = PESOS / f"{nombre}.pt"
    mejor, historial = float("inf"), []

    print(f"\nEntrenando {nombre.upper()} ({epocas} épocas, {DISPOSITIVO})")
    for epoca in range(1, epocas + 1):
        modelo.train()
        total, n = 0.0, 0
        for x, _ in datos_train:
            x = x.to(DISPOSITIVO)
            optimizador.zero_grad()
            p = perdida(modelo, x)
            p.backward()
            optimizador.step()
            total += p.item() * len(x)
            n += len(x)

        p_train, p_val = total / n, perdida_promedio(modelo, datos_val)
        historial.append({"modelo": nombre, "epoca": epoca, "train_loss": p_train, "val_loss": p_val})
        marca = ""
        if p_val < mejor:
            mejor = p_val
            torch.save(modelo.state_dict(), ruta_pesos)
            marca = "  <- mejor"
        print(f"  época {epoca} | train loss {p_train:.2f} | val loss {p_val:.2f}{marca}")

    modelo.load_state_dict(torch.load(ruta_pesos, map_location=DISPOSITIVO))
    return historial

@torch.no_grad()
def embeddings(modelo, df, tam_lote=128):
    """Devuelve una matriz (n_prendas x DIM_LATENTE) normalizada, en el orden de df."""
    modelo.eval()
    Z = [modelo.codificar(x.to(DISPOSITIVO)).cpu() for x, _ in cargador(df, tam_lote, mezclar=False)]
    Z = torch.cat(Z).numpy()
    normas = np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-8)
    return Z / normas

def metricas_recuperacion(idx, etq_consulta, etq_galeria):
    """Relevante = misma clase. Todas las metricas se promedian por consulta.

    - recall@5 (definicion del plan): relevantes recuperados en el Top-5 / total de relevantes de esa clase en la galería.
    - precision@5: fraccion del Top-5 que es de la misma clase.
    - acierto@5: 1 si al menos una de las 5 es de la misma clase.
    """
    aciertos = etq_galeria[idx] == etq_consulta[:, None]          # matriz n x 5 de True/False
    relevantes = np.bincount(etq_galeria).clip(min=1)            # prendas por clase en la galería
    return {
        "recall@5": float((aciertos.sum(1) / relevantes[etq_consulta]).mean()),
        "precision@5": float(aciertos.mean(1).mean()),
        "acierto@5": float(aciertos.any(1).mean()),
    }

def exportar_tsne(Z, df, nombre, max_puntos=2000):
    """Proyecta el espacio latente a 2D, guarda CSV para la app y PNG para el informe."""
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    # t-SNE es lento: se usa una muestra fija si el catalogo es grande
    muestra = np.random.RandomState(SEMILLA).permutation(len(df))[:max_puntos]
    xy = TSNE(n_components=2, random_state=SEMILLA, init="pca").fit_transform(Z[muestra])

    tabla = df.iloc[muestra][[COL_ID, COL_CLASE]].copy()
    tabla["x"], tabla["y"] = xy[:, 0], xy[:, 1]
    tabla.to_csv(RESULTADOS / f"tsne_{nombre}.csv", index=False)

    plt.figure(figsize=(8, 7))
    for clase, grupo in tabla.groupby(COL_CLASE):
        plt.scatter(grupo["x"], grupo["y"], s=6, label=clase)
    plt.legend(markerscale=3, fontsize=7, loc="best")
    plt.title(f"t-SNE del espacio latente ({nombre.upper()})")
    plt.tight_layout()
    plt.savefig(FIGURAS / f"tsne_{nombre}.png", dpi=150)
    plt.close()

def exportar_errores(idx, df_consulta, df_galeria, nombre, max_casos=20):
    """Guarda consultas cuyo Top-5 no trae ninguna prenda de su clase (para UD8)."""
    etq_c = df_consulta["etiqueta"].to_numpy()
    etq_g = df_galeria["etiqueta"].to_numpy()
    sin_acierto = np.where(~(etq_g[idx] == etq_c[:, None]).any(1))[0][:max_casos]

    filas = []
    for i in sin_acierto:
        vecinos = df_galeria.iloc[idx[i]]
        filas.append({
            "id_consulta": df_consulta.iloc[i][COL_ID],
            "clase_consulta": df_consulta.iloc[i][COL_CLASE],
            "top5_ids": "|".join(map(str, vecinos[COL_ID])),
            "top5_clases": "|".join(vecinos[COL_CLASE]),
        })
    pd.DataFrame(filas).to_csv(RESULTADOS / f"errores_{nombre}.csv", index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=20)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    fijar_semilla()
    PESOS.mkdir(parents=True, exist_ok=True)
    INDICE.mkdir(parents=True, exist_ok=True)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)

    catalogo, _ = cargar_catalogo()
    df = {s: catalogo[catalogo[COL_SPLIT] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    print({s: len(d) for s, d in df.items()})

    # La galeria es siempre train, las consultas son val (para elegir) y test (resultado final)
    etq_gal = df["train"]["etiqueta"].to_numpy()
    historial, metricas, resultados = [], [], {}

    for nombre, Modelo in [("ae", AE), ("vae", VAE)]:
        fijar_semilla()   # misma inicializacion de partida para ambos
        modelo = Modelo()
        historial += entrenar(modelo, nombre, df["train"], df["val"], args.epocas, args.lote, args.lr)

        Z_gal = embeddings(modelo, df["train"])
        resultados[nombre] = {"Z_gal": Z_gal}
        for split in ["val", "test"]:
            Z_q = embeddings(modelo, df[split])
            idx, _ = top_k(Z_q, Z_gal)
            resultados[nombre][split] = idx
            for metrica, valor in metricas_recuperacion(idx, df[split]["etiqueta"].to_numpy(), etq_gal).items():
                # Mismo esquema que ablacion.csv: modulo, variante, split, metrica, valor
                metricas.append({"modulo": "latente", "variante": nombre, "split": split,
                                 "metrica": metrica, "valor": round(valor, 4)})

    tabla = pd.DataFrame(metricas)
    tabla.to_csv(RESULTADOS / "metricas_latente.csv", index=False)
    pd.DataFrame(historial).to_csv(RESULTADOS / "historial_latente.csv", index=False)
    print("\n", tabla.pivot_table(index=["variante", "split"], columns="metrica", values="valor"))

    # Elegir la variante con mejor Recall@5 en VALIDACION (nunca en test)
    val = tabla[(tabla["split"] == "val") & (tabla["metrica"] == "recall@5")]
    elegido = val.sort_values("valor", ascending=False).iloc[0]["variante"]
    with open(INDICE / "elegido.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": elegido, "dim_latente": DIM_LATENTE, "tam_img": TAM_IMG,
                   "semilla": SEMILLA, "distancia": "coseno"}, f, indent=2)
    print(f"\nVariante elegida en validación: {elegido.upper()}")

    np.save(INDICE / "embeddings_galeria.npy", resultados[elegido]["Z_gal"])
    df["train"][[COL_ID, COL_RUTA, COL_CLASE]].to_csv(INDICE / "ids_galeria.csv", index=False)

    exportar_tsne(resultados[elegido]["Z_gal"], df["train"], elegido)
    exportar_errores(resultados[elegido]["test"], df["test"], df["train"], elegido)

    # Comprueba que el Top-5 contiene IDs distintos.
    ejemplo = resultados[elegido]["test"][0]
    ids = df["train"].iloc[ejemplo][COL_ID].tolist()
    assert len(set(ids)) == K, "El Top-5 tiene IDs repetidos"
    print(f"Consulta de prueba {df['test'].iloc[0][COL_ID]} -> {ids}")


if __name__ == "__main__":
    main()