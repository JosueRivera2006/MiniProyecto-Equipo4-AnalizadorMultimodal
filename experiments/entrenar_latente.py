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
    DIM_RUIDO, N_CLASES, Generador, Discriminador, Prendas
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

def entrenar_cgan(df_train, epocas, tam_lote, lr=2e-4):
    """Entrena la cGAN con train y guarda el generador en models/latente/."""
    G, D = Generador().to(DISPOSITIVO), Discriminador().to(DISPOSITIVO)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    datos = cargador(df_train, tam_lote, mezclar=True)
    historial = []

    print(f"\nEntrenando cGAN ({epocas} épocas, {DISPOSITIVO})")
    for epoca in range(1, epocas + 1):
        tot_d = tot_g = n = 0
        for x, y in datos:
            x, y = x.to(DISPOSITIVO), y.to(DISPOSITIVO)
            b = len(x)
            reales = torch.ones(b, 1, device=DISPOSITIVO)
            falsos = torch.zeros(b, 1, device=DISPOSITIVO)
            falsas = G(torch.randn(b, DIM_RUIDO, device=DISPOSITIVO), y)

            opt_d.zero_grad()                      # 1) el discriminador aprende a distinguir
            p_d = bce(D(x, y), reales) + bce(D(falsas.detach(), y), falsos)
            p_d.backward()
            opt_d.step()

            opt_g.zero_grad()                      # 2) el generador intenta engañarlo
            p_g = bce(D(falsas, y), reales)
            p_g.backward()
            opt_g.step()

            tot_d += p_d.item() * b
            tot_g += p_g.item() * b
            n += b
        historial.append({"epoca": epoca, "d_loss": tot_d / n, "g_loss": tot_g / n})
        print(f"  época {epoca} | D loss {tot_d / n:.3f} | G loss {tot_g / n:.3f}")

    torch.save(G.state_dict(), PESOS / "cgan_generador.pt")
    return G, historial


@torch.no_grad()
def guardar_cuadricula(G, nombres_clases, ruta, n_por_clase=8):
    """Figura para el informe: una fila de muestras generadas por cada clase."""
    import matplotlib.pyplot as plt
    G.eval()
    y = torch.arange(N_CLASES).repeat_interleave(n_por_clase).to(DISPOSITIVO)
    imgs = G(torch.randn(len(y), DIM_RUIDO, device=DISPOSITIVO), y).cpu()

    fig, ejes = plt.subplots(N_CLASES, n_por_clase, figsize=(n_por_clase, N_CLASES))
    for i, ax in enumerate(ejes.flat):
        ax.imshow(imgs[i].permute(1, 2, 0).numpy())
        ax.axis("off")
        if i % n_por_clase == 0:
            ax.set_title(nombres_clases[i // n_por_clase], fontsize=7, loc="left")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


@torch.no_grad()
def mse_reconstruccion(modelo, df, tam_lote=128):
    """Error cuadratico medio por pixel al reconstruir las imagenes (AE o VAE)."""
    modelo.eval()
    total, n = 0.0, 0
    for x, _ in cargador(df, tam_lote, mezclar=False):
        x = x.to(DISPOSITIVO)
        recon = modelo.dec(modelo.codificar(x))     # determinista: AE usa z, VAE usa mu
        total += nn.functional.mse_loss(recon, x, reduction="sum").item()
        n += x.numel()
    return total / n


@torch.no_grad()
def acierto_cgan(G, modelo, Z_galeria, etq_galeria, n_por_clase=100):
    """Calidad de la cGAN: se codifican las imágenes generadas con el AE/VAE elegido,
    se busca su Top-5 en la galería y se mide qué fracción es de la clase pedida."""
    G.eval()
    y = torch.arange(N_CLASES).repeat_interleave(n_por_clase).to(DISPOSITIVO)
    imgs = G(torch.randn(len(y), DIM_RUIDO, device=DISPOSITIVO), y)
    z = modelo.codificar(imgs).cpu().numpy()
    z = z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-8)
    idx, _ = top_k(z, Z_galeria)
    return float((etq_galeria[idx] == y.cpu().numpy()[:, None]).mean())

@torch.no_grad()
def guardar_reconstrucciones(modelo, df, nombre, ruta, n=8):
    """Originales (arriba) y reconstruidas (abajo), repartidas por todo el split."""
    import matplotlib.pyplot as plt
    modelo.eval()
    ds = Prendas(df.iloc[np.linspace(0, len(df) - 1, n).astype(int)])
    x = torch.stack([ds[i][0] for i in range(n)]).to(DISPOSITIVO)
    recon = modelo.dec(modelo.codificar(x)).cpu()
    x = x.cpu()

    fig, ejes = plt.subplots(2, n, figsize=(n * 1.2, 2.8))
    for j in range(n):
        for fila, img in enumerate((x[j], recon[j])):
            ejes[fila, j].imshow(img.permute(1, 2, 0).numpy())
            ejes[fila, j].axis("off")
    ejes[0, 0].set_title("original", fontsize=7, loc="left")
    ejes[1, 0].set_title("reconstruida", fontsize=7, loc="left")
    fig.suptitle(f"Reconstrucciones ({nombre.upper()})", fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def graficar_perdidas(historial, hist_cgan, ruta):
    """AE/VAE (train y val) a la izquierda, cGAN (D y G) a la derecha."""
    import matplotlib.pyplot as plt
    h, g = pd.DataFrame(historial), pd.DataFrame(hist_cgan)
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for nombre, grupo in h.groupby("modelo"):
        ejes[0].plot(grupo["epoca"], grupo["train_loss"], label=f"{nombre.upper()} train")
        ejes[0].plot(grupo["epoca"], grupo["val_loss"], "--", label=f"{nombre.upper()} val")
    ejes[0].set_yscale("log")        # el VAE suma KL, así que su escala difiere de la del AE
    ejes[0].set(title="AE / VAE", xlabel="época", ylabel="pérdida")
    ejes[0].legend()
    ejes[1].plot(g["epoca"], g["d_loss"], label="Discriminador")
    ejes[1].plot(g["epoca"], g["g_loss"], label="Generador")
    ejes[1].set(title="cGAN", xlabel="época", ylabel="pérdida")
    ejes[1].legend()
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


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
    historial, metricas, resultados, modelos = [], [], {}, {}

    for nombre, Modelo in [("ae", AE), ("vae", VAE)]:
        fijar_semilla()   # misma inicializacion de partida para ambos
        modelo = Modelo()
        historial += entrenar(modelo, nombre, df["train"], df["val"], args.epocas, args.lote, args.lr)

        Z_gal = embeddings(modelo, df["train"])
        resultados[nombre] = {"Z_gal": Z_gal}

        modelos[nombre] = modelo
        metricas.append({"modulo": "latente", "variante": nombre, "split": "test",
                         "metrica": "mse_recon",
                         "valor": round(mse_reconstruccion(modelo, df["test"]), 5)})
        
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

    # cGAN: entrenamiento, figura de muestras y calidad
    nombres = catalogo.drop_duplicates("etiqueta").sort_values("etiqueta")[COL_CLASE].tolist()
    assert len(nombres) == N_CLASES, f"N_CLASES={N_CLASES} pero el catálogo tiene {len(nombres)} clases"
    G, hist_cgan = entrenar_cgan(df["train"], args.epocas, args.lote)
    guardar_cuadricula(G, nombres, FIGURAS / "cgan_muestras.png")
    acierto = acierto_cgan(G, modelos[elegido], resultados[elegido]["Z_gal"], etq_gal)
    tabla = pd.concat([tabla, pd.DataFrame([{
        "modulo": "latente", "variante": "cgan", "split": "generado",
        "metrica": "acierto_top5_generadas", "valor": round(acierto, 4)}])], ignore_index=True)
    tabla.to_csv(RESULTADOS / "metricas_latente.csv", index=False)
    print(f"cGAN | acierto Top-5 de imágenes generadas: {acierto:.3f}")
    # Primeras reconstrucciones y curvas de perdida
    for nombre in ["ae", "vae"]:
        guardar_reconstrucciones(modelos[nombre], df["test"], nombre, FIGURAS / f"recon_{nombre}.png")
    pd.DataFrame(hist_cgan).to_csv(RESULTADOS / "historial_cgan.csv", index=False)
    graficar_perdidas(historial, hist_cgan, FIGURAS / "curvas_perdida.png")

    np.save(INDICE / "embeddings_galeria.npy", resultados[elegido]["Z_gal"])
    df["train"][[COL_ID, COL_RUTA, COL_CLASE]].to_csv(INDICE / "ids_galeria.csv", index=False)

    for nombre in ["ae", "vae"]:
        exportar_tsne(resultados[nombre]["Z_gal"], df["train"], nombre)
    exportar_errores(resultados[elegido]["test"], df["test"], df["train"], elegido)

    # Comprueba que el Top-5 contiene IDs distintos.
    ejemplo = resultados[elegido]["test"][0]
    ids = df["train"].iloc[ejemplo][COL_ID].tolist()
    assert len(set(ids)) == K, "El Top-5 tiene IDs repetidos"
    print(f"Consulta de prueba {df['test'].iloc[0][COL_ID]} -> {ids}")


if __name__ == "__main__":
    main()