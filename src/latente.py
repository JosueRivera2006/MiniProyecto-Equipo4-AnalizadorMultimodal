"""
Espacio latente y recuperación (UD8).

Entrena un AE y un VAE, genera embeddings del catalogo, busca el Top-5 de
prendas similares con distancia coseno, calcula Recall@5 y exporta t-SNE.

Para probarlo, usar:  python models/latente.py --epocas N (para pruebas rapidas un numero pequeno, si no se especifica numero, por defecto son 20 epocas)
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Rutas del repo
RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
SALIDA = RAIZ / "artifacts" / "latente"   # pesos, índice y metricas
FIGURAS = RAIZ / "figures"

# Nombres de columnas de catalogo.csv
COL_ID, COL_RUTA, COL_CLASE, COL_SPLIT = "id", "ruta", "clase", "split"

SEMILLA = 42          # la misma semilla del equipo, para reproducir cifras
TAM_IMG = 64          # las imagenes se redimensionan a 64x64
DIM_LATENTE = 64      # tamano del vector latente
K = 5                 # Top-5
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(s=SEMILLA):
    """Fija todas las fuentes de azar para que las corridas se puedan repetir."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)

def cargar_catalogo():
    """Lee data/catalogo.csv y data/clases.json."""
    catalogo = pd.read_csv(DATA / "catalogo.csv")
    # Se verifica que cada clase tenga una sola etiqueta para no mezclar clases.
    pares = catalogo[[COL_CLASE, "etiqueta"]].drop_duplicates()
    repetidas = pares[COL_CLASE][pares[COL_CLASE].duplicated()].tolist()
    assert not repetidas, f"Estas clases tienen más de una etiqueta: {repetidas}"
    catalogo["etiqueta"] = catalogo["etiqueta"].astype(int)
    clase_a_idx = dict(zip(pares[COL_CLASE], pares["etiqueta"].astype(int)))
    return catalogo, clase_a_idx


def resolver_ruta(ruta):
    """Acepta rutas absolutas, relativas a la raíz del repo o relativas a data/."""
    ruta = Path(ruta)
    if ruta.is_absolute():
        return ruta
    return RAIZ / ruta if (RAIZ / ruta).exists() else DATA / ruta


def imagen_a_tensor(img):
    """PIL -> tensor 3xTAM_IMGxTAM_IMG con valores en [0, 1]."""
    img = img.convert("RGB").resize((TAM_IMG, TAM_IMG))
    x = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(x).permute(2, 0, 1)    # HWC -> CHW


class Prendas(Dataset):
    """Devuelve (imagen, etiqueta) para cada fila del catálogo."""

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        fila = self.df.iloc[i]
        img = Image.open(resolver_ruta(fila[COL_RUTA]))
        return imagen_a_tensor(img), int(fila["etiqueta"])


def cargador(df, tam_lote, mezclar):
    return DataLoader(Prendas(df), batch_size=tam_lote, shuffle=mezclar, num_workers=0)

def codificador():
    """3x64x64 -> 128x8x8 -> vector de 8192."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),     # 32x32x32
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 64x16x16
        nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),   # 128x8x8
        nn.Flatten(),
    )


def decodificador():
    """Vector latente -> imagen 3x64x64 con valores en [0, 1]."""
    return nn.Sequential(
        nn.Linear(DIM_LATENTE, 128 * 8 * 8), nn.ReLU(),
        nn.Unflatten(1, (128, 8, 8)),
        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),   # 64x16x16
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),    # 32x32x32
        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),  # 3x64x64
    )


class AE(nn.Module):
    """Autoencoder clasico: la imagen se comprime a un vector z y se reconstruye."""

    def __init__(self):
        super().__init__()
        self.enc = codificador()
        self.a_latente = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.dec = decodificador()

    def codificar(self, x):
        return self.a_latente(self.enc(x))

    def forward(self, x):
        z = self.codificar(x)
        return self.dec(z), z


class VAE(nn.Module):
    """Autoencoder variacional: el codificador produce media (mu) y log-varianza."""

    def __init__(self):
        super().__init__()
        self.enc = codificador()
        self.mu = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.logvar = nn.Linear(128 * 8 * 8, DIM_LATENTE)
        self.dec = decodificador()

    def codificar(self, x):
        # Para buscar similares se usa la media: es determinista y estable
        return self.mu(self.enc(x))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        # Truco de reparametrización: z = mu + sigma * ruido
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(z), mu, logvar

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
    ruta_pesos = SALIDA / f"{nombre}.pt"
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

    # Se recupera el mejor checkpoint, no el de la última época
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

def top_k(Z_consulta, Z_galeria, k=K):
    """Para cada consulta, índices de las k prendas de la galeria mas parecidas (coseno)."""
    similitud = Z_consulta @ Z_galeria.T              # coseno, porque están normalizados
    idx = np.argsort(-similitud, axis=1)[:, :k]       # de mayor a menor similitud
    return idx, np.take_along_axis(similitud, idx, axis=1)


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
    tabla.to_csv(SALIDA / f"tsne_{nombre}.csv", index=False)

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
    pd.DataFrame(filas).to_csv(SALIDA / f"errores_{nombre}.csv", index=False)

def cargar_indice():
    """Carga el modelo elegido y el indice de la galeria que dejo este script."""
    with open(SALIDA / "elegido.json", encoding="utf-8") as f:
        nombre = json.load(f)["modelo"]
    modelo = (VAE() if nombre == "vae" else AE()).to(DISPOSITIVO)
    modelo.load_state_dict(torch.load(SALIDA / f"{nombre}.pt", map_location=DISPOSITIVO))
    modelo.eval()
    Z_galeria = np.load(SALIDA / "embeddings_galeria.npy")
    ids_galeria = pd.read_csv(SALIDA / "ids_galeria.csv")
    return modelo, Z_galeria, ids_galeria


@torch.no_grad()
def buscar_similares(img_pil, modelo, Z_galeria, ids_galeria, k=K):
    """Recibe una imagen PIL y devuelve un DataFrame con los k IDs mas parecidos."""
    x = imagen_a_tensor(img_pil).unsqueeze(0).to(DISPOSITIVO)
    z = modelo.codificar(x).cpu().numpy()
    z = z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-8)
    idx, sim = top_k(z, Z_galeria, k)
    resultado = ids_galeria.iloc[idx[0]].copy()
    resultado["similitud"] = sim[0]
    return resultado

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=20)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    fijar_semilla()
    SALIDA.mkdir(parents=True, exist_ok=True)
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
    tabla.to_csv(SALIDA / "metricas_latente.csv", index=False)
    pd.DataFrame(historial).to_csv(SALIDA / "historial_latente.csv", index=False)
    print("\n", tabla.pivot_table(index=["variante", "split"], columns="metrica", values="valor"))

    # Elegir la variante con mejor Recall@5 en VALIDACION (nunca en test)
    val = tabla[(tabla["split"] == "val") & (tabla["metrica"] == "recall@5")]
    elegido = val.sort_values("valor", ascending=False).iloc[0]["variante"]
    with open(SALIDA / "elegido.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": elegido, "dim_latente": DIM_LATENTE, "tam_img": TAM_IMG,
                   "semilla": SEMILLA, "distancia": "coseno"}, f, indent=2)
    print(f"\nVariante elegida en validación: {elegido.upper()}")

    # Indice de la galeria
    np.save(SALIDA / "embeddings_galeria.npy", resultados[elegido]["Z_gal"])
    df["train"][[COL_ID, COL_RUTA, COL_CLASE]].to_csv(SALIDA / "ids_galeria.csv", index=False)

    # Figuras y casos de error
    exportar_tsne(resultados[elegido]["Z_gal"], df["train"], elegido)
    exportar_errores(resultados[elegido]["test"], df["test"], df["train"], elegido)

    # Prueba de "Listo cuando": una consulta devuelve 5 IDs distintos de la galeria
    ejemplo = resultados[elegido]["test"][0]
    ids = df["train"].iloc[ejemplo][COL_ID].tolist()
    assert len(set(ids)) == K, "El Top-5 tiene IDs repetidos"
    print(f"Consulta de prueba {df['test'].iloc[0][COL_ID]} -> {ids}")


if __name__ == "__main__":
    main()