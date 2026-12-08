"""
datos.py - Rol 1 (Datos y edición) - Equipo 4
Analizador Multimodal de E-Commerce y Demanda Estacional

Este script prepara TODOS los datos que usan los demás roles:

  1) Catálogo visual (Fashion Product Images Small)
     - Elige las clases de prendas acordadas.
     - Toma una muestra por clase con semilla fija (reproducible).
     - Divide en train / val / test de forma ESTRATIFICADA (misma proporción
       de clases en cada split) y SIN productos repetidos entre splits.
     -> data/catalogo.csv  +  data/clases.json

  2) Series de ventas semanales (Olist)
     - Une pedidos + ítems + productos.
     - Usa solo pedidos ENTREGADOS (delivered).
     - Cuenta unidades vendidas por categoría y semana de compra.
     - Rellena con 0 las semanas sin ventas y quita semanas de borde incompletas.
     - Divide en train / val / test por ORDEN DE FECHAS (cronológico).
     -> data/ventas_semanales.csv  +  data/mapa_categorias.json

Uso (desde la carpeta "Proyecto Final"):
    python src/datos.py

Solo necesita pandas y numpy.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. CONFIGURACIÓN  (todo lo que el equipo puede cambiar está aquí arriba)
# ---------------------------------------------------------------------------

SEMILLA = 42                      # misma semilla = mismos resultados siempre
N_POR_CLASE = 500                 # imágenes por clase (~4 000 en total, ~80 MB)
PROP_SPLITS = (0.70, 0.15, 0.15)  # train, val, test (visión y Olist)

RAIZ = Path(__file__).resolve().parents[1]           # carpeta "Proyecto Final"
DIR_FASHION = RAIZ / "data" / "fashion"
DIR_OLIST = RAIZ / "data" / "olist"
DIR_SALIDA = RAIZ / "data"

# Clases del catálogo: nombre de la clase -> valores de "articleType" en styles.csv.
# El ORDEN de esta lista define la etiqueta numérica (0, 1, 2, ...).
CLASES = {
    "camisetas": ["Tshirts"],
    "camisas":   ["Shirts"],
    "calzado":   ["Casual Shoes", "Sports Shoes", "Heels"],
    "relojes":   ["Watches"],
    "bolsos":    ["Handbags"],
    "gafas_sol": ["Sunglasses"],
    "mochilas":  ["Backpacks"],
    "perfumes":  ["Perfume and Body Mist"],
}

# Series de Olist: nombre de la serie -> categorías de Olist que se suman.
SERIES_OLIST = {
    "ropa":              ["fashion_roupa_masculina", "fashion_roupa_feminina"],
    "calzado":           ["fashion_calcados"],
    "relojes":           ["relogios_presentes"],
    "bolsos_accesorios": ["fashion_bolsas_e_acessorios"],
    "maletas_mochilas":  ["malas_acessorios"],
    "perfumeria":        ["perfumaria"],
}

# Mapeo: clase visual -> serie de Olist (None si no hay equivalente).
MAPEO_CLASE_SERIE = {
    "camisetas": "ropa",
    "camisas":   "ropa",
    "calzado":   "calzado",
    "relojes":   "relojes",
    "bolsos":    "bolsos_accesorios",
    "gafas_sol": "bolsos_accesorios",
    "mochilas":  "maletas_mochilas",
    "perfumes":  "perfumeria",
}

# Una serie se considera "válida" para pronosticar si cumple ambas reglas.
MIN_MEDIA_SEMANAL = 5.0          # al menos 5 unidades por semana en promedio
MIN_SEMANAS_CON_VENTA = 0.80     # al menos 80 % de las semanas con ventas > 0


# ---------------------------------------------------------------------------
# 1. CATÁLOGO VISUAL
# ---------------------------------------------------------------------------

def cargar_estilos():
    """Lee styles.csv. Algunas filas traen comas de más y se saltan."""
    estilos = pd.read_csv(DIR_FASHION / "styles.csv", on_bad_lines="skip")
    estilos = estilos.drop_duplicates(subset="id")
    return estilos


def asignar_clase(estilos):
    """Agrega la columna 'clase' y deja solo las filas de las clases elegidas."""
    tipo_a_clase = {t: c for c, tipos in CLASES.items() for t in tipos}
    estilos = estilos.copy()
    estilos["clase"] = estilos["articleType"].map(tipo_a_clase)
    estilos = estilos.dropna(subset=["clase"])

    # Solo productos cuya imagen existe de verdad.
    estilos["ruta"] = estilos["id"].apply(lambda i: f"data/fashion/images/{i}.jpg")
    archivos = set(p.name for p in (DIR_FASHION / "images").iterdir())
    existe = estilos["id"].apply(lambda i: f"{i}.jpg" in archivos)
    faltan = int((~existe).sum())
    if faltan:
        print(f"  Aviso: {faltan} productos no tienen imagen y se descartan.")
    return estilos[existe]


def split_por_grupos(df, rng):
    """
    Divide UNA clase en train/val/test.
    Los productos con el mismo nombre (productDisplayName) son casi la misma
    prenda (por ejemplo, otro color), así que van juntos al mismo split.
    Así ningún producto 'repetido' queda a la vez en train y en test.
    """
    grupos = df["productDisplayName"].fillna(df["id"].astype(str))
    nombres = np.array(grupos.unique(), dtype=object)  # arreglo de numpy para barajar sin avisos
    rng.shuffle(nombres)

    total = len(df)
    metas = np.cumsum(PROP_SPLITS) * total
    tam_grupo = grupos.value_counts()

    asignacion, acumulado = {}, 0
    for nombre in nombres:
        if acumulado < metas[0]:
            asignacion[nombre] = "train"
        elif acumulado < metas[1]:
            asignacion[nombre] = "val"
        else:
            asignacion[nombre] = "test"
        acumulado += tam_grupo[nombre]
    return grupos.map(asignacion)


def construir_catalogo():
    print("1) Catálogo visual")
    estilos = asignar_clase(cargar_estilos())
    rng = np.random.default_rng(SEMILLA)

    partes = []
    for clase in CLASES:
        df = estilos[estilos["clase"] == clase]
        if len(df) > N_POR_CLASE:
            df = df.sample(n=N_POR_CLASE, random_state=SEMILLA)
        else:
            print(f"  Aviso: '{clase}' solo tiene {len(df)} imágenes.")
        df = df.copy()
        df["split"] = split_por_grupos(df, rng).values
        partes.append(df)

    catalogo = pd.concat(partes)
    orden = list(CLASES)
    catalogo["etiqueta"] = catalogo["clase"].map({c: i for i, c in enumerate(orden)})
    catalogo = catalogo[["id", "ruta", "clase", "etiqueta", "split",
                         "articleType", "gender", "baseColour", "productDisplayName"]]
    catalogo = catalogo.sort_values(["etiqueta", "id"]).reset_index(drop=True)

    # Comprobación: ningún nombre de producto aparece en dos splits.
    cruces = catalogo.groupby("productDisplayName")["split"].nunique()
    assert (cruces <= 1).all(), "Hay productos repetidos entre splits"

    catalogo.to_csv(DIR_SALIDA / "catalogo.csv", index=False)
    clases_json = {
        "semilla": SEMILLA,
        "n_por_clase": N_POR_CLASE,
        "proporciones_split": dict(zip(["train", "val", "test"], PROP_SPLITS)),
        "clases": orden,
        "clase_a_etiqueta": {c: i for i, c in enumerate(orden)},
        "articleTypes_por_clase": CLASES,
    }
    with open(DIR_SALIDA / "clases.json", "w", encoding="utf-8") as f:
        json.dump(clases_json, f, ensure_ascii=False, indent=2)

    tabla = pd.crosstab(catalogo["clase"], catalogo["split"]).reindex(orden)
    tabla = tabla[["train", "val", "test"]]
    tabla["total"] = tabla.sum(axis=1)
    print("  Cobertura por clase y split:")
    print(tabla.to_string())
    return catalogo


# ---------------------------------------------------------------------------
# 2. SERIES SEMANALES DE OLIST
# ---------------------------------------------------------------------------

def ventas_por_categoria_y_semana():
    """Une las 3 tablas y cuenta unidades por categoría de Olist y semana."""
    pedidos = pd.read_csv(
        DIR_OLIST / "olist_orders_dataset.csv",
        usecols=["order_id", "order_status", "order_purchase_timestamp"],
        parse_dates=["order_purchase_timestamp"],
    )
    items = pd.read_csv(DIR_OLIST / "olist_order_items_dataset.csv",
                        usecols=["order_id", "product_id"])
    productos = pd.read_csv(DIR_OLIST / "olist_products_dataset.csv",
                            usecols=["product_id", "product_category_name"])

    pedidos = pedidos[pedidos["order_status"] == "delivered"]
    df = items.merge(pedidos, on="order_id").merge(productos, on="product_id")

    # Semana de compra: lunes de esa semana. Cada fila de items = 1 unidad.
    df["semana"] = df["order_purchase_timestamp"].dt.to_period("W-SUN").dt.start_time
    return df


def semanas_validas(df):
    """
    Quita semanas de borde incompletas.
    Al inicio (2016) hay semanas casi vacías con huecos, y al final la última
    semana está cortada. Nos quedamos con el tramo continuo más largo de
    semanas cuyo total de ventas es al menos el 20 % de la mediana.
    """
    total = df.groupby("semana").size()
    todas = pd.date_range(total.index.min(), total.index.max(), freq="W-MON")
    total = total.reindex(todas, fill_value=0)
    buena = total >= 0.20 * total.median()

    mejor_ini, mejor_len, ini = None, 0, None
    for i, ok in enumerate(buena.values):
        if ok and ini is None:
            ini = i
        if (not ok or i == len(buena) - 1) and ini is not None:
            fin = i if ok else i - 1
            if fin - ini + 1 > mejor_len:
                mejor_ini, mejor_len = ini, fin - ini + 1
            ini = None
    semanas = todas[mejor_ini: mejor_ini + mejor_len]

    # La última semana suele estar incompleta (los datos terminan a mitad).
    ultima_fecha = df["order_purchase_timestamp"].max()
    if semanas[-1] + pd.Timedelta(days=6) > ultima_fecha:
        semanas = semanas[:-1]
    return semanas


def construir_series():
    print("\n2) Series semanales de Olist")
    df = ventas_por_categoria_y_semana()
    semanas = semanas_validas(df)
    print(f"  Semanas usadas: {semanas[0].date()} a {semanas[-1].date()} "
          f"({len(semanas)} semanas)")

    # Cortes cronológicos: las mismas fechas para todas las series.
    n = len(semanas)
    corte_train = int(round(PROP_SPLITS[0] * n))
    corte_val = int(round((PROP_SPLITS[0] + PROP_SPLITS[1]) * n))
    split_semana = pd.Series("test", index=semanas)
    split_semana.iloc[:corte_train] = "train"
    split_semana.iloc[corte_train:corte_val] = "val"

    filas, resumen = [], {}
    for serie, categorias in SERIES_OLIST.items():
        unidades = (df[df["product_category_name"].isin(categorias)]
                    .groupby("semana").size()
                    .reindex(semanas, fill_value=0))      # huecos = 0
        filas.append(pd.DataFrame({
            "semana": semanas.date,
            "categoria": serie,
            "unidades": unidades.values,
            "split": split_semana.values,
        }))
        media = float(unidades.mean())
        con_venta = float((unidades > 0).mean())
        resumen[serie] = {
            "categorias_olist": categorias,
            "media_semanal": round(media, 2),
            "proporcion_semanas_con_venta": round(con_venta, 3),
            "serie_valida": bool(media >= MIN_MEDIA_SEMANAL
                                 and con_venta >= MIN_SEMANAS_CON_VENTA),
        }

    ventas = pd.concat(filas, ignore_index=True)
    ventas.to_csv(DIR_SALIDA / "ventas_semanales.csv", index=False)

    mapa = {
        "regla_serie_valida": {
            "min_media_semanal": MIN_MEDIA_SEMANAL,
            "min_proporcion_semanas_con_venta": MIN_SEMANAS_CON_VENTA,
        },
        "cortes": {
            "train": [str(semanas[0].date()), str(semanas[corte_train - 1].date())],
            "val":   [str(semanas[corte_train].date()), str(semanas[corte_val - 1].date())],
            "test":  [str(semanas[corte_val].date()), str(semanas[-1].date())],
        },
        "series": resumen,
        "clase_a_serie": {
            clase: {
                "serie": serie,
                "serie_valida": resumen[serie]["serie_valida"] if serie else False,
            }
            for clase, serie in MAPEO_CLASE_SERIE.items()
        },
    }
    with open(DIR_SALIDA / "mapa_categorias.json", "w", encoding="utf-8") as f:
        json.dump(mapa, f, ensure_ascii=False, indent=2)

    print("  Cortes temporales:")
    for nombre, (ini, fin) in mapa["cortes"].items():
        print(f"    {nombre:5s}: {ini} a {fin}")
    print("  Cobertura por serie:")
    for serie, r in resumen.items():
        marca = "válida" if r["serie_valida"] else "SIN serie válida"
        print(f"    {serie:18s} media={r['media_semanal']:7.1f}  "
              f"semanas con venta={r['proporcion_semanas_con_venta']:.0%}  -> {marca}")
    return ventas


if __name__ == "__main__":
    construir_catalogo()
    construir_series()
    print("\nListo. Archivos creados en data/: catalogo.csv, clases.json, "
          "ventas_semanales.csv, mapa_categorias.json")
