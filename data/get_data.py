"""Prepara el catálogo visual y las series semanales de Olist."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


SEMILLA = 42
N_POR_CLASE = 500
PROP_SPLITS = (0.70, 0.15, 0.15)  # train, val, test (visión y Olist)
SPLITS = ("train", "val", "test")
FUENTE_FASHION = "https://www.kaggle.com/paramaggarwal/fashion-product-images-small/notebooks"
FUENTE_OLIST = "https://www.kaggle.com/olistbr/brazilian-ecommerce"

RAIZ = Path(__file__).resolve().parents[1]
DIR_FASHION = RAIZ / "data" / "fashion"
DIR_OLIST = RAIZ / "data" / "olist"
DIR_SALIDA = RAIZ / "data"
CSV_OLIST = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
)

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
MIN_MEDIA_SEMANAL = 5.0
MIN_SEMANAS_CON_VENTA = 0.80

def cargar_estilos():
    """Lee styles.csv. Algunas filas traen comas de más y se saltan."""
    estilos = pd.read_csv(DIR_FASHION / "styles.csv", on_bad_lines="skip")
    estilos = estilos.drop_duplicates(subset="id")
    return estilos


def asignar_clase(estilos):
    tipo_a_clase = {t: c for c, tipos in CLASES.items() for t in tipos}
    estilos = estilos.copy()
    estilos["clase"] = estilos["articleType"].map(tipo_a_clase)
    estilos = estilos.dropna(subset=["clase"])

    estilos["ruta"] = estilos["id"].apply(lambda i: f"data/fashion/images/{i}.jpg")
    archivos = {p.name for p in (DIR_FASHION / "images").glob("*.jpg") if p.is_file()}
    existe = estilos["id"].apply(lambda i: f"{i}.jpg" in archivos)
    faltan = int((~existe).sum())
    if faltan:
        print(f"  Aviso: {faltan} productos no tienen imagen y se descartan.")
    return estilos[existe]


def split_por_grupos(df, rng):
    """Asigna un split por nombre de producto, con el ID como respaldo."""
    grupos = df["productDisplayName"].fillna(df["id"].astype(str))
    nombres = grupos.drop_duplicates().to_numpy(copy=True)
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


def nombres_normalizados(catalogo):
    return (catalogo["productDisplayName"].str.normalize("NFKC")
            .str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
            .replace("", pd.NA))


def unificar_splits_por_nombre(catalogo):
    """Conserva el split mayoritario de cada grupo y minimiza los cambios."""
    for _, grupo in catalogo.groupby(nombres_normalizados(catalogo), sort=False):
        conteos = grupo["split"].value_counts()
        if len(conteos) > 1:
            split = conteos.reindex(SPLITS, fill_value=0).idxmax()
            catalogo.loc[grupo.index, "split"] = split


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
        if df.empty:
            raise SystemExit(f"No hay imágenes de '{clase}'. Revisá los JPG de {FUENTE_FASHION}.")
        df = df.copy()
        df["split"] = split_por_grupos(df, rng).values
        partes.append(df)

    catalogo = pd.concat(partes, ignore_index=True)
    unificar_splits_por_nombre(catalogo)
    orden = list(CLASES)
    catalogo["etiqueta"] = catalogo["clase"].map({c: i for i, c in enumerate(orden)})
    catalogo = catalogo[["id", "ruta", "clase", "etiqueta", "split",
                         "articleType", "gender", "baseColour", "productDisplayName"]]
    catalogo = catalogo.sort_values(["etiqueta", "id"]).reset_index(drop=True)

    tabla = pd.crosstab(catalogo["clase"], catalogo["split"]).reindex(
        index=orden, columns=SPLITS, fill_value=0
    )
    if (tabla == 0).any().any():
        raise SystemExit("Cada clase debe tener imágenes en los tres splits.")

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

    tabla["total"] = tabla.sum(axis=1)
    print("  Cobertura por clase y split:")
    print(tabla.to_string())
    return catalogo

def ventas_por_categoria_y_semana():
    """Relaciona cada unidad entregada con su categoría y semana de compra."""
    pedidos = pd.read_csv(
        DIR_OLIST / CSV_OLIST[0],
        usecols=["order_id", "order_status", "order_purchase_timestamp"],
        parse_dates=["order_purchase_timestamp"],
    )
    items = pd.read_csv(DIR_OLIST / CSV_OLIST[1],
                        usecols=["order_id", "product_id"])
    productos = pd.read_csv(DIR_OLIST / CSV_OLIST[2],
                            usecols=["product_id", "product_category_name"])

    pedidos = pedidos[pedidos["order_status"] == "delivered"]
    df = items.merge(pedidos, on="order_id").merge(productos, on="product_id")

    # Semana de compra: lunes de esa semana. Cada fila de items = 1 unidad.
    df["semana"] = df["order_purchase_timestamp"].dt.to_period("W-SUN").dt.start_time
    return df


def semanas_validas(df):
    """Quita semanas de borde incompletas."""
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
                    .reindex(semanas, fill_value=0))
        filas.append(pd.DataFrame({
            "semana": semanas.date,
            "categoria": serie,
            "unidades": unidades.values,
            "split": split_semana.values,
        }))
        entrenamiento = unidades[split_semana == "train"]
        resumen[serie] = {
            "categorias_olist": categorias,
            "media_semanal": round(float(unidades.mean()), 2),
            "proporcion_semanas_con_venta": round(float((unidades > 0).mean()), 3),
            "serie_valida": bool(entrenamiento.mean() >= MIN_MEDIA_SEMANAL
                                 and (entrenamiento > 0).mean() >= MIN_SEMANAS_CON_VENTA),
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


def escribir_manifest(catalogo, ventas):
    imagenes = [RAIZ / ruta for ruta in catalogo["ruta"]]
    estilos = DIR_FASHION / "styles.csv"
    fuentes_olist = [DIR_OLIST / nombre for nombre in CSV_OLIST]
    semanas = ventas[["semana", "split"]].drop_duplicates()
    filas = [
        {
            "fuente": "Fashion Product Images (Small) / Param Aggarwal",
            "enlace": FUENTE_FASHION,
            "licencia": "MIT",
            "archivos_usados": "data/fashion/styles.csv; JPG enumerados en data/catalogo.csv",
            "archivos_generados": "data/catalogo.csv; data/clases.json",
            "semilla": SEMILLA,
            "unidad_split": "producto",
            "total_split": len(catalogo),
            "filas_generadas": len(catalogo),
            "jpg_existentes": len(imagenes),
            "bytes_jpg": sum(ruta.stat().st_size for ruta in imagenes),
            "bytes_csv_origen": estilos.stat().st_size,
            "criterio_split": "Por clase; agrupado globalmente por nombre normalizado e ID único",
        },
        {
            "fuente": "Brazilian E-Commerce Public Dataset by Olist",
            "enlace": FUENTE_OLIST,
            "licencia": "CC BY-NC-SA 4.0",
            "archivos_usados": "; ".join(ruta.relative_to(RAIZ).as_posix() for ruta in fuentes_olist),
            "archivos_generados": "data/ventas_semanales.csv; data/mapa_categorias.json",
            "semilla": SEMILLA,
            "unidad_split": "semana",
            "total_split": len(semanas),
            "filas_generadas": len(ventas),
            "jpg_existentes": 0,
            "bytes_jpg": 0,
            "bytes_csv_origen": sum(ruta.stat().st_size for ruta in fuentes_olist),
            "criterio_split": "Cronológico 70/15/15 con redondeo; sin muestreo aleatorio",
        },
    ]
    for fila, datos in zip(filas, (catalogo, semanas)):
        for split in SPLITS:
            seleccion = datos[datos["split"] == split]
            fila[f"n_{split}"] = len(seleccion)
            fila[f"fechas_{split}"] = (
                f"{seleccion['semana'].min()} a {seleccion['semana'].max()}"
                if "semana" in seleccion else ""
            )
        fila["bytes_subconjunto"] = fila["bytes_jpg"] + fila["bytes_csv_origen"]
    pd.DataFrame(filas).to_csv(DIR_SALIDA / "manifest.csv", index=False)


def verificar_origen():
    fuentes = (
        (FUENTE_FASHION, [DIR_FASHION / "styles.csv", DIR_FASHION / "images"]),
        (FUENTE_OLIST, [DIR_OLIST / nombre for nombre in CSV_OLIST]),
    )
    faltantes = []
    for enlace, rutas in fuentes:
        faltan = [
            ruta.relative_to(RAIZ).as_posix() for ruta in rutas
            if not (ruta.is_dir() if ruta == DIR_FASHION / "images" else ruta.is_file())
        ]
        if faltan:
            faltantes.append(f"{', '.join(faltan)}. Descargar y extraer desde {enlace}")
    if faltantes:
        raise SystemExit("Faltan archivos de origen:\n" + "\n".join(faltantes))


if __name__ == "__main__":
    verificar_origen()
    catalogo = construir_catalogo()
    ventas = construir_series()
    escribir_manifest(catalogo, ventas)
    print("\nListo. Catálogo, ventas, metadatos y manifest.csv generados en data/.")
