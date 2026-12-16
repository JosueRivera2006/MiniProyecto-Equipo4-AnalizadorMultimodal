import json
import logging
import pickle
from functools import lru_cache
from threading import Lock

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from PIL import Image

from backend import demanda, latente, transfer, vision

RAIZ = vision.RAIZ
LORA = RAIZ / "models/convnext_lora.pt"
ERRORES = (OSError, ValueError, RuntimeError, KeyError, IndexError, AssertionError,
           TypeError, EOFError, pickle.UnpicklingError)
_gradientes = Lock()


@lru_cache(maxsize=1)
def catalogo():
    datos = latente.cargar_catalogo()[0].set_index("id")
    if not datos.index.is_unique or datos.index.hasnans:
        raise ValueError("El catálogo tiene IDs repetidos o vacíos")
    return datos


@lru_cache(maxsize=1)
def cargar_lora():
    datos = torch.load(LORA, map_location="cpu", weights_only=True)
    config = datos["config"]
    esperado = {
        "clases": vision.nombres_clases(),
        "modelo_base": "convnext_tiny",
        "pesos_base": "IMAGENET1K_V1",
        "tam_imagen": transfer.TAM_IMAGEN,
        "media": transfer.MEDIA,
        "desv": transfer.DESV,
    }
    if datos["variante"] != "lora" or any(config[k] != v for k, v in esperado.items()):
        raise ValueError("Configuración LoRA incompatible")
    return transfer.cargar_modelo(LORA)


@torch.inference_mode()
def clasificar_lora(imagen):
    modelo = cargar_lora()
    entrada = transfer.transformaciones("test")(imagen).unsqueeze(0).to(vision.DEVICE)
    prob = modelo(entrada).softmax(dim=1)[0]
    if not torch.isfinite(prob).all():
        raise ValueError("Probabilidades inválidas")
    return {"modelo": "ConvNeXt + LoRA", "clase": vision.nombres_clases()[int(prob.argmax())],
            "probabilidad": float(prob.max())}


@lru_cache(maxsize=1)
def cargar_cnn():
    return vision.cargar_cnn()


def explicar(imagen):
    # Grad-CAM escribe gradientes en el modelo compartido por las sesiones.
    with _gradientes, torch.enable_grad():
        resultado = vision.predecir(cargar_cnn(), imagen)
    mapa = resultado.pop("gradcam")
    if not np.isfinite(resultado["probabilidad"]) or not np.isfinite(mapa).all():
        raise ValueError("La CNN devolvió valores no válidos")
    colores = colormaps["inferno"](mapa, bytes=True)[:, :, :3]
    calor = Image.fromarray(colores).resize(imagen.size, Image.Resampling.BILINEAR)
    resultado["mapa"] = Image.blend(imagen, calor, 0.50)
    return resultado


@lru_cache(maxsize=1)
def indice():
    modelo, vectores, ids = latente.cargar_indice()
    entrenamiento = catalogo().query("split == 'train'").index
    if (len(ids) < 5 or vectores.ndim != 2 or len(ids) != len(vectores) or not ids.id.is_unique
            or not ids.id.isin(entrenamiento).all() or not np.isfinite(vectores).all()
            or not np.allclose(np.linalg.norm(vectores, axis=1), 1, atol=1e-5)):
        raise ValueError("Índice desalineado o con productos fuera de entrenamiento")
    return modelo, vectores, ids


def similares(imagen):
    vecinos = latente.buscar_similares(imagen, *indice(), k=5)
    if not np.isfinite(vecinos.similitud).all():
        raise ValueError("Similitud no válida")
    resultados = catalogo().loc[vecinos.id, ["clase", "ruta", "productDisplayName"]].copy()
    resultados["similitud"] = vecinos.similitud.to_numpy()
    return resultados.reset_index().to_dict("records")


@lru_cache(maxsize=1)
def mapeo():
    ruta = RAIZ / "data/mapa_categorias.json"
    return json.loads(ruta.read_text(encoding="utf-8"))["clase_a_serie"]


@lru_cache(maxsize=1)
def ventas():
    df = pd.read_csv(RAIZ / "data/ventas_semanales.csv", parse_dates=["semana"])
    df["unidades"] = pd.to_numeric(df["unidades"])
    df["semana"] = pd.to_datetime(df["semana"])
    if (df[["categoria", "semana", "unidades"]].isna().any().any()
            or df.duplicated(["categoria", "semana"]).any()
            or not np.isfinite(df.unidades).all() or (df.unidades < 0).any()):
        raise ValueError("Historial de ventas incompleto o inconsistente")
    return df.sort_values(["categoria", "semana"])


@lru_cache(maxsize=8)
def pronostico(clase):
    resultado = demanda.obtener_demanda(clase)
    if resultado["disponible"]:
        categoria = mapeo()[clase]["serie"]
        datos = ventas()
        ultima = datos.loc[datos.categoria == categoria, "semana"].max()
        if (resultado["categoria"] != categoria or not np.isfinite(resultado["pronostico"])
                or pd.Timestamp(resultado["semana_futura"]) != ultima + pd.Timedelta(weeks=1)):
            raise ValueError("El pronóstico no corresponde al historial")
    return resultado


def consultar_demanda(*, clase=None, categoria=None):
    try:
        if clase is None:
            clase = next((c for c, info in mapeo().items() if info["serie"] == categoria), None)
        if clase is None or clase not in mapeo():
            return {"categoria": categoria, "disponible": False,
                    "motivo": "Este producto todavía no tiene una categoría de ventas asociada."}
        categoria = mapeo()[clase]["serie"]
        resultado = {"categoria": categoria, **pronostico(clase)}
        if not mapeo()[clase]["serie_valida"]:
            resultado["motivo"] = ("Hay pocas ventas semanales para estimar la próxima semana. "
                                   "Podés consultar las ventas registradas de esta categoría.")
        return resultado
    except ERRORES:
        logging.exception("Falló la consulta de demanda")
        return {"categoria": categoria, "disponible": False,
                "motivo": "No pudimos calcular el pronóstico. Probá otra categoría o volvé a intentarlo más tarde."}


def analizar(imagen):
    avisos = []
    principal = cnn = None
    vecinos = []
    try:
        principal = clasificar_lora(imagen)
    except ERRORES:
        logging.exception("LoRA no disponible")
        avisos.append("El clasificador principal (LoRA) no está disponible en este momento.")
    try:
        cnn = explicar(imagen)
        if principal is None:
            principal = {"modelo": "CNN propia (respaldo)", "clase": cnn["clase"],
                         "probabilidad": cnn["probabilidad"]}
    except ERRORES:
        logging.exception("CNN no disponible")
        avisos.append("No pudimos generar el mapa de calor. Podés consultar los demás resultados.")
    try:
        vecinos = similares(imagen)
    except ERRORES:
        logging.exception("Falló la búsqueda")
        avisos.append("La búsqueda de productos similares no está disponible. Volvé a intentarlo más tarde.")
    serie = consultar_demanda(clase=principal["clase"]) if principal else None
    return {"principal": principal, "cnn": cnn, "vecinos": vecinos, "demanda": serie, "avisos": avisos}
