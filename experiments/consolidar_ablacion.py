import numpy as np
import pandas as pd
import torch

from backend import latente, transfer, vision
from backend.orquestador import indice
from experiments.comparar_vision import SALIDA, TASAS
from experiments.entrenar_latente import embeddings, metricas_recuperacion, mse_reconstruccion
from experiments.entrenar_transfer import evaluar

EXP = vision.RAIZ / "experiments"
COLUMNAS = ["unidad", "variante", "categoria", "split", "metrica", "valor", "fuente"]


def fuente(ruta):
    return ruta.relative_to(vision.RAIZ).as_posix()


def resultados_vision(ruta, unidad, comparacion=False):
    tabla = pd.read_csv(ruta)
    for variante, grupo in tabla.groupby("variante", sort=False):
        if sorted(grupo.split) != ["test", "val"]:
            raise ValueError(f"Faltan resultados o hay conjuntos duplicados en {ruta}")
        nombre = f"{variante} (comparación)" if comparacion else variante
        for fila in grupo.itertuples():
            for metrica in ("accuracy", "f1_macro"):
                yield unidad, nombre, "", fila.split, metrica, getattr(fila, metrica), fuente(ruta)
        for metrica in ("parametros_entrenables", "parametros_entrenables_pct", "segundos_por_epoca",
                        "mejor_epoca", "epocas", "lote"):
            if metrica in grupo:
                valor, = grupo[metrica].unique()
                yield unidad, nombre, "", "corrida", metrica, valor, fuente(ruta)
        if "parametros_entrenables_pct" not in grupo:
            modelo = vision.CNN() if variante == "cnn" else transfer.construir_variante(
                variante, preentrenado=False)
            libres, total = transfer.contar_parametros(modelo)
            if not grupo.parametros_entrenables.eq(libres).all():
                raise ValueError(f"La arquitectura de {variante} cambió desde el entrenamiento")
            arquitectura = "backend/vision.py" if variante == "cnn" else "backend/transfer.py"
            yield (unidad, nombre, "", "corrida", "parametros_entrenables_pct",
                   100 * libres / total, f"{fuente(ruta)} + {arquitectura}")


def evaluar_pesos():
    datos = transfer.cargadores()
    for variante in ("cabeza", "lora"):
        ruta = transfer.CARPETA_MODELOS / f"convnext_{variante}.pt"
        modelo = transfer.cargar_modelo(ruta)
        nombre = f"{variante} (checkpoint)"
        config = torch.load(ruta, map_location="cpu", weights_only=True)["config"]
        yield "UD7", nombre, "", "corrida", "mejor_epoca", config["mejor_epoca"], fuente(ruta)
        origen = fuente(ruta) + " + data/catalogo.csv + experiments/entrenar_transfer.py::evaluar"
        for split in ("val", "test"):
            predichas = []
            _, acc, f1 = evaluar(modelo, datos[split], torch.nn.CrossEntropyLoss(), predicciones=predichas)
            if variante == "lora" and split == "test":
                auditoria = datos[split].dataset.df[["id", "clase"]].rename(columns={"clase": "clase_real"})
                clases = vision.nombres_clases()
                auditoria["clase_predicha"] = [clases[i] for i in predichas]
                auditoria.to_csv(EXP / "transfer/predicciones_lora_test.csv", index=False)
            yield "UD7", nombre, "", split, "accuracy", acc, origen
            yield "UD7", nombre, "", split, "f1_macro", f1, origen


def evaluar_recuperacion():
    catalogo, _ = latente.cargar_catalogo()
    train = catalogo[catalogo.split == "train"]
    elegido, guardada, ids = indice()
    for variante, clase in (("ae", latente.AE), ("vae", latente.VAE)):
        nombre = f"{variante} (checkpoint)"
        origen = f"models/latente/{variante}.pt + data/catalogo.csv"
        if isinstance(elegido, clase):
            modelo, galeria = elegido, guardada
            etiquetas = train.set_index("id").loc[ids.id, "etiqueta"].to_numpy()
            origen += " + backend/latente/embeddings_galeria.npy"
        else:
            modelo = clase().to(latente.DISPOSITIVO)
            modelo.load_state_dict(torch.load(latente.PESOS / f"{variante}.pt",
                                               map_location=latente.DISPOSITIVO, weights_only=True))
            galeria = embeddings(modelo, train)
            etiquetas = train.etiqueta.to_numpy()
            origen += " + experiments/consolidar_ablacion.py::evaluar_recuperacion"
        for split in ("val", "test"):
            consultas = catalogo[catalogo.split == split]
            vecinos, _ = latente.top_k(embeddings(modelo, consultas), galeria)
            metricas = metricas_recuperacion(vecinos, consultas.etiqueta.to_numpy(), etiquetas)
            for metrica, valor in metricas.items():
                yield "UD8", nombre, "", split, metrica, valor, origen
            if split == "test":
                mse = mse_reconstruccion(modelo, consultas)
                yield "UD8", nombre, "", split, "mse_recon", mse, f"models/latente/{variante}.pt + data/catalogo.csv"


def resultados_demanda():
    ruta = EXP / "ud9/ablacion_ud9.csv"
    for fila in pd.read_csv(ruta).itertuples():
        categoria, modelo = fila.variante.split(" / ")
        yield "UD9", modelo, categoria, fila.split, fila.metrica, fila.valor, fuente(ruta)
    ruta = EXP / "ud9/metricas_demanda.csv"
    for fila in pd.read_csv(ruta).query("split == 'val'").itertuples():
        for metrica, valor in (("RMSE", fila.rmse), ("MAPE_pct", fila.mape),
                               ("Cobertura_MAPE_pct", 100 * fila.cobertura_mape)):
            yield "UD9", fila.modelo, fila.categoria, "val", metrica, valor, fuente(ruta)
    ruta = EXP / "ud9/comparacion_persistencia.csv"
    for fila in pd.read_csv(ruta).itertuples():
        for metrica, valor in (("RMSE", fila.rmse_persistencia), ("MAPE_pct", fila.mape_persistencia)):
            yield "UD9", "Persistencia", fila.categoria, "test", metrica, valor, fuente(ruta)


def consolidar():
    filas = list(resultados_vision(EXP / "vision_cnn.csv", "UD6"))
    filas.extend(resultados_vision(EXP / "vision_transfer.csv", "UD7"))
    for variante in TASAS:
        filas.extend(resultados_vision(SALIDA / f"{variante}.csv", "UD7", comparacion=True))
    filas.extend(resultados_vision(SALIDA / "gradual.csv", "UD7"))
    filas.extend(evaluar_pesos())
    ruta = EXP / "latente/metricas_latente.csv"
    for fila in pd.read_csv(ruta).itertuples():
        filas.append(("UD8", fila.variante, "", fila.split, fila.metrica, fila.valor, fuente(ruta)))
    filas.extend(evaluar_recuperacion())
    filas.extend(resultados_demanda())
    tabla = pd.DataFrame(filas, columns=COLUMNAS)
    if tabla.duplicated(COLUMNAS[:5]).any() or not np.isfinite(tabla.valor).all():
        raise ValueError("Hay resultados duplicados o valores no válidos")
    return tabla


if __name__ == "__main__":
    resumen = consolidar()
    resumen.to_csv(EXP / "ablation_summary.csv", index=False)
    print(resumen.groupby("unidad").size())
