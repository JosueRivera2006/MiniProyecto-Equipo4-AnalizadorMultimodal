import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def cobertura(catalogo, errores_cnn, lora, campo):
    prueba = catalogo.query("split == 'test'").set_index("id")
    if not errores_cnn.id.is_unique or not errores_cnn.id.isin(prueba.index).all():
        raise ValueError("El registro de errores no corresponde a la prueba")
    prueba["CNN"] = prueba.index.isin(errores_cnn.id)
    modelos = ["CNN"]
    if lora is not None:
        pred = lora.set_index("id")
        if (not pred.index.is_unique or len(pred) != len(prueba)
                or not pred.clase_real.reindex(prueba.index).eq(prueba.clase).all()
                or not pred.clase_predicha.isin(prueba.clase).all()):
            raise ValueError("Las predicciones de LoRA no corresponden a la prueba")
        prueba["LoRA"] = pred.clase_real != pred.clase_predicha
        modelos.append("LoRA")
    grupos = prueba.groupby(campo, dropna=False)
    tasas = grupos.size().to_frame("Fotos de prueba")
    for modelo in modelos:
        tasas[f"Errores {modelo}"] = grupos[modelo].sum()
        tasas[f"Error {modelo} (%)"] = (100 * grupos[modelo].mean()).round(2)
    return tasas.reset_index()


def interpretar_tsne(ruta):
    puntos = pd.read_csv(ruta)
    xy = puntos[["x", "y"]].to_numpy()
    if not puntos.id.is_unique or not np.isfinite(xy).all() or puntos.clase.isna().any():
        raise ValueError("Proyección incompleta")
    # Sin X explícita, kneighbors excluye al propio producto.
    indices = NearestNeighbors(n_neighbors=5).fit(xy).kneighbors(return_distance=False)
    clases = puntos.clase.to_numpy()
    vecinos = clases[indices]
    coincidencias = vecinos == clases[:, None]
    por_clase = pd.Series(coincidencias.mean(axis=1)).groupby(clases).mean()
    mezcla = np.sort(np.column_stack((np.repeat(clases, 5), vecinos.ravel()))[~coincidencias.ravel()], axis=1)
    pareja = pd.DataFrame(mezcla).value_counts().idxmax() if len(mezcla) else None
    return {"total": len(puntos), "proporcion": float(coincidencias.mean()),
            "clase": por_clase.idxmax(), "mejor": float(por_clase.max()), "pareja": pareja}
