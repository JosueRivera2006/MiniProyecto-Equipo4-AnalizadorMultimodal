import base64
from io import BytesIO
from statistics import mean

from backend import orquestador as motor

SEMANAS = 4
MARGEN = 0.10


def recomendar(principal, vecinos, demanda):
    """El Top-5 conserva su orden. Olist aporta una señal de categoría, no de producto."""
    if not principal:
        return {"accion": "sin_clase"}
    candidato = next((v for v in vecinos if v["clase"] == principal["clase"]), None)
    if candidato is None:
        return {"accion": "sin_coincidencia"}
    resultado = {"producto": candidato["id"], "similitud": candidato["similitud"]}
    if not demanda or not demanda["disponible"]:
        return {**resultado, "accion": "solo_visual"}
    recientes = demanda["historial"][-SEMANAS:]
    if len(recientes) < SEMANAS:
        return {**resultado, "accion": "solo_visual"}
    referencia = mean(p["unidades"] for p in recientes)
    if referencia <= 0:
        return {**resultado, "accion": "solo_visual"}
    estimacion = demanda["pronostico"]
    if estimacion > referencia * (1 + MARGEN):
        accion = "destacar"
    elif estimacion < referencia * (1 - MARGEN):
        accion = "revisar"
    else:
        accion = "mantener"
    return {**resultado, "accion": accion, "promedio": referencia,
            "variacion_pct": 100 * (estimacion / referencia - 1),
            "semanas": SEMANAS, "margen_pct": MARGEN * 100}


class RNAPBackendService:
    """Contrato de presentación. Las imágenes de salida se codifican como PNG en base64."""

    def analizar(self, imagen):
        datos = motor.analizar(imagen.convert("RGB"))
        if datos["cnn"]:
            cnn = datos["cnn"].copy()
            buffer = BytesIO()
            cnn.pop("mapa").save(buffer, format="PNG")
            cnn["mapa_png_base64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
            datos["cnn"] = cnn
        for vecino in datos["vecinos"]:
            if not isinstance(vecino.get("productDisplayName"), str):
                vecino["productDisplayName"] = None
        datos["recomendacion"] = recomendar(datos["principal"], datos["vecinos"], datos["demanda"])
        return datos

    def consultar_demanda(self, *, clase=None, categoria=None):
        return motor.consultar_demanda(clase=clase, categoria=categoria)


servicio = RNAPBackendService()
