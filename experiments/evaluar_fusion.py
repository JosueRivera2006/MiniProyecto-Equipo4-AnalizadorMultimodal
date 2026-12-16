import pandas as pd
from PIL import Image

from backend import orquestador as motor
from backend.services.pipeline import recomendar, servicio

EXP = motor.RAIZ / "experiments"


def escenarios():
    """Una foto de prueba por clase, emparejada por categoría con cada semana de prueba de Olist."""
    fotos = motor.catalogo().query("split == 'test'").sort_index().drop_duplicates("clase")
    predicciones = pd.read_csv(EXP / "ud9/predicciones_test_val.csv", parse_dates=["semana"])
    ventas = motor.ventas()
    for producto, foto in fotos.iterrows():
        with Image.open(motor.RAIZ / foto.ruta) as imagen:
            resultado = servicio.analizar(imagen)
        if resultado["avisos"]:
            raise ValueError(f"No se puede evaluar el producto {producto}: {resultado['avisos']}")
        principal, demanda = resultado["principal"], resultado["demanda"]
        categoria = demanda["categoria"]
        base = dict(id_consulta=producto, clase_real=foto.clase, clase_predicha=principal["clase"],
                    categoria=categoria)
        if not demanda["disponible"]:
            if motor.mapeo()[principal["clase"]]["serie_valida"]:
                raise ValueError(f"Falta el pronóstico de {categoria}")
            yield {**base, **resultado["recomendacion"]}
            continue
        serie = ventas[ventas.categoria == categoria].sort_values("semana")
        filas = predicciones[(predicciones.categoria == categoria) &
                             (predicciones.modelo == demanda["modelo"]) &
                             (predicciones.split == "test")].sort_values("semana")
        if filas.semana.tolist() != serie.loc[serie.split == "test", "semana"].tolist():
            raise ValueError(f"Semanas de prueba desalineadas en {categoria}")
        for fila in filas.itertuples():
            pasado = serie.loc[serie.semana < fila.semana, ["semana", "unidades"]]
            contexto = dict(disponible=True, historial=pasado.to_dict("records"), pronostico=fila.pronostico)
            decision = recomendar(principal, resultado["vecinos"], contexto)
            yield {**base, "semana": fila.semana.date(), "modelo": fila.modelo,
                   "pronostico": fila.pronostico, "real": fila.real, **decision}


if __name__ == "__main__":
    casos = pd.DataFrame(escenarios())
    casos.to_csv(EXP / "escenarios_fusion.csv", index=False)
    print(casos.groupby(["clase_real", "accion"]).size())
