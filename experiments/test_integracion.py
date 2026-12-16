import base64
import json
import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend import latente, orquestador as motor, transfer, vision
from backend.services.pipeline import recomendar, servicio
from data.get_data import nombres_normalizados
from experiments.comparar_vision import PESOS, SALIDA, TASAS
from experiments.entrenar_cnn import evaluar
from experiments.entrenar_latente import embeddings, metricas_recuperacion, mse_reconstruccion
from experiments.entrenar_transfer import evaluar as evaluar_transfer

RAIZ = motor.RAIZ
EXP = RAIZ / "experiments"


class Integracion(unittest.TestCase):
    def test_gradual(self):
        historial = pd.read_csv(SALIDA / "historial_gradual.csv")
        self.assertEqual(set(historial.etapa), {1, 2, 3})
        self.assertTrue((historial.groupby("etapa").parametros_entrenables.first().diff().dropna() > 0).all())
        modelo = transfer.cargar_modelo(PESOS / "gradual.pt")
        datos = pd.read_csv(SALIDA / "gradual.csv").set_index("split").loc["test"]
        self.assertEqual(datos.mejor_epoca, historial.loc[historial.val_f1.idxmax(), "epoca"])
        self.assertEqual(transfer.contar_parametros(modelo)[0], datos.parametros_entrenables)
        _, acc, f1 = evaluar_transfer(modelo, transfer.cargadores()["test"], torch.nn.CrossEntropyLoss())
        self.assertAlmostEqual(acc, datos.accuracy)
        self.assertAlmostEqual(f1, datos.f1_macro)
        tabla = pd.read_csv(EXP / "ablation_summary.csv")
        filas = tabla.query("variante == 'gradual' and split == 'test'").set_index("metrica")
        self.assertAlmostEqual(filas.loc["f1_macro", "valor"], f1)

    def test_contrato_servicio(self):
        prueba = motor.catalogo().query("split == 'test'").sort_index().drop_duplicates("clase")
        for _, foto in prueba.iterrows():
            with self.subTest(clase=foto.clase), Image.open(RAIZ / foto.ruta) as imagen:
                datos = json.loads(json.dumps(servicio.analizar(imagen), allow_nan=False))
                self.assertFalse(datos["avisos"])
                png = base64.b64decode(datos["cnn"]["mapa_png_base64"], validate=True)
                with Image.open(BytesIO(png)) as mapa:
                    self.assertEqual(mapa.format, "PNG")
                    self.assertEqual(mapa.size, imagen.size)
                    mapa.verify()
                clase = datos["principal"]["clase"]
                candidatos = [v for v in datos["vecinos"] if v["clase"] == clase]
                sugerencia = datos["recomendacion"]
                self.assertEqual(sugerencia["producto"], candidatos[0]["id"])
                self.assertEqual(sugerencia["accion"] == "solo_visual", not datos["demanda"]["disponible"])
                self.assertEqual(datos["demanda"]["categoria"], motor.mapeo()[clase]["serie"])

    def test_decisiones_emparejadas(self):
        tabla = pd.read_csv(EXP / "escenarios_fusion.csv", parse_dates=["semana"])
        ventas = motor.ventas()
        pred = pd.read_csv(EXP / "ud9/predicciones_test_val.csv", parse_dates=["semana"])
        pred = pred.query("split == 'test'").set_index(["categoria", "modelo", "semana"])
        catalogo = motor.catalogo()
        self.assertEqual(set(tabla.clase_real), set(motor.mapeo()))
        self.assertFalse(tabla.duplicated(["id_consulta", "semana"]).any())
        for caso in tabla.itertuples():
            self.assertEqual(catalogo.loc[caso.id_consulta, "split"], "test")
            self.assertEqual(catalogo.loc[caso.producto, "split"], "train")
            self.assertEqual(catalogo.loc[caso.producto, "clase"], caso.clase_predicha)
            info = motor.mapeo()[caso.clase_predicha]
            self.assertEqual(caso.categoria, info["serie"])
            if not info["serie_valida"]:
                self.assertTrue(pd.isna(caso.pronostico))
                self.assertEqual(caso.accion, "solo_visual")
                continue
            fila = pred.loc[(caso.categoria, caso.modelo, caso.semana)]
            self.assertAlmostEqual(caso.pronostico, fila.pronostico)
            self.assertEqual(caso.real, fila.real)
            previas = ventas[(ventas.categoria == caso.categoria) & (ventas.semana < caso.semana)]
            media = previas.unidades.tail(4).mean()
            self.assertAlmostEqual(caso.promedio, media)
            accion = "destacar" if fila.pronostico > 1.1 * media else "revisar" if fila.pronostico < .9 * media else "mantener"
            self.assertEqual(caso.accion, accion)

    def test_limites_de_decision(self):
        principal = {"clase": "relojes"}
        vecinos = [{"id": 1, "clase": "bolsos", "similitud": .99},
                   {"id": 2, "clase": "relojes", "similitud": .96}]
        self.assertEqual(recomendar(None, vecinos, None)["accion"], "sin_clase")
        self.assertEqual(recomendar(principal, vecinos[:1], None)["accion"], "sin_coincidencia")
        for valor in (9, 11):
            serie = dict(disponible=True, historial=[{"unidades": 10}] * 4, pronostico=valor)
            decision = recomendar(principal, vecinos, serie)
            self.assertEqual(decision["producto"], 2)
            self.assertEqual(decision["accion"], "mantener")
        serie["historial"] = [{"unidades": 0}] * 4
        self.assertEqual(recomendar(principal, vecinos, serie)["accion"], "solo_visual")

    def test_servicio_sin_artefactos(self):
        foto = motor.catalogo().query("split == 'test'").ruta.iloc[0]
        with Image.open(RAIZ / foto) as imagen, self.assertLogs(level="ERROR"):
            with patch.object(motor, "cargar_lora", side_effect=FileNotFoundError):
                resultado = servicio.analizar(imagen)
                self.assertIn("respaldo", resultado["principal"]["modelo"])
                json.dumps(resultado, allow_nan=False)
            with patch.object(motor, "indice", side_effect=FileNotFoundError):
                resultado = servicio.analizar(imagen)
                self.assertEqual(resultado["vecinos"], [])
                self.assertTrue(resultado["principal"])
                self.assertTrue(resultado["avisos"])
            with patch.object(motor, "pronostico", side_effect=FileNotFoundError):
                resultado = servicio.analizar(imagen)
                self.assertFalse(resultado["demanda"]["disponible"])
                self.assertEqual(len(resultado["vecinos"]), 5)

    def test_cnn_original(self):
        datos = vision.cargadores()["test"]
        _, acc, f1, reales, predichas = evaluar(motor.cargar_cnn(), datos, torch.nn.CrossEntropyLoss())
        registro = pd.read_csv(EXP / "vision_cnn.csv").set_index("split").loc["test"]
        self.assertAlmostEqual(acc, registro.accuracy)
        self.assertAlmostEqual(f1, registro.f1_macro)
        fallos = datos.dataset.df.loc[np.array(reales) != np.array(predichas), "id"]
        self.assertEqual(set(fallos), set(pd.read_csv(EXP / "cnn/errores_cnn.csv").id))

    def test_galeria(self):
        catalogo = motor.catalogo()
        self.assertTrue(catalogo.groupby(nombres_normalizados(catalogo)).split.nunique().eq(1).all())
        _, vectores, ids = motor.indice()
        train = catalogo[catalogo.split == "train"]
        self.assertEqual(len(train), len(vectores))
        self.assertEqual(ids.id.tolist(), train.index.tolist())
        self.assertEqual(ids.clase.tolist(), train.clase.tolist())

    def test_recuperacion(self):
        catalogo = motor.catalogo()
        train, test = (catalogo[catalogo.split == s] for s in ("train", "test"))
        tabla = pd.read_csv(EXP / "latente/metricas_latente.csv").query("split == 'test'")
        resumen = pd.read_csv(EXP / "ablation_summary.csv").query("unidad == 'UD8' and split == 'test'")
        elegido, guardada, _ = motor.indice()
        for variante, clase in (("ae", latente.AE), ("vae", latente.VAE)):
            with self.subTest(variante=variante):
                modelo = clase().to(latente.DISPOSITIVO)
                modelo.load_state_dict(torch.load(latente.PESOS / f"{variante}.pt",
                                                   map_location=latente.DISPOSITIVO, weights_only=True))
                galeria = embeddings(modelo, train)
                if isinstance(elegido, clase):
                    np.testing.assert_allclose((guardada * galeria).sum(axis=1), 1, atol=1e-5)
                    galeria = guardada
                vecinos, _ = latente.top_k(embeddings(modelo, test), galeria)
                calculadas = metricas_recuperacion(vecinos, test.etiqueta.to_numpy(), train.etiqueta.to_numpy())
                calculadas["mse_recon"] = mse_reconstruccion(modelo, test)
                registradas = tabla[tabla.variante == variante].set_index("metrica").valor
                actuales = resumen[resumen.variante == f"{variante} (checkpoint)"].set_index("metrica").valor
                for metrica, valor in calculadas.items():
                    self.assertAlmostEqual(valor, actuales[metrica], places=6)
                self.assertAlmostEqual(calculadas["recall@5"], registradas["recall@5"], places=4)
                self.assertAlmostEqual(calculadas["mse_recon"], registradas["mse_recon"], places=5)

    def test_fusion(self):
        ventas = motor.ventas()
        self.assertTrue(ventas.groupby("semana").split.nunique().eq(1).all())
        cortes = ventas.groupby("split").semana.agg(["min", "max"])
        self.assertLess(cortes.loc["train", "max"], cortes.loc["val", "min"])
        self.assertLess(cortes.loc["val", "max"], cortes.loc["test", "min"])
        futuros = pd.read_csv(EXP / "ud9/demanda.csv").dropna(subset=["pronostico"])
        for clase, info in motor.mapeo().items():
            with self.subTest(clase=clase):
                salida = motor.consultar_demanda(clase=clase)
                self.assertEqual(salida["categoria"], info["serie"])
                self.assertEqual(salida["disponible"], info["serie_valida"])
                if salida["disponible"]:
                    fila, = futuros[futuros.categoria == info["serie"]].itertuples()
                    self.assertEqual(salida["modelo"], fila.modelo)
                    self.assertEqual(salida["semana_futura"], fila.semana)
                    self.assertAlmostEqual(salida["pronostico"], fila.pronostico, places=4)
                else:
                    self.assertTrue(salida["motivo"])

    def test_prueba_cronologica(self):
        ventas = motor.ventas().query("split == 'test'")
        pred = pd.read_csv(EXP / "ud9/predicciones_test_val.csv", parse_dates=["semana"])
        resultados = pd.read_csv(EXP / "ud9/metricas_demanda.csv").set_index(["categoria", "modelo", "split"])
        for categoria in {v["serie"] for v in motor.mapeo().values() if v["serie_valida"]}:
            reales = ventas[ventas.categoria == categoria].set_index("semana")
            for modelo in ("RNN", "LSTM", "GRU"):
                filas = pred[(pred.categoria == categoria) & (pred.modelo == modelo) & (pred.split == "test")]
                filas = filas.set_index("semana").sort_index()
                self.assertTrue(filas.index.equals(reales.index))
                np.testing.assert_allclose(filas.real, reales.unidades)
                error = filas.real - filas.pronostico
                registro = resultados.loc[categoria, modelo, "test"]
                self.assertAlmostEqual(np.sqrt((error ** 2).mean()), registro.rmse, places=4)
                mape = (error / filas.real.replace(0, np.nan)).abs().mean() * 100
                self.assertAlmostEqual(mape, registro.mape, places=4)

    def test_analisis_real(self):
        catalogo = motor.catalogo()
        prueba = catalogo[catalogo.split == "test"]
        for clase in ("relojes", "calzado"):
            with self.subTest(clase=clase):
                ruta = RAIZ / prueba.loc[prueba.clase == clase, "ruta"].iloc[0]
                with Image.open(ruta) as imagen:
                    resultado = motor.analizar(imagen.convert("RGB"))
                self.assertFalse(resultado["avisos"])
                self.assertEqual(resultado["principal"]["modelo"], "ConvNeXt + LoRA")
                self.assertEqual(resultado["principal"]["clase"], clase)
                self.assertEqual(resultado["cnn"]["mapa"].size, imagen.size)
                self.assertEqual(resultado["demanda"]["disponible"], motor.mapeo()[clase]["serie_valida"])
                vecinos = resultado["vecinos"]
                self.assertEqual(len({v["id"] for v in vecinos}), 5)
                self.assertTrue(all(catalogo.loc[v["id"], "split"] == "train" for v in vecinos))
                self.assertTrue((np.diff([v["similitud"] for v in vecinos]) <= 0).all())

    def test_respaldo(self):
        ruta = motor.catalogo().query("split == 'test'").ruta.iloc[0]
        with Image.open(RAIZ / ruta) as imagen, self.assertLogs(level="ERROR"):
            with patch.object(motor, "cargar_lora", side_effect=FileNotFoundError):
                resultado = motor.analizar(imagen.convert("RGB"))
        self.assertIn("respaldo", resultado["principal"]["modelo"])
        self.assertEqual(resultado["principal"]["clase"], resultado["cnn"]["clase"])
        self.assertEqual(len(resultado["vecinos"]), 5)
        self.assertTrue(resultado["avisos"])

    def test_comparacion(self):
        resumen = pd.read_csv(EXP / "ablation_summary.csv")
        for variante in TASAS:
            with self.subTest(variante=variante):
                self.assertTrue((PESOS / f"{variante}.pt").is_file())
                datos = pd.read_csv(SALIDA / f"{variante}.csv").set_index("split")
                historial = pd.read_csv(SALIDA / f"historial_{variante}.csv")
                filas = resumen[resumen.variante == f"{variante} (comparación)"]
                self.assertEqual(datos.loc["test", "mejor_epoca"], historial.loc[historial.val_f1.idxmax(), "epoca"])
                self.assertAlmostEqual(historial.segundos.mean(), datos.loc["test", "segundos_por_epoca"])
                for split in ("val", "test"):
                    self.assertEqual(datos.loc[split, "n"], (motor.catalogo().split == split).sum())
                    for metrica in ("accuracy", "f1_macro"):
                        valor = filas[(filas.split == split) & (filas.metrica == metrica)].valor.item()
                        self.assertAlmostEqual(valor, datos.loc[split, metrica])

    def test_carga_invalida(self):
        app = AppTest.from_file(str(RAIZ / "frontend/app_streamlit.py"), default_timeout=60).run()
        app.file_uploader[0].set_value(("invalida.jpg", b"archivo sin imagen", "image/jpeg")).run()
        self.assertFalse(app.exception)
        self.assertIn("No pudimos abrir", app.error[0].value)
        self.assertTrue(next(b for b in app.button if b.label == "Analizar producto").disabled)

    def test_reiniciar_ejemplo(self):
        app = AppTest.from_file(str(RAIZ / "frontend/app_streamlit.py"), default_timeout=60).run()
        selector = app.selectbox(key="ejemplo_0")
        inicial = selector.value
        calzado = next(opcion for opcion in selector.options if opcion.startswith("Calzado"))
        selector.select(calzado).run()
        next(b for b in app.button if b.label == "Analizar producto").click().run()
        self.assertEqual(app.session_state["analisis"][1], calzado)
        next(b for b in app.button if b.label == "Empezar de nuevo").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("analisis", app.session_state)
        self.assertEqual(app.selectbox(key="ejemplo_1").value, inicial)
        self.assertTrue(any(t.value == inicial for t in app.text))

    def test_evaluacion(self):
        app = AppTest.from_file(str(RAIZ / "frontend/app_streamlit.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        modelos = next(t.value for t in app.dataframe if "Modelo" in t.value)
        self.assertEqual(set(modelos.Modelo), {"CNN propia", "Solo cabeza", "LoRA", "Full Fine-Tuning"})
        self.assertTrue(modelos["Segundos por época"].gt(0).all())
        app.radio[0].set_value("Público del catálogo").run()
        cobertura = next(t.value for t in app.dataframe if "Fotos de prueba" in t.value)
        self.assertEqual(cobertura["Fotos de prueba"].sum(), (motor.catalogo().split == "test").sum())
        lora = pd.read_csv(EXP / "transfer/predicciones_lora_test.csv")
        self.assertEqual(cobertura["Errores LoRA"].sum(), (lora.clase_real != lora.clase_predicha).sum())
        self.assertEqual(cobertura["Errores CNN"].sum(), len(pd.read_csv(EXP / "cnn/errores_cnn.csv")))
        for variante in ("AE", "VAE"):
            next(s for s in app.selectbox if s.label == "Figura").select(f"{variante} · t-SNE").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("vecinos de la misma clase en dos dimensiones" in c.value.lower()
                                for c in app.caption))
        figura = next(s for s in app.selectbox if s.label == "Figura")
        figura.select("Comparación de visión · F1 por época").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)

    def test_interfaz(self):
        app = AppTest.from_file(str(RAIZ / "frontend/app_streamlit.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        ruta = RAIZ / motor.catalogo().query("split == 'test' and clase == 'relojes'").ruta.iloc[0]
        app.file_uploader[0].set_value((ruta.name, ruta.read_bytes(), "image/jpeg")).run()
        botones = {boton.label: boton for boton in app.button}
        botones["Analizar producto"].click().run()
        self.assertFalse(app.exception)
        anterior = app.session_state["analisis"][2]["principal"]
        with patch.object(motor, "analizar", side_effect=AssertionError("Inferencia repetida")):
            app.multiselect(key="conjuntos").select("test").run()
            app.selectbox(key="eval_split").select("Prueba").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["analisis"][2]["principal"], anterior)
            tabla = next(t.value for t in app.dataframe if "Conjunto" in t.value)
            self.assertFalse(tabla.empty)
            self.assertTrue(tabla["Conjunto"].eq("Prueba").all())
            next(b for b in app.button if b.label == "Restablecer filtros").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.multiselect(key="conjuntos").value, [])

    def test_fechas(self):
        app = AppTest.from_file(str(RAIZ / "frontend/app_streamlit.py"), default_timeout=60).run()
        inicio, fin = app.date_input(key="desde").value, app.date_input(key="hasta").value
        app.date_input(key="desde").set_value(fin).run()
        app.date_input(key="hasta").set_value(inicio).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label == "Intercambiar fechas").click().run()
        self.assertEqual(app.date_input(key="desde").value, inicio)
        self.assertEqual(app.date_input(key="hasta").value, fin)
        for n in (13, 26, 52):
            next(b for b in app.button if b.label == f"{n} semanas").click().run()
            self.assertFalse(app.exception)
            ventas = motor.ventas()
            categoria = next(s.value for s in app.selectbox if s.label == "Categoría de ventas")
            serie = ventas.loc[ventas.categoria == categoria, "semana"]
            self.assertEqual((serie.dt.date >= app.date_input(key="desde").value).sum(), n)
