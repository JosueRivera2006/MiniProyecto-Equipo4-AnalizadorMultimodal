import pandas as pd
import streamlit as st

from backend.orquestador import RAIZ
from backend.services.evaluacion import cobertura, interpretar_tsne
from frontend.demanda import CONJUNTOS, nombre

FILTROS = {"unidad": "Unidad", "variante": "Variante", "split": "Conjunto", "metrica": "Métrica"}
UNIDADES = {"UD6": "UD6 · Clasificación", "UD7": "UD7 · Transferencia",
            "UD8": "UD8 · Similitud", "UD9": "UD9 · Demanda"}
METRICAS = {
    "accuracy": "Exactitud", "f1_macro": "F1 macro", "mse_recon": "Error de reconstrucción",
    "parametros_entrenables": "Parámetros entrenables", "segundos_por_epoca": "Segundos por época",
    "mejor_epoca": "Mejor época", "parametros_entrenables_pct": "Parámetros entrenables (%)",
    "acierto_top5_generadas": "Acierto en imágenes generadas", "precision@5": "Precisión@5",
    "recall@5": "Recall@5", "acierto@5": "Acierto@5", "MAPE_pct": "MAPE (%)",
    "Cobertura_MAPE_pct": "Cobertura de MAPE (%)", "epocas": "Épocas", "lote": "Tamaño del lote",
}
VISION = {"cnn": "CNN propia", "cabeza": "Solo cabeza", "lora": "LoRA", "full": "Full Fine-Tuning"}

FIGURAS = {
    "CNN · Matriz de confusión": "figures/cnn_matriz_confusion.png",
    "CNN · Grad-CAM de aciertos": "figures/cnn_gradcam_aciertos.png",
    "CNN · Grad-CAM de errores": "figures/cnn_gradcam_errores.png",
    "CNN · Curvas": "figures/cnn_curvas.png",
    "ConvNeXt · Curvas originales de cabeza y LoRA": "figures/transfer_curvas.png",
    "AE · t-SNE": "figures/tsne_ae.png",
    "VAE · t-SNE": "figures/tsne_vae.png",
    "AE · Reconstrucción": "figures/recon_ae.png",
    "VAE · Reconstrucción": "figures/recon_vae.png",
    "AE, VAE y cGAN · Curvas": "figures/curvas_perdida.png",
    "cGAN · Muestras": "figures/cgan_muestras.png",
    "Demanda · Errores en prueba": "ud9/casos_error.png",
}


def limpiar_filtros():
    for campo in FILTROS:
        st.session_state[f"eval_{campo}"] = "Todos"


def resumen_vision(tabla):
    datos = tabla[tabla.variante.str.endswith(" (comparación)") & tabla.split.isin(["test", "corrida"])]
    if datos.empty:
        return
    resumen = datos.pivot(index="variante", columns="metrica", values="valor")
    resumen.index = resumen.index.str.removesuffix(" (comparación)")
    campos = ["accuracy", "f1_macro", "parametros_entrenables_pct", "segundos_por_epoca"]
    if not set(campos + ["epocas", "lote"]).issubset(resumen) or not set(VISION).issubset(resumen.index):
        st.info("La comparación está incompleta. Abajo podés revisar los resultados individuales.")
        return
    st.subheader("Clasificación · Resultados en prueba")
    if resumen.epocas.nunique() == resumen.lote.nunique() == 1:
        st.caption(f"Las cuatro variantes se entrenaron durante {int(resumen.epocas.iloc[0])} épocas "
                   f"con lotes de {int(resumen.lote.iloc[0])}. El tiempo incluye entrenamiento y validación.")
    else:
        st.warning("Las corridas tienen distintas épocas o tamaños de lote. Revisá los filtros antes de comparar.")
    salida = resumen.loc[list(VISION), campos].rename(index=VISION, columns=METRICAS)
    st.dataframe(salida.rename_axis("Modelo").reset_index(), hide_index=True, width="stretch",
                 column_config={METRICAS[c]: st.column_config.NumberColumn(format="%.4f") for c in campos})
    st.caption("Full Fine-Tuning ajusta toda la red. LoRA entrena adaptadores y la cabeza. "
               "Estas corridas son independientes de los pesos usados en «Analizar producto».")


def comparar(tabla):
    tabla["split"] = tabla.split.replace({**CONJUNTOS, "corrida": "Corrida", "generado": "Generado"})
    tabla["categoria"] = tabla.categoria.fillna("—").map(nombre)
    tabla["metrica"] = tabla.metrica.replace(METRICAS)
    tabla["variante"] = tabla.variante.replace({
        **VISION, **{f"{k} (comparación)": f"{v} (comparación)" for k, v in VISION.items()},
        "ae": "AE", "vae": "VAE", "cgan": "cGAN", "gradual": "Descongelación gradual",
        "ae (checkpoint)": "AE (checkpoint)", "vae (checkpoint)": "VAE (checkpoint)",
        "lora (checkpoint)": "LoRA (checkpoint)", "cabeza (checkpoint)": "Solo cabeza (checkpoint)",
    })
    for campo, columna in zip(FILTROS, st.columns(4)):
        opciones = ["Todos", *sorted(tabla[campo].unique())]
        clave = f"eval_{campo}"
        if st.session_state.get(clave) not in opciones:
            st.session_state[clave] = "Todos"
        opcion = columna.selectbox(FILTROS[campo], opciones, key=clave,
                                   format_func=lambda valor: UNIDADES.get(valor, valor))
        if opcion != "Todos":
            tabla = tabla[tabla[campo] == opcion]
    st.dataframe(tabla.rename(columns={**FILTROS, "categoria": "Categoría", "valor": "Valor",
                                       "fuente": "Fuente"}), hide_index=True, width="stretch",
                 column_config={"Valor": st.column_config.NumberColumn(format="%.6g")})
    st.caption(f"{len(tabla)} resultados · En «Corrida» encontrás los parámetros y tiempos disponibles.")


def revisar_errores(carpeta):
    catalogo = pd.read_csv(RAIZ / "data/catalogo.csv")
    errores = pd.read_csv(carpeta / "cnn/errores_cnn.csv")
    ruta_lora = carpeta / "transfer/predicciones_lora_test.csv"
    lora = pd.read_csv(ruta_lora) if ruta_lora.is_file() else None
    grupo = st.radio("Agrupar las fotos de prueba por", ["Clase", "Público del catálogo"], horizontal=True)
    campo = "clase" if grupo == "Clase" else "gender"
    tasas = cobertura(catalogo, errores, lora, campo)
    if campo == "clase":
        tasas[campo] = tasas[campo].map(nombre)
    else:
        tasas[campo] = tasas[campo].replace({
            "Girls": "Niñas", "Boys": "Niños", "Men": "Hombres", "Women": "Mujeres",
        })
        st.caption("Son etiquetas comerciales del artículo. No se infieren atributos de las personas en las fotos.")
    st.dataframe(tasas.rename(columns={campo: grupo}), hide_index=True, width="stretch")
    if lora is None:
        st.info("Solo se muestran los resultados de la CNN porque falta la evaluación de LoRA.")
    st.caption("Se usan los pesos originales de la app. Un error al clasificar puede llevar a consultar "
               "ventas de otra categoría. Revisá los grupos con pocas fotos antes de sacar conclusiones. "
               "La mezcla de productos también afecta las tasas y una diferencia por sí sola no demuestra sesgo.")
    st.markdown("**Ejemplos del conjunto de prueba**")
    fallo = errores.iloc[0]
    st.write(f"Clasificación · En la foto {fallo.id}, la CNN predijo «{nombre(fallo.clase_predicha)}» "
             f"y el catálogo indica «{nombre(fallo.clase_real)}».")
    if lora is not None:
        fallos = lora[lora.clase_real != lora.clase_predicha]
        if not fallos.empty:
            error = fallos.iloc[0]
            st.write(f"LoRA · En la foto {error.id}, el modelo predijo «{nombre(error.clase_predicha)}» "
                     f"y el catálogo indica «{nombre(error.clase_real)}».")
    vecino = pd.read_csv(carpeta / "latente/errores_ae.csv").iloc[0]
    st.write(f"Similitud · Para el producto {vecino.id_consulta} ({nombre(vecino.clase_consulta)}), "
             "ninguno de los cinco resultados del AE pertenece a su clase.")
    caso = pd.read_csv(carpeta / "ud9/casos_error.csv").nlargest(1, "error_absoluto").iloc[0]
    fecha = pd.Timestamp(caso.semana)
    st.write(f"Demanda · En {nombre(caso.categoria)}, la semana del {fecha:%d/%m/%Y}, "
             f"{caso.modelo} estimó {caso.pronostico:.2f} unidades y se vendieron {caso.real:.0f}.")


def curvas_vision(carpeta):
    series = {}
    for variante, titulo in VISION.items():
        historial = pd.read_csv(carpeta / f"historial_{variante}.csv", index_col="epoca")
        series[titulo] = historial.val_f1
    st.line_chart(pd.DataFrame(series), x_label="Época", y_label="F1 macro de validación")
    st.caption("Para cada modelo se guardó la época con el F1 macro más alto en validación. "
               "La tabla superior muestra los resultados de esos pesos en prueba.")


def explicar_tsne(carpeta, modelo):
    resumenes = {}
    for variante in ("AE", "VAE"):
        ruta = carpeta / f"tsne_{variante.lower()}.csv"
        if ruta.is_file():
            resumenes[variante] = interpretar_tsne(ruta)
    resumen = resumenes[modelo]
    st.write(f"En los {resumen['total']:,} puntos de {modelo}, la clase más agrupada es "
             f"**{nombre(resumen['clase'])}**. En promedio, el {resumen['mejor']:.1%} de sus cinco "
             "vecinos más cercanos en este mapa pertenece a esa misma clase.")
    if resumen["pareja"]:
        a, b = resumen["pareja"]
        st.write(f"**{nombre(a)}** y **{nombre(b)}** forman el par de clases distintas que más veces "
                 "aparece entre puntos vecinos. Esto sugiere similitud visual en la proyección.")
    tasas = " · ".join(f"{k} {v['proporcion']:.1%}" for k, v in resumenes.items())
    st.caption(f"Vecinos de la misma clase en dos dimensiones · {tasas}. "
               "t-SNE puede distorsionar las distancias. Para medir la recuperación en el espacio original "
               "usá Recall@5 de prueba en la tabla de ablación.")


def evidencia_fusion(ruta):
    casos = pd.read_csv(ruta)
    st.write("Se eligió la primera imagen de prueba por ID de cada clase. La categoría predicha la vincula "
             "con las semanas de prueba de Olist. Los dos catálogos no comparten identificadores de producto.")
    clase = st.selectbox("Clase de la foto", sorted(casos.clase_real.unique()), format_func=nombre)
    seleccion = casos[casos.clase_real == clase].copy()
    ejemplo = seleccion.iloc[0]
    st.caption(f"Foto {ejemplo.id_consulta} · Predicción visual {nombre(ejemplo.clase_predicha)} · "
               f"Ventas de {nombre(ejemplo.categoria)}")
    if seleccion.semana.isna().all():
        st.info("Esta categoría solo admite una recomendación visual.")
        return
    st.write("El artículo más parecido de la clase detectada se destaca si el pronóstico supera en más de "
             "10 % el promedio de las cuatro semanas anteriores. Si cae más de 10 %, se sugiere revisar "
             "la demanda. En los demás casos se mantiene la visibilidad. La venta real solo sirve de referencia.")
    columnas = {"semana": "Semana", "producto": "Artículo", "modelo": "Modelo", "promedio": "Media previa",
                "pronostico": "Estimación", "real": "Venta real", "accion": "Sugerencia"}
    st.dataframe(seleccion[list(columnas)].rename(columns=columnas), hide_index=True, width="stretch")


@st.fragment
def evaluar():
    carpeta = RAIZ / "experiments"
    with st.container(border=True, key="comparacion"):
        try:
            tabla = pd.read_csv(carpeta / "ablation_summary.csv")
            resumen_vision(tabla)
            titulo, accion = st.columns([3, 1], vertical_alignment="center")
            titulo.subheader("Tabla de ablación")
            titulo.caption("Filtrá los resultados por modelo, conjunto o métrica. La tabla superior queda como referencia.")
            accion.button("Limpiar filtros", icon=":material/restart_alt:", on_click=limpiar_filtros, width="stretch")
            comparar(tabla)
        except (OSError, ValueError, KeyError):
            st.warning("No pudimos cargar los resultados. Podés seguir consultando las figuras de abajo.")
        with st.expander("Cómo comparar las corridas"):
            st.write("La exactitud mide la proporción de aciertos. F1 macro da el mismo peso a cada clase. "
                     "En ambos casos, cuanto más cerca de 1, mejor. En los errores RMSE y MAPE, un valor menor es mejor.")
            st.write("Precisión@5 mide cuántos de los cinco vecinos son de la misma clase. "
                     "Recall@5 los compara con todos los artículos de esa clase en la galería.")
            st.write("UD7 · Usá las variantes «comparación» para contrastar tiempos y desempeño. "
                     "Las filas «checkpoint» evalúan los pesos originales disponibles. "
                     "La descongelación gradual se evaluó por separado, en tres etapas.")
            st.write("UD8 · Las filas «checkpoint» usan la galería guardada para el modelo elegido "
                     "y reconstruyen la otra con las fotos de entrenamiento. Pequeñas variaciones en los "
                     "vectores pueden cambiar el orden de vecinos muy parecidos. La cGAN usa muestras generadas.")
            st.write("UD9 · Los tres modelos comparten 13 semanas de prueba por categoría. "
                     "La elección usa el menor RMSE de validación.")
        with st.expander("Descongelación gradual de ConvNeXt"):
            try:
                etapas = pd.read_csv(carpeta / "comparacion_vision/historial_gradual.csv")
                st.write("Primero se entrenó la cabeza. Después se liberó el último grupo de ConvNeXt "
                         "y finalmente los dos últimos. La mejor época se eligió por F1 de validación.")
                st.dataframe(etapas[["epoca", "parametros_entrenables", "val_f1", "segundos"]].rename(
                    columns={"epoca": "Época", "parametros_entrenables": "Parámetros entrenables",
                             "val_f1": "F1 de validación", "segundos": "Segundos"}), hide_index=True, width="stretch")
            except (OSError, ValueError, KeyError):
                st.info("El historial gradual no está disponible.")
        with st.expander("Fusión tardía · Foto y demanda en prueba"):
            try:
                evidencia_fusion(carpeta / "escenarios_fusion.csv")
            except (OSError, ValueError, KeyError, IndexError):
                st.info("No se pudieron consultar los escenarios de prueba.")
        with st.expander("Auditoría ética · Errores reales y cobertura del catálogo"):
            try:
                revisar_errores(carpeta)
            except (OSError, ValueError, KeyError, IndexError):
                st.info("No están disponibles todos los registros de errores. Podés consultar las figuras.")
    with st.container(border=True, key="figuras"):
        st.subheader("Figuras de los experimentos")
        st.caption("Explorá en qué se equivocan los modelos y qué partes de las fotos influyen en sus decisiones.")
        opciones = [titulo for titulo, ruta in FIGURAS.items() if (carpeta / ruta).is_file()]
        curvas = "Comparación de visión · F1 por época"
        comparacion = carpeta / "comparacion_vision"
        if all((comparacion / f"historial_{v}.csv").is_file() for v in VISION):
            opciones.append(curvas)
        if not opciones:
            st.info("Las figuras todavía no están disponibles. Podés consultar los resultados en la tabla.")
            return
        figura = st.selectbox("Figura", opciones)
        if figura == curvas:
            try:
                curvas_vision(comparacion)
            except (OSError, ValueError, KeyError, AttributeError):
                st.warning("No pudimos leer las curvas de validación. Elegí otra figura.")
            return
        st.image(str(carpeta / FIGURAS[figura]), width=850)
        if figura.endswith("t-SNE"):
            try:
                explicar_tsne(carpeta / "latente", figura.split()[0])
            except (OSError, ValueError, KeyError, IndexError):
                st.info("Faltan coordenadas válidas para interpretar esta proyección.")
        elif figura == "CNN · Matriz de confusión":
            st.caption("La diagonal muestra los aciertos. Las demás celdas indican qué categorías confundió la CNN.")
        if figura == "CNN · Grad-CAM de aciertos":
            st.caption("En la segunda columna, la activación roja se concentra en el torso de la "
                       "camisa a cuadros. En la primera, la CNN acierta la camiseta aunque también "
                       "resalta los brazos. El contexto puede influir incluso en un acierto.")
        elif figura == "CNN · Grad-CAM de errores":
            st.caption("La primera camiseta se clasificó como perfume. El mapa resalta el fondo "
                       "a ambos lados de la cabeza. Es una señal para revisar la dependencia del "
                       "encuadre, aunque el mapa por sí solo no demuestra la causa del error.")
