from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from backend import orquestador as motor
from backend.services.pipeline import servicio

CONJUNTOS = {"train": "Entrenamiento", "val": "Validación", "test": "Prueba"}
NOMBRES = {
    "gafas_sol": "Gafas de sol", "bolsos_accesorios": "Bolsos y accesorios",
    "maletas_mochilas": "Maletas y mochilas", "perfumeria": "Perfumería",
}


def nombre(valor):
    return NOMBRES.get(valor, valor.replace("_", " ").capitalize())


def historial(categoria):
    datos = motor.ventas()
    return datos.loc[datos.categoria == categoria].copy()


def indicadores(tarjetas):
    for columna, (titulo, valor, detalle, color) in zip(st.columns(len(tarjetas)), tarjetas):
        columna.html(f"""
        <div class="indicador" style="--acento:{color}; --valor:{color}">
            <span>{escape(titulo)}</span><strong>{escape(valor)}</strong>
            <p>{escape(detalle)}</p>
        </div>""")


def grafica(datos, resultado, mostrar):
    datos = datos[["semana", "unidades"]].copy()
    datos["serie"] = "Ventas observadas"
    datos["origen"] = "Olist"
    if mostrar:
        futuro = pd.DataFrame([{
            "semana": pd.Timestamp(resultado["semana_futura"]),
            "unidades": resultado["pronostico"],
            "serie": "Pronóstico",
            "origen": resultado["modelo"],
        }])
        datos = pd.concat([datos, futuro], ignore_index=True)
    colores = alt.Scale(domain=["Ventas observadas", "Pronóstico"], range=["#54B4FF", "#FFB972"])
    datos["tramo"] = datos.semana.diff().gt(pd.Timedelta(weeks=1)).cumsum()
    base = alt.Chart(datos).encode(
        x=alt.X("semana:T", title=None, axis=alt.Axis(format="%d/%m/%y", tickCount=6)),
        y=alt.Y("unidades:Q", title="Unidades"),
        color=alt.Color("serie:N", scale=colores, legend=alt.Legend(
            title=None, orient="bottom", values=list(datos.serie.unique()))),
        tooltip=[alt.Tooltip("semana:T", title="Semana", format="%d/%m/%Y"),
                 alt.Tooltip("unidades:Q", title="Unidades", format=".2f"),
                 alt.Tooltip("origen:N", title="Fuente o modelo")],
    )
    linea = (base.transform_filter(alt.datum.serie == "Ventas observadas")
             .mark_line(strokeWidth=2.5).encode(detail="tramo:N"))
    puntos = base.mark_circle().encode(
        size=alt.condition(alt.datum.serie == "Pronóstico", alt.value(155), alt.value(38)),
        opacity=alt.value(1),
    )
    grafico = (linea + puntos).properties(height=255, background="transparent").configure_axis(
        gridColor="#2a394c", labelColor="#b4c7dc", titleColor="#b4c7dc", labelPadding=7,
    ).configure_legend(labelColor="#c6d6e6", labelFontSize=12).configure_view(stroke=None)
    st.altair_chart(grafico, width="stretch", theme=None)


def ultimas_semanas(datos, resultado, mostrar):
    st.subheader("Últimas semanas")
    filas = ""
    if mostrar:
        fecha = pd.Timestamp(resultado["semana_futura"])
        filas = (f'<tr class="estimacion"><td>{fecha:%d/%m/%Y} · Est.</td>'
                 f'<td>{resultado["pronostico"]:.2f}</td></tr>')
    for fila in datos.tail(5).iloc[::-1].itertuples():
        filas += f"<tr><td>{fila.semana:%d/%m/%Y}</td><td>{fila.unidades:,.0f}</td></tr>"
    st.html(f"""<table class="ventas"><thead><tr><th>Semana</th><th>Unidades</th></tr></thead>
            <tbody>{filas}</tbody></table>""")
    if mostrar:
        st.caption(f"Est. = estimación del modelo {resultado['modelo']}.")
    else:
        st.caption("Ventas registradas en el período seleccionado.")


def mostrar_serie(datos, resultado, incluir=True, vista="producto"):
    disponible = resultado["disponible"]
    mostrar = disponible and incluir
    if datos.empty:
        st.info("No hay ventas registradas con estos filtros. Ampliá el período o pulsá «Restablecer filtros».")
        if not mostrar:
            return
    if disponible:
        fecha = pd.Timestamp(resultado["semana_futura"])
        detalle = f"{resultado['modelo']} · {fecha:%d/%m/%Y}"
        estimacion = f"{resultado['pronostico']:.2f}" if mostrar else "Fuera del filtro"
    else:
        detalle, estimacion = "Solo ventas observadas", "Sin pronóstico"
    if not datos.empty:
        pico = datos.loc[datos.unidades.idxmax()]
        indicadores([
            ("Unidades vendidas", f"{datos.unidades.sum():,.0f}", f"{len(datos)} semanas observadas", "#66DAA2"),
            ("Promedio semanal", f"{datos.unidades.mean():,.2f}", "Unidades por semana", "#E3ECFA"),
            ("Mayor venta", f"{pico.unidades:,.0f}", f"Semana del {pico.semana:%d/%m/%Y}", "#62B9FF"),
            ("Pronóstico", estimacion, detalle, "#FFBB79"),
        ])
    if not disponible:
        st.info(resultado["motivo"])
    elif not incluir:
        st.info(f"El pronóstico del {fecha:%d/%m/%Y} está fuera de la selección. "
                "Usá «Restablecer filtros» para verlo junto al historial.")
    grafico, tabla = st.columns([2.3, 1])
    with grafico.container(border=True, key=f"grafico_{vista}"):
        st.subheader(f"Ventas semanales · {nombre(resultado['categoria'])}")
        st.caption("Datos históricos de Olist. Pasá el cursor por un punto para ver la fecha y las unidades.")
        grafica(datos, resultado, mostrar)
    with tabla.container(border=True, key=f"semanas_{vista}"):
        ultimas_semanas(datos, resultado, mostrar)


def cambiar_periodo(inicio, fin, limpiar=False):
    st.session_state.desde = inicio
    st.session_state.hasta = fin
    if limpiar:
        st.session_state.conjuntos = []


def invertir_fechas():
    cambiar_periodo(st.session_state.hasta, st.session_state.desde)


@st.fragment
def explorar():
    try:
        ventas = motor.ventas()
        categorias = sorted(ventas.categoria.dropna().unique())
    except motor.ERRORES:
        st.error("No pudimos cargar el historial de ventas. Probá de nuevo más tarde.")
        return
    if not categorias:
        st.info("Todavía no hay categorías con ventas para explorar.")
        return

    with st.container(border=True, key="filtros"):
        categoria_col, conjunto_col, desde_col, hasta_col = st.columns([1.25, 1.45, 1, 1])
        categoria = categoria_col.selectbox("Categoría de ventas", categorias, format_func=nombre)
        serie = historial(categoria)
        resultado = servicio.consultar_demanda(categoria=categoria)
        inicio, ultima = serie.semana.min().date(), serie.semana.max().date()
        fin = pd.Timestamp(resultado.get("semana_futura", ultima)).date()
        seleccion = []
        if "split" in serie:
            seleccion = conjunto_col.multiselect(
                "Conjunto", list(CONJUNTOS), format_func=CONJUNTOS.get, key="conjuntos",
                placeholder="Todos los conjuntos",
                help="Cada conjunto reúne semanas usadas para entrenar, validar o probar los modelos. "
                     "Dejá el campo vacío para incluir el pronóstico.",
            )

        # Al cambiar de serie, conservá las fechas que siguen disponibles.
        limites = st.session_state.get("limites")
        if limites != (inicio, fin):
            desde = st.session_state.get("desde", inicio)
            hasta = st.session_state.get("hasta", fin)
            if limites and hasta == limites[1]:
                hasta = fin
            cambiar_periodo(max(inicio, min(desde, fin)), max(inicio, min(hasta, fin)))
            st.session_state.limites = (inicio, fin)
        desde = desde_col.date_input("Desde", min_value=inicio, max_value=fin, format="DD/MM/YYYY", key="desde")
        hasta = hasta_col.date_input("Hasta", min_value=inicio, max_value=fin, format="DD/MM/YYYY", key="hasta")

        with st.container(horizontal=True, vertical_alignment="center"):
            for n in (13, 26, 52):
                comienzo = max(inicio, ultima - pd.Timedelta(weeks=n - 1))
                st.button(f"{n} semanas", on_click=cambiar_periodo, args=(comienzo, fin))
            st.button("Todo el período", on_click=cambiar_periodo, args=(inicio, fin))
            st.button("Restablecer filtros", icon=":material/restart_alt:", type="primary",
                      on_click=cambiar_periodo, args=(inicio, fin, True))
        st.caption("Podés cambiar cada fecha por separado. Los atajos toman las últimas semanas "
                   "observadas y mantienen el conjunto elegido.")

    if desde > hasta:
        st.warning("La fecha de inicio es posterior a la de fin. Podés intercambiarlas o corregir una sola.")
        st.button("Intercambiar fechas", icon=":material/swap_horiz:", on_click=invertir_fechas)
        return
    filas = serie.semana.dt.date.between(desde, hasta)
    if seleccion:
        filas &= serie.split.isin(seleccion)
    mostrar_serie(serie.loc[filas], resultado, not seleccion and desde <= fin <= hasta, vista="explorar")
