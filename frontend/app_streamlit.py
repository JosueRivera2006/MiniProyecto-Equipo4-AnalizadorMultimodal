from base64 import b64decode
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from backend import orquestador as motor
from backend.services.pipeline import servicio
from frontend.demanda import explorar, historial, indicadores, mostrar_serie, nombre
from frontend.evaluacion import evaluar

st.set_page_config(page_title="Analizador multimodal · Equipo 4", page_icon=":material/analytics:", layout="wide")
st.html(Path(__file__).with_name("estilos.css"))


def cabecera():
    with st.container(key="cabecera", horizontal=True, vertical_alignment="center"):
        st.html("""
        <div class="marca">
            <div class="simbolo" aria-hidden="true"><i></i><i></i><i></i></div>
            <div><h1>Analizador multimodal</h1><p>Catálogo de moda y demanda estacional</p></div>
        </div>
        """)
        with st.popover("Guía rápida", icon=":material/help_outline:"):
            st.markdown("**Analizar producto**")
            st.write("Subí una foto o elegí un ejemplo. Al analizarlo vas a ver la categoría, "
                     "los productos más parecidos y las ventas de esa categoría.")
            st.markdown("**Explorar demanda**")
            st.write("Compará semanas de una categoría. Con Restablecer filtros volvés al historial "
                     "completo y al pronóstico, si está disponible.")
            st.markdown("**Evaluación**")
            st.write("Consultá los resultados de las pruebas y las figuras que explican los aciertos y errores.")


@st.cache_data
def ejemplos():
    opciones = {}
    catalogo = motor.catalogo()
    prueba = catalogo[catalogo.split == "test"]
    for clase, grupo in prueba.groupby("clase"):
        for producto, fila in grupo.iterrows():
            ruta = motor.RAIZ / fila.ruta
            if ruta.is_file():
                opciones[f"{nombre(clase)} · {producto}"] = ruta
                break
    return opciones


def leer_imagen(origen):
    with Image.open(origen, formats=("JPEG", "PNG")) as imagen:
        imagen.thumbnail((1200, 1200))
        return ImageOps.exif_transpose(imagen).convert("RGB")


def reiniciar():
    st.session_state.pop("analisis", None)
    st.session_state.carga += 1


def seleccionar():
    st.session_state.setdefault("carga", 0)
    archivo = st.file_uploader("Subí una foto en JPG o PNG", type=["jpg", "jpeg", "png"],
                               key=f"foto_{st.session_state.carga}")
    if archivo is not None:
        try:
            return leer_imagen(BytesIO(archivo.getvalue())), archivo.name
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            st.error("No pudimos abrir esta foto. Quitala con la × y elegí otra imagen JPG o PNG.")
            return None, None
    try:
        opciones = ejemplos()
    except motor.ERRORES:
        opciones = {}
    if not opciones:
        st.info("No hay fotos de ejemplo disponibles. Subí una imagen para empezar.")
        return None, None
    lista = sorted(opciones, key=lambda texto: not texto.startswith("Relojes"))
    ejemplo = st.selectbox("O elegí un ejemplo del catálogo", lista, key=f"ejemplo_{st.session_state.carga}")
    try:
        return leer_imagen(opciones[ejemplo]), ejemplo
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        st.warning("Esta foto del catálogo no se puede abrir. Elegí otro ejemplo o subí una foto.")
        return None, None


def tarjetas(vecinos):
    st.subheader("Productos similares")
    st.caption("Ordenados de mayor a menor parecido visual. Cuanto más cerca de 1 esté la similitud, "
               "más se parecen las imágenes.")
    pendientes = False
    for columna, producto in zip(st.columns(5), vecinos):
        with columna.container(border=True, key=f"vecino_{producto['id']}"):
            try:
                foto = leer_imagen(motor.RAIZ / producto["ruta"])
                st.image(ImageOps.pad(foto, (300, 235), color="white"), width="stretch")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                st.caption("Foto pendiente")
                pendientes = True
            st.markdown(f"**{nombre(producto['clase'])}** · {producto['id']}")
            st.caption(f"Similitud · {producto['similitud']:.3f}")
    if pendientes:
        with st.expander("¿Por qué faltan algunas fotos?"):
            st.write("El catálogo conserva los resultados aunque falten fotos en esta computadora. "
                     "Para verlas, copiá los JPG de Fashion Product Images (Small) en "
                     "`data/fashion/images/` con su ID original.")


def vista_previa(imagen, etiqueta):
    st.subheader("Vista previa")
    if imagen is None:
        st.info("Cuando elijas una foto, vas a verla acá antes de analizarla.")
        return
    foto, guia = st.columns([1, 1.3], vertical_alignment="center", gap="medium")
    foto.image(ImageOps.pad(imagen, (340, 305), color="white"), width="stretch")
    with guia:
        st.text(etiqueta)
        st.markdown("**¿Qué vas a ver al analizarla?**")
        st.markdown(":material/category: La categoría detectada y su confianza.\n\n"
                    ":material/image_search: Cinco productos parecidos del catálogo.\n\n"
                    ":material/monitoring: Las ventas de la categoría y, cuando sea posible, su pronóstico.")


def mostrar_resultado(original, identificador, resultado):
    principal, cnn = resultado["principal"], resultado["cnn"]
    st.subheader("Resultado del análisis")
    st.text(identificador)
    foto, mapa, clase = st.columns([1, 1, 1.25], vertical_alignment="center")
    foto.image(ImageOps.pad(original, (300, 280), color="white"), caption="Original", width="stretch")
    if cnn:
        gradcam = leer_imagen(BytesIO(b64decode(cnn["mapa_png_base64"])))
        mapa.image(ImageOps.pad(gradcam, (300, 280), color="white"),
                   caption="Grad-CAM de la CNN", width="stretch")
    if principal:
        clase.markdown(f"**{principal['modelo']}**")
        clase.progress(principal["probabilidad"], text=f"Confianza · {principal['probabilidad']:.2%}")
        clase.caption("La confianza indica qué tan segura está la predicción. Puede haber errores.")
    else:
        clase.warning("No pudimos identificar la categoría. Podés explorar las ventas manualmente.")
    if cnn:
        mensaje = f"La CNN identificó {nombre(cnn['clase'])} ({cnn['probabilidad']:.2%})."
        if cnn["clase"] != principal["clase"]:
            st.warning(f"{mensaje} Para consultar las ventas usamos {nombre(principal['clase'])}, "
                       "la categoría que eligió LoRA.")
        else:
            st.caption(mensaje)
        st.caption("El amarillo señala las zonas de la foto que más influyeron en la decisión de la CNN.")
    for aviso in resultado["avisos"]:
        st.warning(aviso)


def recomendar(resultado):
    sugerencia = resultado["recomendacion"]
    accion = sugerencia["accion"]
    if accion == "sin_clase" or not resultado["vecinos"]:
        return
    with st.container(border=True, key="recomendacion"):
        st.subheader("Recomendación para el catálogo")
        if accion == "sin_coincidencia":
            st.write("Los cinco artículos más parecidos son de otras clases. Revisá la foto antes de elegir uno.")
            return
        producto = sugerencia["producto"]
        clase = nombre(resultado["principal"]["clase"])
        st.write(f"El artículo **{producto}** es el más parecido de la clase «{clase}» "
                 f"entre los cinco resultados (similitud {sugerencia['similitud']:.3f}).")
        if accion == "solo_visual":
            st.caption("La sugerencia se basa en la foto. No hay datos suficientes para comparar demanda.")
            return
        serie = resultado["demanda"]
        mensaje = {"destacar": "Considerá destacar este artículo",
                   "mantener": "Mantené la visibilidad actual del artículo",
                   "revisar": "Revisá la demanda antes de darle más visibilidad"}[accion]
        st.markdown(f"**{mensaje}.** Para «{nombre(serie['categoria'])}» se estiman "
                    f"**{serie['pronostico']:.2f} unidades** frente a un promedio de "
                    f"{sugerencia['promedio']:.2f} en las últimas {sugerencia['semanas']} semanas "
                    f"({sugerencia['variacion_pct']:+.1f} %).")
        st.caption(f"Se considera estable una variación de hasta ±{sugerencia['margen_pct']:.0f} %. "
                   "Esta regla usa ventas históricas de Olist por categoría. No estima ventas individuales.")


def analizar():
    resumen = st.empty()
    entrada, vista = st.columns([1, 1.9], gap="medium")
    with entrada.container(border=True, key="entrada"):
        st.subheader("Foto del producto")
        st.caption("Para obtener mejores resultados, usá un solo artículo sobre un fondo claro.")
        imagen, etiqueta = seleccionar()
        if st.button("Analizar producto", type="primary", icon=":material/search:",
                     width="stretch", disabled=imagen is None):
            with st.spinner("Identificando el producto y buscando coincidencias…"):
                st.session_state.analisis = (imagen, etiqueta, servicio.analizar(imagen))
        if "analisis" in st.session_state or st.session_state.get(f"foto_{st.session_state.carga}"):
            st.button("Empezar de nuevo", icon=":material/restart_alt:", width="stretch", on_click=reiniciar)

    ultimo = st.session_state.get("analisis")
    with vista.container(border=True, key="resultado"):
        if imagen is None or not ultimo or etiqueta != ultimo[1] or imagen != ultimo[0]:
            vista_previa(imagen, etiqueta)
            return
        mostrar_resultado(*ultimo)
    resultado = ultimo[2]
    principal, serie = resultado["principal"], resultado["demanda"]
    if principal:
        categoria = serie.get("categoria")
        with resumen.container():
            indicadores([
                ("Clase detectada", nombre(principal["clase"]), principal["modelo"], "#66DAA2"),
                ("Confianza", f"{principal['probabilidad']:.2%}", "Clasificación de la foto", "#62B9FF"),
                ("Productos similares", str(len(resultado["vecinos"])), "Coincidencias del catálogo", "#E3ECFA"),
                ("Categoría de ventas", nombre(categoria) if categoria else "Sin categoría",
                 "Historial de Olist", "#FFBB79"),
            ])
    if resultado["vecinos"]:
        tarjetas(resultado["vecinos"])
        recomendar(resultado)
    if serie and serie["categoria"]:
        st.subheader("Demanda histórica")
        try:
            mostrar_serie(historial(serie["categoria"]), serie)
        except motor.ERRORES:
            st.warning("No pudimos cargar las ventas de esta categoría. Probá de nuevo más tarde.")
    elif serie:
        st.info(serie["motivo"])


cabecera()
producto, demanda, evaluacion = st.tabs(["Analizar producto", "Explorar demanda", "Evaluación"])
with producto:
    analizar()
with demanda:
    explorar()
with evaluacion:
    evaluar()
