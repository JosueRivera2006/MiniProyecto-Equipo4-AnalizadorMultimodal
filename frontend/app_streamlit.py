from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

RUTA_VENTAS = Path(__file__).resolve().parents[1] / "data" / "ventas_semanales.csv"


def main():
    st.title("Analizador Multimodal de E-Commerce y Demanda Estacional")
    st.info("Clasificación, prendas similares y pronóstico pendientes de integración.")

    archivo = st.file_uploader("Subí una imagen", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        try:
            with Image.open(archivo, formats=("JPEG", "PNG")) as imagen:
                vista_previa = imagen.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("La imagen es inválida. Probá con otro archivo JPG o PNG.")
        else:
            st.image(vista_previa, caption="Vista previa")

    try:
        ventas = pd.read_csv(RUTA_VENTAS, usecols=["semana", "categoria", "unidades"])
        ventas["semana"] = pd.to_datetime(ventas["semana"], errors="raise")
        ventas["unidades"] = pd.to_numeric(ventas["unidades"], errors="raise")
    except FileNotFoundError:
        st.error("Falta data/ventas_semanales.csv. Generá los datos con python data/get_data.py.")
        return
    except (OSError, ValueError):
        st.error("No se pudo leer el historial de ventas.")
        return

    categorias = sorted(ventas["categoria"].dropna().unique())
    if not categorias:
        st.warning("No hay categorías de ventas disponibles.")
        return

    categoria = st.selectbox("Categoría", categorias)
    historial = ventas[ventas["categoria"] == categoria].sort_values("semana")
    st.subheader("Ventas semanales históricas")
    st.line_chart(historial, x="semana", y="unidades", x_label="Semana", y_label="Unidades")


if __name__ == "__main__":
    main()
