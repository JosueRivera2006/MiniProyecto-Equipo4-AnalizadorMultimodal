# Analizador Multimodal de E-Commerce y Demanda Estacional

Equipo 4 · Sistemas Inteligentes

## Arranque

Desde la raíz del clon, con Python 3.10 o posterior y un entorno virtual activo, ejecutá

```sh
python -m pip install -r requirements.txt
python -m streamlit run frontend/app_streamlit.py
```

La aplicación admite CPU y usa CUDA cuando está disponible para visión. Para detenerla, presioná Ctrl+C en la terminal.

## Datos y modelos

- **Datos.** La interfaz lee `data/catalogo.csv`, `clases.json`, `ventas_semanales.csv` y `mapa_categorias.json` de la carpeta `data/`. Los CSV originales de Olist y `styles.csv` solo se necesitan para regenerar los datos. Las fuentes y la preparación están en [data/README.md](data/README.md).
- **Fotos.** Los JPG locales se excluyen de Git. Para ver las tarjetas y los ejemplos, extraé la carpeta `images/` de Fashion Product Images (Small) en `data/fashion/images/`. También podés copiar solo los JPG que enumera la columna `ruta` del catálogo. Sin esas fotos podés subir una imagen propia y consultar los IDs, clases y similitudes. Reiniciá la app tras instalar los archivos.
- **Clasificación.** `models/convnext_lora.pt` contiene la cabeza y los adaptadores. En el primer análisis torchvision descarga la base ConvNeXt-Tiny de ImageNet y la guarda en la caché de PyTorch. Para una demo sin conexión, ejecutá un análisis antes y comprobá que aparezca ConvNeXt + LoRA. La CNN de `models/cnn.pt` genera Grad-CAM y sirve de respaldo.
- **Recuperación.** Conservá juntos `backend/latente/elegido.json`, `ids_galeria.csv` y `embeddings_galeria.npy`, con los pesos correspondientes de `models/latente/`. El índice usa productos de entrenamiento. Cambiar el orden de los IDs desalinearía los vectores.
- **Demanda.** El orquestador en `backend/orquestador.py` consulta la serie asociada a la clase principal. UD9 requiere `experiments/ud9/modelos_elegidos.csv` y los checkpoints que indica en `models/ud9/`. El pronóstico cubre la semana posterior al historial de Olist. Ropa y calzado solo tienen historial.

## Uso

1. En **Analizar producto**, subí un JPG o PNG o elegí un ejemplo local. Pulsá **Analizar producto**. El mapa explica la clase de la CNN. La consulta de demanda sigue la clase del modelo principal incluso cuando las predicciones difieren.
2. En **Explorar demanda**, cambiá **Desde** y **Hasta** por separado. Los atajos incluyen las últimas 13, 26 o 52 semanas observadas y la fecha del pronóstico si existe. **Todo el período** recupera las fechas originales. **Restablecer filtros** también quita la selección de conjuntos y conserva la categoría.
3. En **Evaluación**, filtrá `experiments/ablation_summary.csv` y elegí una figura. Cada fila identifica su fuente. Las filas de checkpoint se calcularon con `experiments.entrenar_transfer.evaluar` sobre los cargadores de validación y prueba, con `CrossEntropyLoss`. Los porcentajes se obtienen de los parámetros entrenables divididos entre el total de cada arquitectura. Las mejores épocas de los pesos de cabeza y LoRA son 6 y 7, mientras que el CSV del entrenamiento registra 5 y 3. El equipo debe conciliar ambas corridas antes de atribuir sus métricas a los mismos pesos.
