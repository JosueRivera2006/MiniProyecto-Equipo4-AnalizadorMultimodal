# Datos del proyecto

Los datos originales **no se suben al repositorio** porque pesan demasiado (más de 500 MB).
Cada integrante debe descargarlos de Kaggle y colocarlos en esta carpeta.

## 1. Fashion Product Images (Small)

- Enlace: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
- Uso: catálogo de imágenes de prendas (clasificación, transferencia y espacio latente).
- Descomprimir en `data/fashion/` para que quede así:

```
data/fashion/
├── images/        # unas 44 000 imágenes (id.jpg)
└── styles.csv     # etiquetas de cada prenda
```

> La carpeta `myntradataset/` que viene dentro del zip es una copia repetida y no se usa.

## 2. Brazilian E-Commerce Public Dataset by Olist

- Enlace: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Uso: series de ventas semanales por categoría (pronóstico de demanda).
- Descomprimir los 9 CSV en `data/olist/`. Los archivos locales son (la tabla de traducciones es de referencia):

```
data/olist/
├── olist_orders_dataset.csv
├── olist_order_items_dataset.csv
├── olist_products_dataset.csv
└── product_category_name_translation.csv
```

## Requisitos

- Tener cuenta en Kaggle (es gratis) para poder descargar.
- No cambiar los nombres de las carpetas ni de los archivos, porque el código los busca con esas rutas.

## Archivos que genera el Rol 1 (sí van en el repo)

Después de correr `python data/get_data.py` desde la raíz se crean los archivos de intercambio que usan los demás roles:

| Archivo | Contenido |
|---|---|
| `catalogo.csv` + `clases.json` | ID, ruta, clase y split de cada imagen |
| `ventas_semanales.csv` + `mapa_categorias.json` | Semana, categoría, unidades, split temporal y mapeo clase ↔ Olist |