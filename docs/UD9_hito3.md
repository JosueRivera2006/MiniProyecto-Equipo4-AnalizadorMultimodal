# UD9 — evaluación final e integración (hito 3)

## Comparativa en prueba

Se verificaron las predicciones con las ventas originales, las fechas y las métricas guardadas. Se comparan las tres arquitecturas en las mismas semanas, con historial observado y horizonte de una semana. No se seleccionó ningún modelo con test.

| categoria | modelo | rmse | mape | cobertura_mape | semanas |
| --- | --- | --- | --- | --- | --- |
| bolsos_accesorios | GRU | 9.44 | 47.36 | 1.00 | 13 |
| bolsos_accesorios | LSTM | 9.75 | 50.18 | 1.00 | 13 |
| bolsos_accesorios | RNN | 8.90 | 42.93 | 1.00 | 13 |
| maletas_mochilas | GRU | 5.73 | 64.02 | 1.00 | 13 |
| maletas_mochilas | LSTM | 5.74 | 62.64 | 1.00 | 13 |
| maletas_mochilas | RNN | 6.32 | 75.50 | 1.00 | 13 |
| perfumeria | GRU | 14.32 | 27.51 | 1.00 | 13 |
| perfumeria | LSTM | 14.45 | 28.38 | 1.00 | 13 |
| perfumeria | RNN | 14.49 | 29.26 | 1.00 | 13 |
| relojes | GRU | 28.41 | 19.90 | 1.00 | 13 |
| relojes | LSTM | 29.66 | 22.23 | 1.00 | 13 |
| relojes | RNN | 27.91 | 20.97 | 1.00 | 13 |

RMSE se expresa en unidades; MAPE, en porcentaje; la cobertura es una fracción. Las curvas de entrenamiento y demanda se encuentran en `experiments/ud9/loss_*.png` y `demanda_*.png`.

## Modelos seleccionados y referencia de persistencia

| categoria | modelo | rmse_val | rmse_test | mape_test | rmse_persistencia | mape_persistencia |
| --- | --- | --- | --- | --- | --- | --- |
| bolsos_accesorios | RNN | 6.99 | 8.90 | 42.93 | 9.38 | 40.89 |
| maletas_mochilas | LSTM | 2.34 | 5.74 | 62.64 | 4.76 | 50.14 |
| perfumeria | RNN | 10.21 | 14.49 | 29.26 | 13.70 | 28.06 |
| relojes | GRU | 51.01 | 28.41 | 19.90 | 30.89 | 26.17 |

La referencia de persistencia usa la venta real de la semana inmediatamente anterior. No modifica la selección por validación. Un RMSE menor que el de persistencia indica mejora en estas semanas, no una garantía de generalización.

## Casos reales de error

Para cada categoría se localizó la semana de test con mayor error absoluto del modelo seleccionado. Los valores proceden de las predicciones guardadas, no de ejemplos simulados.

| categoria | modelo | semana | real | pronostico | error_absoluto | error_porcentual | tipo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bolsos_accesorios | RNN | 2018-07-30 | 44 | 25.85 | 18.15 | 41.25 | subestimación |
| maletas_mochilas | LSTM | 2018-08-06 | 24 | 12.88 | 11.12 | 46.33 | subestimación |
| perfumeria | RNN | 2018-07-30 | 70 | 43.38 | 26.62 | 38.02 | subestimación |
| relojes | GRU | 2018-07-30 | 157 | 100.56 | 56.44 | 35.95 | subestimación |

- bolsos_accesorios: el 2018-07-30, RNN estimó 25.85 frente a 44 unidades reales (subestimación; error absoluto de 18.15). Las causas comerciales concretas no se identifican con las variables disponibles.
- maletas_mochilas: el 2018-08-06, LSTM estimó 12.88 frente a 24 unidades reales (subestimación; error absoluto de 11.12). Las causas comerciales concretas no se identifican con las variables disponibles.
- perfumeria: el 2018-07-30, RNN estimó 43.38 frente a 70 unidades reales (subestimación; error absoluto de 26.62). Las causas comerciales concretas no se identifican con las variables disponibles.
- relojes: el 2018-07-30, GRU estimó 100.56 frente a 157 unidades reales (subestimación; error absoluto de 56.44). Las causas comerciales concretas no se identifican con las variables disponibles.

![Casos de error](../experiments/ud9/casos_error.png)

## Contrato de fusión tardía

El clasificador visual produce una etiqueta del catálogo y el orquestador llama a `obtener_demanda(clase)` de `backend.demanda`. El módulo devuelve `disponible`, `categoria`, `modelo`, `historial`, `semana_futura` y `pronostico` cuando corresponde; en clases sin serie retorna `disponible=False` y `motivo`. La fusión consiste en unir por categoría la clasificación visual, la recuperación Top-5 y la demanda, no en concatenar tensores ni reentrenar conjuntamente los modelos.

```python
from backend.demanda import obtener_demanda
demanda = obtener_demanda(clase_predicha)
# Adjuntar demanda al resultado de clasificación y recuperación.
```

| clase | serie | disponible | modelo | semana_futura | pronostico | estado |
| --- | --- | --- | --- | --- | --- | --- |
| camisetas | ropa | False |  |  | N/D | OK |
| camisas | ropa | False |  |  | N/D | OK |
| calzado | calzado | False |  |  | N/D | OK |
| relojes | relojes | True | GRU | 2018-08-27 | 85.19 | OK |
| bolsos | bolsos_accesorios | True | RNN | 2018-08-27 | 24.82 | OK |
| gafas_sol | bolsos_accesorios | True | RNN | 2018-08-27 | 24.82 | OK |
| mochilas | maletas_mochilas | True | LSTM | 2018-08-27 | 12.95 | OK |
| perfumes | perfumeria | True | RNN | 2018-08-27 | 43.06 | OK |
| clase_no_existente | N/D | False | N/D | N/D | N/D | OK |

Estas pruebas validan el servicio y su contrato de entrada/salida; no certifican por sí solas que el orquestador ni la interfaz grupal ya estén integrados. La prueba de extremo a extremo corresponde al equipo.

## Limitaciones y auditoría ética

Los pronósticos corresponden a ventas históricas de Olist, no a demanda actual ni a preferencias individuales. El tamaño reducido, los cambios de mercado, los picos y las categorías con escasas ventas limitan la representatividad. La clasificación visual errónea puede enlazar una categoría incorrecta; la interfaz debe indicar disponibilidad y distinguir estimaciones de datos observados. No se imputan pronósticos a clases sin serie válida.

La normalización se ajustó con train. Como control adicional, se revisó la regla de elegibilidad del rol 1 en train para las categorías incluidas:

| categoria | media_train | cobertura_train | cumple_regla_en_train |
| --- | --- | --- | --- |
| bolsos_accesorios | 22.93 | 1.00 | True |
| maletas_mochilas | 12.98 | 0.98 | True |
| perfumeria | 36.81 | 1.00 | True |
| relojes | 50.03 | 1.00 | True |

Este control no verifica por sí mismo cómo se decidió inicialmente el conjunto de categorías. Si el rol 1 usó todo el historial para esa selección, debe documentarse como decisión de alcance y posible sesgo de selección; los escaladores y ventanas del entrenamiento permanecen separados cronológicamente.

## Reproducción y entrega

Desde la raíz: `python experiments/cerrar_ud9.py`. El script no reentrena. Exporta `ablacion_ud9.csv` (insumo para `experiments/ablation_summary.csv` que consolida el rol 6), `casos_error.csv`, `casos_error.png`, `comparacion_persistencia.csv`, `pruebas_backend.csv` y `elegibilidad_train.csv`. La sección previa `docs/UD9_pronostico.md` contiene la configuración y los resultados de los hitos 1 y 2.
