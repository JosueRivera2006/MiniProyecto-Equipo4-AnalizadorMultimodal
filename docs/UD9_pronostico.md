# UD9 — Pronóstico semanal de demanda

## Hito 1: preparación de series temporales

Se utilizó el archivo `data/ventas_semanales.csv`, generado por el rol 1 a partir de Olist, y el mapeo de categorías `data/mapa_categorias.json`. Se respetaron las categorías válidas definidas por el equipo: bolsos y accesorios, maletas y mochilas, perfumería y relojes. Ropa y calzado quedaron excluidas según el criterio de cobertura y media semanal del rol 1.

| Partición | Inicio | Fin | Semanas por categoría | Ventanas |
|---|---|---|---:|---:|
| Train | 2017-01-16 | 2018-02-26 | 59 | 51 |
| Validación | 2018-03-05 | 2018-05-21 | 12 | 12 |
| Test | 2018-05-28 | 2018-08-20 | 13 | 13 |

Se construyeron ventanas de ocho semanas para predecir la semana siguiente. La partición se asignó según la fecha objetivo de cada ventana. Se permitió usar observaciones anteriores ya conocidas para formar las ventanas de validación y prueba, sin incluir valores futuros. La media y desviación estándar se calcularon únicamente con entrenamiento. La evaluación es de un paso adelante con historial observado, no un pronóstico recursivo de varias semanas. Se utilizó la semilla 42.

## Hito 2: entrenamiento de modelos secuenciales

Se entrenaron RNN, LSTM y GRU por separado para cada una de las cuatro categorías, para un total de 12 modelos. Se usaron PyTorch, 32 unidades ocultas, 60 épocas, Adam con tasa de aprendizaje 0.001, lotes de 16 y MSE sobre valores normalizados. Se conservó el estado con menor pérdida de validación por arquitectura y se eligió la arquitectura de cada categoría por RMSE de validación en unidades originales. Las predicciones negativas se limitaron a cero. RMSE se expresa en unidades y MAPE en porcentaje; MAPE excluye objetivos iguales a cero.

### Resultados de prueba

| Categoría | Modelo | RMSE | MAPE (%) |
|---|---|---:|---:|
| Bolsos y accesorios | RNN | 8.90 | 42.93 |
| Bolsos y accesorios | LSTM | 9.75 | 50.18 |
| Bolsos y accesorios | GRU | 9.44 | 47.36 |
| Maletas y mochilas | RNN | 6.32 | 75.50 |
| Maletas y mochilas | LSTM | 5.74 | 62.64 |
| Maletas y mochilas | GRU | 5.73 | 64.02 |
| Perfumería | RNN | 14.49 | 29.26 |
| Perfumería | LSTM | 14.45 | 28.38 |
| Perfumería | GRU | 14.32 | 27.51 |
| Relojes | RNN | 27.91 | 20.97 |
| Relojes | LSTM | 29.66 | 22.29 |
| Relojes | GRU | 28.41 | 19.90 |

La cobertura de MAPE fue del 100 % en validación y prueba para las cuatro series. La selección se realizó por validación, no por los resultados de prueba.

| Categoría | Modelo seleccionado | RMSE validación | Pronóstico 2018-08-27 |
|---|---|---:|---:|
| Bolsos y accesorios | RNN | 6.99 | 24.82 |
| Maletas y mochilas | LSTM | 2.34 | 12.95 |
| Perfumería | RNN | 10.21 | 43.06 |
| Relojes | GRU | 51.01 | 85.19 |

Los valores de la última columna son estimaciones en unidades, no ventas observadas. En particular, maletas y mochilas presenta errores relativos altos en prueba. Una posible explicación es que los valores de demanda bajos amplifican los errores porcentuales; se deben revisar las semanas específicas en `predicciones_test_val.csv` para confirmar los casos. No se ha demostrado que los modelos superen una referencia ingenua ni que generalicen a ventas actuales. El conjunto es histórico y limitado en tamaño.

## Reproducción y uso

Desde la raíz del repositorio, con las dependencias instaladas:

```bash
python experiments/entrenar_demanda.py --audit-only
python experiments/entrenar_demanda.py --epochs 60
```

- `experiments/ud9/auditoria_demanda.csv`: auditoría temporal.
- `experiments/ud9/metricas_demanda.csv`: métricas completas de validación y prueba.
- `experiments/ud9/curvas_entrenamiento.csv` y `loss_*.png`: curvas de pérdida.
- `experiments/ud9/predicciones_test_val.csv`: predicciones para análisis de errores.
- `experiments/ud9/demanda.csv` y `demanda_*.png`: historial y pronóstico.
- `experiments/ud9/modelos_elegidos.csv`: selección y rutas a checkpoints.
- `models/ud9/`: 12 checkpoints entrenados.

Para integrar el backend, colocar `servicio_demanda_ud9.py` como `backend/demanda.py` y utilizar `from backend.demanda import obtener_demanda`. La función recibe una clase visual, como `relojes` o `camisetas`, y devuelve la disponibilidad de serie, historial y pronóstico cuando corresponde. El entrenamiento no se repite durante la inferencia.

Esta nota técnica aporta la sección UD9 al manual grupal; no sustituye el manual completo ni la integración de las otras unidades.
