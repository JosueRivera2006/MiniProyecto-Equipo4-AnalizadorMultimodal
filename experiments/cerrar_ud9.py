"""Cierre UD9: audita artefactos existentes, exporta ablación y casos reales.
Ejecutar desde la raíz: python experiments/cerrar_ud9.py
No entrena modelos ni modifica archivos de otros roles.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.demanda import obtener_demanda

OUT = ROOT / 'experiments/ud9'
MODELS = {'RNN', 'LSTM', 'GRU'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metricas(real, pred):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    mask = real > 0
    return (float(np.sqrt(np.mean((real-pred)**2))),
            float(np.mean(np.abs((real[mask]-pred[mask])/real[mask]))*100) if mask.any() else np.nan,
            float(mask.mean()))


def tabla(df):
    def cell(x):
        if pd.isna(x):
            return 'N/D'
        return f'{x:.2f}' if isinstance(x, (float, np.floating)) else str(x)
    return '\n'.join(['| ' + ' | '.join(df.columns) + ' |',
                      '| ' + ' | '.join(['---']*len(df.columns)) + ' |'] +
                     ['| ' + ' | '.join(cell(x) for x in row) + ' |' for row in df.itertuples(index=False, name=None)])


def main():
    mapa = json.loads((ROOT/'data/mapa_categorias.json').read_text())
    ventas = pd.read_csv(ROOT/'data/ventas_semanales.csv', parse_dates=['semana'])
    pred = pd.read_csv(OUT/'predicciones_test_val.csv', parse_dates=['semana'])
    scores = pd.read_csv(OUT/'metricas_demanda.csv')
    elegidos = pd.read_csv(OUT/'modelos_elegidos.csv')
    demanda = pd.read_csv(OUT/'demanda.csv', parse_dates=['semana'])
    cats = sorted(k for k,v in mapa['series'].items() if v['serie_valida'])
    require(set(elegidos.categoria)==set(cats) and len(elegidos)==len(cats), 'Selección incompleta.')
    require(set(pred.categoria)==set(cats) and set(scores.categoria)==set(cats), 'Categorías inesperadas.')
    require(not pred.duplicated(['categoria','modelo','split','semana']).any(), 'Predicciones duplicadas.')
    require(not scores.duplicated(['categoria','modelo','split']).any(), 'Métricas duplicadas.')
    require(set(pred.split)=={'val','test'} and set(scores.split)=={'val','test'}, 'Splits inesperados.')
    require(set(pred.modelo)==MODELS and set(scores.modelo)==MODELS, 'Faltan arquitecturas.')
    require(not ventas.duplicated(['categoria','semana']).any(), 'Ventas duplicadas.')
    require(np.isfinite(pred[['real','pronostico']].to_numpy()).all() and (pred[['real','pronostico']]>=0).all().all(), 'Predicciones inválidas.')
    rows, cases, selected, eligibility, checks = [], [], [], [], []
    for cat in cats:
        serie = ventas[ventas.categoria.eq(cat)].sort_values('semana').copy()
        serie['anterior'] = serie.unidades.shift(1)
        train = serie[serie.split.eq('train')].unidades
        rules = mapa.get('regla_serie_valida', {})
        mean, coverage = float(train.mean()), float((train>0).mean())
        cumple = mean >= rules.get('min_media_semanal', 5) and coverage >= rules.get('min_proporcion_semanas_con_venta', .8)
        eligibility.append({'categoria':cat,'media_train':mean,'cobertura_train':coverage,'cumple_regla_en_train':cumple})
        chosen = elegidos[elegidos.categoria.eq(cat)].iloc[0]
        require((ROOT/chosen.checkpoint).is_file(), f'Checkpoint faltante: {chosen.checkpoint}')
        val = scores[(scores.categoria==cat)&(scores.split=='val')]
        require(len(val)==3 and chosen.modelo==val.loc[val.rmse.idxmin(),'modelo'], f'Selección no coincide con validación: {cat}')
        for split in ('val','test'):
            actual = serie[serie.split.eq(split)].copy()
            expected = pd.date_range(*mapa['cortes'][split],freq='7D')
            require(pd.DatetimeIndex(actual.semana).equals(expected), f'Cortes no coinciden: {cat}/{split}')
            for model in sorted(MODELS):
                p = pred[(pred.categoria==cat)&(pred.modelo==model)&(pred.split==split)].sort_values('semana')
                require(pd.DatetimeIndex(p.semana).equals(expected), f'Fechas no coinciden: {cat}/{model}/{split}')
                require(np.allclose(p.real, actual.unidades), f'Objetivos distintos de ventas: {cat}/{model}/{split}')
                m = metricas(p.real, p.pronostico)
                old = scores[(scores.categoria==cat)&(scores.modelo==model)&(scores.split==split)]
                require(len(old)==1 and np.allclose(m, old[['rmse','mape','cobertura_mape']].iloc[0].to_numpy(float), rtol=1e-5, atol=1e-6, equal_nan=True), f'Métricas no coinciden: {cat}/{model}/{split}')
                if split=='test':
                    rows.append({'categoria':cat,'modelo':model,'split':split,'rmse':m[0],'mape':m[1],'cobertura_mape':m[2],'semanas':len(p)})
                    if model==chosen.modelo:
                        p=p.copy(); p['error_absoluto']=(p.pronostico-p.real).abs()
                        p['error_porcentual']=100*p.error_absoluto/p.real.replace(0,np.nan)
                        worst=p.sort_values(['error_absoluto','semana'],ascending=[False,True]).iloc[0]
                        cases.append({'categoria':cat,'modelo':model,'semana':worst.semana.strftime('%Y-%m-%d'), 'real':worst.real,'pronostico':worst.pronostico,'error_absoluto':worst.error_absoluto,'error_porcentual':worst.error_porcentual,'tipo':'sobreestimación' if worst.pronostico>worst.real else 'subestimación' if worst.pronostico<worst.real else 'sin error'})
                        baseline=metricas(actual.unidades,actual.anterior)
                        selected.append({'categoria':cat,'modelo':model,'rmse_val':chosen.rmse_val,'rmse_test':m[0],'mape_test':m[1],'rmse_persistencia':baseline[0],'mape_persistencia':baseline[1]})
    for clase, info in mapa['clase_a_serie'].items():
        r=obtener_demanda(clase, raiz=ROOT)
        require(r['disponible']==info['serie_valida'], f'Disponibilidad incorrecta: {clase}')
        if r['disponible']:
            cat=info['serie']; future=demanda[(demanda.categoria==cat)&demanda.pronostico.notna()]
            hist=ventas[ventas.categoria.eq(cat)].sort_values('semana')
            require(len(future)==1 and r['categoria']==cat and r['modelo']==future.iloc[0].modelo, f'Modelo/serie incorrecto: {clase}')
            require(r['semana_futura']==future.iloc[0].semana.strftime('%Y-%m-%d') and np.isclose(r['pronostico'],future.iloc[0].pronostico,rtol=1e-5,atol=1e-5), f'Pronóstico no coincide: {clase}')
            require(r['semana_futura']==(hist.semana.iloc[-1]+pd.Timedelta(days=7)).strftime('%Y-%m-%d'), f'Fecha futura incorrecta: {clase}')
            require(len(r['historial'])==len(hist) and [x['semana'] for x in r['historial']]==hist.semana.dt.strftime('%Y-%m-%d').tolist() and np.allclose([x['unidades'] for x in r['historial']],hist.unidades), f'Historial incorrecto: {clase}')
        checks.append({'clase':clase,'serie':info['serie'],'disponible':r['disponible'],'modelo':r.get('modelo',''),'semana_futura':r.get('semana_futura',''),'pronostico':r.get('pronostico',np.nan),'estado':'OK'})
    require(not obtener_demanda('clase_no_existente',raiz=ROOT)['disponible'], 'Clase desconocida no controlada.')
    checks.append({'clase':'clase_no_existente','disponible':False,'estado':'OK'})
    results=pd.DataFrame(rows); cases=pd.DataFrame(cases); selected=pd.DataFrame(selected); checks=pd.DataFrame(checks); eligibility=pd.DataFrame(eligibility)
    require(len(results)==len(cats)*3, 'Comparación incompleta.')
    ablation=[]
    for r in results.itertuples(index=False):
        for label, value in [('RMSE',r.rmse),('MAPE_pct',r.mape),('Cobertura_MAPE_pct',100*r.cobertura_mape)]:
            ablation.append({'modulo':'UD9','variante':f'{r.categoria} / {r.modelo}','split':'test','metrica':label,'valor':value})
    pd.DataFrame(ablation).to_csv(OUT/'ablacion_ud9.csv',index=False)
    cases.to_csv(OUT/'casos_error.csv',index=False)
    selected.to_csv(OUT/'comparacion_persistencia.csv',index=False)
    checks.to_csv(OUT/'pruebas_backend.csv',index=False)
    eligibility.to_csv(OUT/'elegibilidad_train.csv',index=False)
    fig, axes=plt.subplots(len(cats),1,figsize=(10,2.65*len(cats)),squeeze=False)
    for ax, r in zip(axes[:,0],cases.itertuples(index=False)):
        p=pred[(pred.categoria==r.categoria)&(pred.modelo==r.modelo)&(pred.split=='test')].sort_values('semana')
        ax.plot(p.semana,p.real,'o-',label='Real',markersize=3); ax.plot(p.semana,p.pronostico,'s--',label='Pronóstico',markersize=3)
        ax.axvline(pd.Timestamp(r.semana),color='gray',linestyle=':',label='Mayor error absoluto')
        ax.set_title(f'{r.categoria} — {r.modelo}'); ax.set_ylabel('Unidades'); ax.legend(loc='best',fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(OUT/'casos_error.png',dpi=150); plt.close(fig)
    lines=['# UD9 — evaluación final e integración (hito 3)', '', '## Comparativa en prueba', '',
           'Se verificaron las predicciones con las ventas originales, las fechas y las métricas guardadas. Se comparan las tres arquitecturas en las mismas semanas, con historial observado y horizonte de una semana. No se seleccionó ningún modelo con test.', '',
           tabla(results[['categoria','modelo','rmse','mape','cobertura_mape','semanas']]), '',
           'RMSE se expresa en unidades; MAPE, en porcentaje; la cobertura es una fracción. Las curvas de entrenamiento y demanda se encuentran en `experiments/ud9/loss_*.png` y `demanda_*.png`.', '',
           '## Modelos seleccionados y referencia de persistencia', '',
           tabla(selected), '', 'La referencia de persistencia usa la venta real de la semana inmediatamente anterior. No modifica la selección por validación. Un RMSE menor que el de persistencia indica mejora en estas semanas, no una garantía de generalización.', '',
           '## Casos reales de error', '', 'Para cada categoría se localizó la semana de test con mayor error absoluto del modelo seleccionado. Los valores proceden de las predicciones guardadas, no de ejemplos simulados.', '', tabla(cases), '']
    for r in cases.itertuples(index=False):
        lines.append(f'- {r.categoria}: el {r.semana}, {r.modelo} estimó {r.pronostico:.2f} frente a {r.real:.0f} unidades reales ({r.tipo}; error absoluto de {r.error_absoluto:.2f}).' + (' Una demanda pequeña puede amplificar MAPE.' if 0<r.real<=10 else '') + ' Las causas comerciales concretas no se identifican con las variables disponibles.')
    lines += ['', '![Casos de error](../experiments/ud9/casos_error.png)', '', '## Contrato de fusión tardía', '',
              'El clasificador visual produce una etiqueta del catálogo y el orquestador llama a `obtener_demanda(clase)` de `backend.demanda`. El módulo devuelve `disponible`, `categoria`, `modelo`, `historial`, `semana_futura` y `pronostico` cuando corresponde; en clases sin serie retorna `disponible=False` y `motivo`. La fusión consiste en unir por categoría la clasificación visual, la recuperación Top-5 y la demanda, no en concatenar tensores ni reentrenar conjuntamente los modelos.', '',
              '```python', 'from backend.demanda import obtener_demanda', 'demanda = obtener_demanda(clase_predicha)', '# Adjuntar demanda al resultado de clasificación y recuperación.', '```', '',
              tabla(checks), '', 'Estas pruebas validan el servicio y su contrato de entrada/salida; no certifican por sí solas que el orquestador ni la interfaz grupal ya estén integrados. La prueba de extremo a extremo corresponde al equipo.', '',
              '## Limitaciones y auditoría ética', '', 'Los pronósticos corresponden a ventas históricas de Olist, no a demanda actual ni a preferencias individuales. El tamaño reducido, los cambios de mercado, los picos y las categorías con escasas ventas limitan la representatividad. La clasificación visual errónea puede enlazar una categoría incorrecta; la interfaz debe indicar disponibilidad y distinguir estimaciones de datos observados. No se imputan pronósticos a clases sin serie válida.', '',
              'La normalización se ajustó con train. Como control adicional, se revisó la regla de elegibilidad del rol 1 en train para las categorías incluidas:', '', tabla(eligibility), '',
              'Este control no verifica por sí mismo cómo se decidió inicialmente el conjunto de categorías. Si el rol 1 usó todo el historial para esa selección, debe documentarse como decisión de alcance y posible sesgo de selección; los escaladores y ventanas del entrenamiento permanecen separados cronológicamente.', '',
              '## Reproducción y entrega', '', 'Desde la raíz: `python experiments/cerrar_ud9.py`. El script no reentrena. Exporta `ablacion_ud9.csv` (insumo para `experiments/ablation_summary.csv` que consolida el rol 6), `casos_error.csv`, `casos_error.png`, `comparacion_persistencia.csv`, `pruebas_backend.csv` y `elegibilidad_train.csv`. La sección previa `docs/UD9_pronostico.md` contiene la configuración y los resultados de los hitos 1 y 2.', '']
    (ROOT/'docs').mkdir(exist_ok=True)
    (ROOT/'docs/UD9_hito3.md').write_text('\n'.join(lines),encoding='utf-8')
    print('CASOS REALES DE ERROR (test, mayor error absoluto por categoria)')
    print(cases.to_string(index=False)); print('\nCOMPARACION CON PERSISTENCIA'); print(selected.to_string(index=False))
    print(f'\nOK: {len(results)} comparaciones en test, {len(cases)} casos de error, {len(checks)} pruebas del backend.')
    print('Informe: docs/UD9_hito3.md | Ablacion: experiments/ud9/ablacion_ud9.csv')
    print('Pendiente: validar la integracion en la app del rol 6.')


if __name__=='__main__':
    main()
