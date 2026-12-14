"""Servicio de inferencia UD9. Carga los checkpoints sin volver a entrenar."""
import json
from pathlib import Path
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class SeqRegressor(nn.Module):
    def __init__(self, kind, hidden=32):
        super().__init__()
        self.rnn = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[kind](
            1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


def obtener_demanda(clase, raiz=ROOT):
    """Recibe una clase visual del catálogo; devuelve historial y pronóstico."""
    raiz = Path(raiz)
    mapa = json.loads((raiz / 'data/mapa_categorias.json').read_text(encoding='utf-8'))
    info = mapa['clase_a_serie'].get(clase)
    if not info or not info['serie_valida']:
        return {'disponible': False, 'clase': clase,
                'motivo': 'No existe una serie de demanda válida para esta clase.'}
    categoria = info['serie']
    elegidos = pd.read_csv(raiz / 'experiments/ud9/modelos_elegidos.csv')
    fila = elegidos.loc[elegidos['categoria'].eq(categoria)].iloc[0]
    ckpt = torch.load(raiz / fila['checkpoint'], map_location='cpu', weights_only=True)
    if ckpt['categoria'] != categoria or ckpt['modelo'] != fila['modelo']:
        raise ValueError('Checkpoint incompatible con la selección de modelos.')
    datos = pd.read_csv(raiz / 'data/ventas_semanales.csv', parse_dates=['semana'])
    serie = datos.loc[datos['categoria'].eq(categoria)].sort_values('semana')
    ventana = ckpt['window']
    if len(serie) < ventana:
        raise ValueError('Historial insuficiente para realizar el pronóstico.')
    x = torch.tensor(serie['unidades'].tail(ventana).to_numpy(), dtype=torch.float32)
    x = ((x - ckpt['mean']) / ckpt['std']).reshape(1, ventana, 1)
    modelo = SeqRegressor(ckpt['modelo'], ckpt['hidden'])
    modelo.load_state_dict(ckpt['state_dict'])
    modelo.eval()
    with torch.inference_mode():
        pronostico = max(0.0, float((modelo(x) * ckpt['std'] + ckpt['mean']).item()))
    futura = serie['semana'].iloc[-1] + pd.Timedelta(days=7)
    historial = [{'semana': fecha.strftime('%Y-%m-%d'), 'unidades': float(unidades)}
                 for fecha, unidades in zip(serie['semana'], serie['unidades'])]
    return {'disponible': True, 'clase': clase, 'categoria': categoria,
            'modelo': ckpt['modelo'], 'historial': historial,
            'semana_futura': futura.strftime('%Y-%m-%d'), 'pronostico': pronostico}
