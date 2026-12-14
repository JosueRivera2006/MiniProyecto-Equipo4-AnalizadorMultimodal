"""UD9: pronostico semanal por categoria. Ejecutar desde la raiz del repositorio."""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
ARCHS = ('RNN', 'LSTM', 'GRU')
SPLITS = ('train', 'val', 'test')

class SeqRegressor(nn.Module):
    def __init__(self, kind, hidden=32):
        super().__init__()
        self.rnn = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[kind](1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={'week':'semana', 'category':'categoria', 'units':'unidades', 'partition':'split', 'categoría':'categoria'})
    required = {'semana', 'categoria', 'unidades', 'split'}
    if not required.issubset(df.columns):
        raise ValueError(f'Faltan columnas: {required - set(df.columns)}; disponibles: {list(df.columns)}')
    df = df[list(sorted(required))].copy()
    if df.isna().any().any():
        raise ValueError('Hay valores nulos en las columnas requeridas.')
    df['semana'] = pd.to_datetime(df['semana'], errors='raise').dt.normalize()
    df['unidades'] = pd.to_numeric(df['unidades'], errors='raise')
    df['categoria'] = df['categoria'].astype(str).str.strip()
    df['split'] = df['split'].astype(str).str.strip().str.lower().replace({'validation':'val','valid':'val','validacion':'val','validación':'val','prueba':'test','entrenamiento':'train'})
    if not df['split'].isin(SPLITS).all() or not np.isfinite(df['unidades']).all() or (df['unidades'] < 0).any():
        raise ValueError('Split desconocido o unidades invalidas.')
    if df.duplicated(['categoria','semana']).any():
        raise ValueError('Hay semanas duplicadas por categoria.')
    if df.groupby('semana')['split'].nunique().gt(1).any():
        raise ValueError('Las categorias no tienen cortes temporales compatibles.')
    periods = df.groupby('split')['semana'].agg(['min','max'])
    if not all(s in periods.index for s in SPLITS):
        raise ValueError('Se requieren train, val y test.')
    if not periods.loc['train','max'] < periods.loc['val','min'] or not periods.loc['val','max'] < periods.loc['test','min']:
        raise ValueError('Los cortes no respetan el orden train < val < test.')
    return df.sort_values(['categoria','semana']).reset_index(drop=True)


def make_windows(g, window):
    g = g.sort_values('semana').reset_index(drop=True)
    if len(g) < window+3 or not g['semana'].diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise ValueError('Serie corta o con huecos semanales; revisar con rol 1.')
    y = g['unidades'].to_numpy(dtype=np.float32)
    train = y[g['split'].eq('train')]
    if len(train) <= window:
        raise ValueError('Train no contiene suficientes semanas para la ventana.')
    mean, std = float(train.mean()), float(train.std()) or 1.0
    z = (y-mean)/std
    parts = {}
    for s in SPLITS:
        idx = np.array([i for i in range(window,len(y)) if g.loc[i,'split']==s],dtype=int)
        if not len(idx):
            raise ValueError(f'Sin ventanas para {s}.')
        X = np.stack([z[i-window:i] for i in idx])[:,:,None]
        parts[s] = (torch.from_numpy(X),torch.from_numpy(z[idx]),idx)
    return g, z, mean, std, parts


def metrics(real, pred):
    mask = real > 0
    return {'rmse':float(np.sqrt(np.mean((real-pred)**2))),
            'mape':float(np.mean(np.abs((real[mask]-pred[mask])/real[mask]))*100) if mask.any() else None,
            'cobertura_mape':float(mask.mean()),'n_semanas':len(real),'n_mape':int(mask.sum())}


def train_model(arch, parts, epochs, hidden, device):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = SeqRegressor(arch,hidden).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=0.001)
    loss_fn = nn.MSELoss()
    X,y,_ = parts['train']; Xv,yv,_ = parts['val']
    loader = DataLoader(TensorDataset(X,y),batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    best_loss = float('inf'); best = None; curves = []
    for epoch in range(1,epochs+1):
        model.train(); total=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step()
            total += loss.item()*len(xb)
        model.eval()
        with torch.no_grad(): vl=loss_fn(model(Xv.to(device)),yv.to(device)).item()
        curves.append({'epoca':epoch,'train_loss':total/len(X),'val_loss':vl})
        if vl < best_loss:
            best_loss=vl; best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best); model.eval()
    return model,curves


def predict(model, X, mean, std, device):
    with torch.no_grad():
        out=model(X.to(device)).cpu().numpy()*std+mean
    return np.maximum(out,0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',default='data/ventas_semanales.csv')
    p.add_argument('--mapa',default='data/mapa_categorias.json')
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--models',nargs='+',choices=ARCHS,default=list(ARCHS))
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--out',default='experiments/ud9')
    p.add_argument('--weights',default='models/ud9')
    args=p.parse_args()
    if min(args.window,args.epochs,args.hidden)<1: p.error('window, epochs y hidden deben ser positivos')
    df=load_data(args.csv)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    mapa=json.loads(Path(args.mapa).read_text(encoding='utf-8'))
    series=mapa['series']
    cortes=mapa['cortes']
    unknown=set(df['categoria'])-set(series)
    if unknown:
        raise ValueError(f'Categorias no contempladas en el mapa: {sorted(unknown)}')
    missing={cat for cat,info in series.items() if info['serie_valida']}-set(df['categoria'])
    if missing:
        raise ValueError(f'Faltan series validas: {sorted(missing)}')
    groups=[]; audit=[]
    for cat,g in df.groupby('categoria'):
        if not series[cat]['serie_valida']:
            audit.append({'categoria':cat,'estado':'EXCLUIDA: serie no valida segun rol 1'})
            print(f'EXCLUIDA {cat}: serie no valida segun rol 1')
            continue
        try:
            for s in SPLITS:
                expected=pd.date_range(cortes[s][0],cortes[s][1],freq='7D')
                actual=pd.DatetimeIndex(g.loc[g['split'].eq(s),'semana'].sort_values())
                if not actual.equals(expected):
                    raise ValueError(f'{cat}: fechas de {s} no coinciden con mapa_categorias.json')
            prepared=make_windows(g,args.window); groups.append((cat,prepared))
            for s in SPLITS:
                dates=g.loc[g['split'].eq(s),'semana']
                audit.append({'categoria':cat,'split':s,'inicio':dates.min(),'fin':dates.max(),'semanas':len(dates),'ventanas':len(prepared[-1][s][2]),'estado':'OK'})
        except ValueError as e:
            audit.append({'categoria':cat,'estado':str(e)})
            print(f'ERROR {cat}: {e}')
    pd.DataFrame(audit).to_csv(out/'auditoria_demanda.csv',index=False)
    print(f'Categorias validas: {len(groups)}/{df.categoria.nunique()} | ventana: {args.window} | horizonte: 1 semana | seed: {SEED}')
    if len(groups)!=sum(bool(info['serie_valida']) for info in series.values()):
        raise SystemExit('Auditoria fallida: revisar las series validas antes de entrenar.')
    if not groups: raise SystemExit('No hay categorias validas para entrenar.')
    if args.audit_only: return
    weights=Path(args.weights); weights.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    scores=[]; history=[]; demand=[]; predictions=[]; selections=[]
    for j,(cat,(g,z,mean,std,parts)) in enumerate(groups):
        print(f'Entrenando {cat} ...',flush=True)
        models={}; val_scores={}
        fig,ax=plt.subplots(figsize=(8,4))
        for arch in args.models:
            model,curves=train_model(arch,parts,args.epochs,args.hidden,device)
            models[arch]=model
            for s in ('val','test'):
                X,y,idx=parts[s]; real=g.iloc[idx]['unidades'].to_numpy(); pred=predict(model,X,mean,std,device)
                score=metrics(real,pred)
                scores.append({'categoria':cat,'modelo':arch,'split':s,**score})
                if s=='val': val_scores[arch]=score['rmse']
                for i,r,pr in zip(idx,real,pred): predictions.append({'categoria':cat,'modelo':arch,'split':s,'semana':g.loc[i,'semana'],'real':r,'pronostico':pr})
            history.extend({'categoria':cat,'modelo':arch,**c} for c in curves)
            ax.plot([c['epoca'] for c in curves],[c['train_loss'] for c in curves],label=f'{arch} train')
            ax.plot([c['epoca'] for c in curves],[c['val_loss'] for c in curves],'--',label=f'{arch} val')
            torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'modelo':arch,'categoria':cat,'window':args.window,'hidden':args.hidden,'mean':mean,'std':std,'seed':SEED},weights/f'cat_{j:03d}_{arch.lower()}.pt')
        ax.set(title=f'Curvas de entrenamiento: {cat}',xlabel='Epoca',ylabel='MSE normalizado'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'loss_{j:03d}.png',dpi=150); plt.close(fig)
        chosen=min(val_scores,key=val_scores.get)
        future=g['semana'].iloc[-1]+pd.Timedelta(days=7)
        next_val=float(predict(models[chosen],torch.from_numpy(z[-args.window:].reshape(1,-1,1)),mean,std,device)[0])
        selections.append({'categoria':cat,'modelo':chosen,'rmse_val':val_scores[chosen],'checkpoint':str(weights/f'cat_{j:03d}_{chosen.lower()}.pt')})
        for row in g.itertuples(): demand.append({'categoria':cat,'semana':row.semana,'unidades':row.unidades,'pronostico':None,'modelo':chosen})
        demand.append({'categoria':cat,'semana':future,'unidades':None,'pronostico':next_val,'modelo':chosen})
        fig,ax=plt.subplots(figsize=(9,4)); ax.plot(g['semana'],g['unidades'],label='Demanda real'); ax.plot([g['semana'].iloc[-1],future],[g['unidades'].iloc[-1],next_val],'o--',label=f'Pronostico {chosen}'); ax.set(title=cat,ylabel='Unidades',xlabel='Semana'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/f'demanda_{j:03d}.png',dpi=150); plt.close(fig)
    for name,rows in [('metricas_demanda',scores),('curvas_entrenamiento',history),('demanda',demand),('predicciones_test_val',predictions),('modelos_elegidos',selections)]: pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    print(pd.DataFrame(scores).to_string(index=False)); print(f'Resultados: {out} | Pesos: {weights}')

if __name__=='__main__': main()
