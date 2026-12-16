import argparse

import pandas as pd
import torch

from backend import transfer, vision
from experiments.entrenar_transfer import SEMILLA, entrenar, evaluar

SALIDA = vision.RAIZ / "experiments" / "comparacion_vision"
PESOS = vision.RAIZ / "models" / "comparacion_vision"
TASAS = {"full": 5e-5, "lora": 1e-3, "cabeza": 1e-3, "cnn": 1e-3}


def estado_cnn(modelo):
    # BatchNorm también necesita las medias y varianzas acumuladas.
    return {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}


def comparar(variante, epocas, lote):
    torch.manual_seed(SEMILLA)
    cnn = variante == "cnn"
    gradual = variante == "gradual"
    if gradual and epocas < 3:
        raise ValueError("La descongelación gradual requiere al menos tres épocas.")
    modulo = vision if cnn else transfer
    datos = modulo.cargadores(tam_lote=lote)
    modelo = vision.CNN() if cnn else transfer.construir_variante(variante)
    modelo.to(vision.DEVICE, memory_format=torch.channels_last)
    libres, total = transfer.contar_parametros(modelo)
    perdida = torch.nn.CrossEntropyLoss()
    lr = 1e-3 if gradual else TASAS[variante]
    print(f"{variante} · {libres:,}/{total:,} parámetros entrenables · {vision.DEVICE}", flush=True)
    torch.manual_seed(SEMILLA)
    pesos, mejor, historial = entrenar(
        modelo, datos, perdida, epocas, lr,
        guardar_estado=estado_cnn if cnn else transfer.pesos_entrenables, gradual=gradual,
    )
    config = dict(semilla=SEMILLA, epocas=epocas, lote=lote, lr=lr, mejor_epoca=mejor,
                  optimizador="AdamW", dispositivo=str(vision.DEVICE), hilos=torch.get_num_threads())
    if gradual:
        # Los grupos ausentes del mejor checkpoint deben recuperar la base de ImageNet.
        modelo = transfer.construir_variante(variante)
        config.update(etapa=historial[mejor - 1]["etapa"], lr_base=lr / 20)
        transfer.descongelar(modelo, config["etapa"])
        libres, total = transfer.contar_parametros(modelo)
    modelo.load_state_dict(pesos, strict=cnn or variante == "full")
    ruta = PESOS / f"{variante}.pt"
    if cnn:
        vision.guardar_checkpoint(modelo, ruta, config)
    else:
        # El ajuste completo se almacena en FP16 y se vuelve a evaluar en FP32.
        if variante in ("full", "gradual"):
            modelo.half()
        transfer.guardar_checkpoint(modelo, variante, ruta, config)
    recargado = vision.cargar_cnn(ruta) if cnn else transfer.cargar_modelo(ruta)
    filas = []
    for split in ("val", "test"):
        _, acc, f1 = evaluar(recargado, datos[split], perdida)
        filas.append(dict(variante=variante, split=split, accuracy=acc, f1_macro=f1,
                          parametros_entrenables=libres, parametros_totales=total,
                          parametros_entrenables_pct=100 * libres / total,
                          segundos_por_epoca=sum(h["segundos"] for h in historial) / epocas,
                          n=len(datos[split].dataset), **config))
        print(f"  {split} · accuracy {acc:.4f} · F1 macro {f1:.4f}", flush=True)
    pd.DataFrame(historial).to_csv(SALIDA / f"historial_{variante}.csv", index=False)
    pd.DataFrame(filas).to_csv(SALIDA / f"{variante}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Comparación de visión con pesos independientes de la app")
    parser.add_argument("--epocas", type=int, default=2)
    parser.add_argument("--lote", type=int, default=32)
    parser.add_argument("--variantes", nargs="+", choices=[*TASAS, "gradual"], default=list(TASAS))
    args = parser.parse_args()
    if args.epocas < 1 or args.lote < 1:
        parser.error("Usá al menos una época y un lote positivo.")
    if "gradual" in args.variantes and args.epocas < 3:
        parser.error("Para gradual usá --epocas 3 o más.")
    for carpeta in (SALIDA, PESOS):
        carpeta.mkdir(parents=True, exist_ok=True)
    for variante in args.variantes:
        comparar(variante, args.epocas, args.lote)


if __name__ == "__main__":
    main()
