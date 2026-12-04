"""Ajusta el modelo final con el kernel fijado en config.yaml (sección modelo) sin repetir
toda la validación. Actualiza resultados/modelo_final.joblib y resultados/resumen.json.

Uso:  python fijar_kernel.py   (después: python ejecutar_graficos.py)
"""
import json
import warnings

import numpy as np
import pandas as pd

from datos.carga import RAIZ, Transformador, cargar_config, cargar_datos
from modelo.gp import ModeloGP

warnings.filterwarnings("ignore")
cfg = cargar_config()
kernel = cfg["modelo"]["kernel"]
df = cargar_datos(cfg)
tr = Transformador(cfg)
X, y = tr.a_modelo(df), df["Q"].to_numpy()
m = ModeloGP(kernel, 10, cfg["ajuste"]["semilla"]).ajustar(X, y)
out = RAIZ / "resultados"
m.guardar(out / "modelo_final.joblib")
res = json.load(open(out / "resumen.json", encoding="utf-8"))
res.setdefault("kernel_regla_automatica", res["kernel_elegido"])
res.update(kernel_elegido=kernel, criterio_eleccion=cfg["modelo"]["criterio"],
           kernel_ajustado=str(m.gp.kernel_),
           escalas_longitud=dict(zip(tr.alias, m.escalas_longitud()["valores"])),
           ruido_de_mAh_g=float(np.sqrt(m.varianza_ruido())),
           log_verosimilitud=m.log_verosimilitud())
json.dump(res, open(out / "resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
t = pd.read_csv(out / "comparacion_kernels.csv")
t["elegido"] = t["nombre"] == kernel
t.to_csv(out / "comparacion_kernels.csv", index=False)
print("Kernel final:", kernel)
print(m.gp.kernel_)
print(f"Ruido: {np.sqrt(m.varianza_ruido()):.1f} mAh/g")
