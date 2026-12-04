"""Pruebas de coherencia del laboratorio virtual.  Uso: python pruebas.py"""
import warnings

import numpy as np

from datos.carga import Transformador, cargar_config
from lab_virtual.laboratorio import crear_laboratorio

warnings.filterwarnings("ignore")
cfg = cargar_config()
tr = Transformador(cfg)
x = {"t_h": 4, "agua": 0.25, "Li_Fe": 3, "P_Fe": 1, "Li_M": 0.6}
lote = [x, {"t_h": 10, "agua": 0, "Li_Fe": 2.7, "P_Fe": 1, "Li_M": 0.5}]


def ok(cond, msg):
    print(("OK   " if cond else "FALLA"), msg)
    assert cond, msg


# 1) Modo media sin ruido = media del GP de scikit-learn
lab = crear_laboratorio("media", 0, ruido=False)
r = lab.ensayar(x)
mu_sk, sd_sk = lab.modelo.predecir(tr.a_modelo(tr.desde_dict(x)))
ok(abs(r.Q_funcion - mu_sk[0]) < 1e-6, f"media coincide con scikit-learn ({r.Q_funcion:.2f} vs {mu_sk[0]:.2f})")

# 2) Intervalo de predecir() = desviación de scikit-learn (con ruido)
p = lab.predecir(x)
ok(abs((p.IC95_sup[0] - p.Q_media[0]) / 1.96 - sd_sk[0]) < 1e-6, "IC95 coincide con scikit-learn")

# 3) Modo muestra: coherente dentro de un mismo laboratorio y reproducible por semilla
a = crear_laboratorio("muestra", 7, ruido=False)
q1 = a.ensayar(x).Q_funcion
q2 = a.ensayar(x).Q_funcion
ok(abs(q1 - q2) < 1e-3, f"mismo punto, misma función ({q1:.2f} vs {q2:.2f})")
b = crear_laboratorio("muestra", 7, ruido=False)
ok(abs(b.ensayar(x).Q_funcion - q1) < 1e-9, "misma semilla, mismo LFP virtual")
c = crear_laboratorio("muestra", 8, ruido=False)
ok(abs(c.ensayar(x).Q_funcion - q1) > 1e-3, "otra semilla, otro LFP virtual")

# 4) Las muestras se distribuyen como dice el GP (media y desviación)
vals = [crear_laboratorio("muestra", s, ruido=False).ensayar(x).Q_funcion for s in range(400)]
ok(abs(np.mean(vals) - r.Q_media) < 3 * r.Q_de / np.sqrt(400) + 0.5,
   f"media de 400 sorteos {np.mean(vals):.1f} ≈ {r.Q_media:.1f}")
ok(abs(np.std(vals) / r.Q_de - 1) < 0.15, f"desv. de los sorteos {np.std(vals):.1f} ≈ {r.Q_de:.1f}")

# 5) Ruido experimental: repeticiones del mismo punto varían ~ ruido del GP
d = crear_laboratorio("muestra", 3, ruido=True)
d.q_max = 1e9   # sin recorte, para medir el ruido puro (el recorte a 170 lo reduciría)
reps = [d.ensayar(x).Q for _ in range(300)]
sd_r = np.sqrt(d.modelo.varianza_ruido())
ok(abs(np.std(reps) / sd_r - 1) < 0.15, f"desv. entre repeticiones {np.std(reps):.1f} ≈ ruido {sd_r:.1f}")

# 6) Lote: dos ensayos a la vez
res = crear_laboratorio("muestra", 1).ensayar(lote)
ok(len(res) == 2, "ensayo por lotes (2 hornos)")

# 7) Restricción, recorte y extrapolación
r = lab.ensayar({"t_h": 4, "agua": 0.25, "Li_Fe": 3.15, "P_Fe": 1, "Li_M": 0.6})
ok(r.fase_impura and any("fase impura" in s for s in r.avisos), "aviso de fase impura con Li:Fe > 3.1")
r = lab.ensayar({"t_h": 20, "agua": 1, "Li_Fe": 1.2, "P_Fe": 1.5, "Li_M": 2.8})
ok(r.extrapolacion, f"aviso de extrapolación lejos de los datos (incert. rel. {r.incertidumbre_relativa:.2f})")
r = lab.ensayar({"t_h": 30, "agua": 0.5, "Li_Fe": 3, "P_Fe": 1, "Li_M": 0.6})
ok(any("fuera de" in s for s in r.avisos), "aviso de variable fuera del rango configurado")
hi = crear_laboratorio("muestra", 11, ruido=True)
qs = [hi.ensayar(x).Q for _ in range(200)]
ok(max(qs) <= cfg["laboratorio"]["q_max"] and min(qs) >= cfg["laboratorio"]["q_min"], "Q siempre dentro de [0, 170]")
print("\nTodas las pruebas pasaron.")
