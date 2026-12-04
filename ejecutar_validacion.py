"""Paso 1: comparación de kernels, curvas de aprendizaje, validación anidada y modelo final.

Uso:  python ejecutar_validacion.py            (todo, ~20-30 min)
      python ejecutar_validacion.py --rapido   (pocas repeticiones, para probar)
Guarda tablas en resultados/ y el modelo final en resultados/modelo_final.joblib.
Las gráficas se generan aparte con: python ejecutar_graficos.py
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd

from datos.carga import RAIZ, Transformador, cargar_config, cargar_datos
from modelo.gp import CANDIDATOS, ModeloGP
from modelo.seleccion_kernel import anidada, comparar, elegir
from validacion.curva_aprendizaje import curva, tasa
from validacion.cv import (linea_base_rmse, metricas, particiones_agrupadas,
                           particiones_aleatorias, predicciones_cv, resumen)

warnings.filterwarnings("ignore")


def main(rapido=False):
    t0 = time.time()
    cfg = cargar_config()
    df = cargar_datos(cfg)
    tr = Transformador(cfg)
    X, y, g = tr.a_modelo(df), df["Q"].to_numpy(), df["grupo"].to_numpy()
    v = cfg["validacion"]
    R = 3 if rapido else v["repeticiones"]
    falla = v["falla_grave_mAh_g"]
    semilla = v["semilla"]
    out = RAIZ / "resultados"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "datos_usados.csv", index=False)
    print(f"Datos: {len(df)} filas, {df['grupo'].nunique()} artículos")

    # 1) Comparación de kernels: validación agrupada (decide) y aleatoria (referencia Ortner)
    tab, preds = comparar(X, y, g, R, cfg["ajuste"]["reinicios_optimizador"], semilla, falla)
    tab_al = []
    for c in CANDIDATOS:
        p = predicciones_cv(c, X, y, particiones_aleatorias(len(y), 5, R, semilla), 3, semilla)
        r = resumen(metricas(p, falla))
        tab_al.append({"nombre": c.nombre, **{k + "_aleatorio": r[k] for k in ("RMSE", "R2", "NLPD")}})
    tab = tab.merge(pd.DataFrame(tab_al), on="nombre")
    print(f"[{time.time()-t0:5.0f}s] comparación de kernels lista")

    # 2) Curvas de aprendizaje
    curvas = []
    for c in CANDIDATOS:
        cu = curva(c, X, y, g, repeticiones=3 if rapido else 10, semilla=semilla)
        cu["kernel"] = c.nombre
        curvas.append(cu)
        tab.loc[tab["nombre"] == c.nombre, "tasa"] = tasa(cu)
    curvas = pd.concat(curvas, ignore_index=True)
    print(f"[{time.time()-t0:5.0f}s] curvas de aprendizaje listas")

    elegido = elegir(tab)
    tab["elegido"] = tab["nombre"] == elegido
    tab.sort_values("NLPD").to_csv(out / "comparacion_kernels.csv", index=False)
    preds.to_csv(out / "predicciones_cv_agrupada.csv", index=False)
    curvas.to_csv(out / "curvas_aprendizaje.csv", index=False)
    print("Kernel elegido:", elegido)

    # 3) Validación anidada del procedimiento completo
    p_an, el_an = anidada(X, y, g, rep_ext=2 if rapido else 10, rep_int=2 if rapido else 3,
                          semilla=semilla, umbral_falla=falla,
                          progreso=lambda k, n: print(f"   anidada partición {k+1}: {n}", flush=True))
    met_an = metricas(p_an, falla)
    p_an.to_csv(out / "predicciones_anidada.csv", index=False)
    el_an.to_csv(out / "kernels_elegidos_anidada.csv", index=False)
    print(f"[{time.time()-t0:5.0f}s] validación anidada lista")

    # 4) Modelo final con todos los datos
    m = ModeloGP(elegido, 10, cfg["ajuste"]["semilla"]).ajustar(X, y)
    m.guardar(out / "modelo_final.joblib")
    base_ag = linea_base_rmse(y, particiones_agrupadas(g, 5, R, semilla))
    res = {
        "n_filas": int(len(df)), "n_articulos": int(df["grupo"].nunique()),
        "kernel_elegido": elegido,
        "kernel_ajustado": str(m.gp.kernel_),
        "escalas_longitud": dict(zip(tr.alias, m.escalas_longitud()["valores"])),
        "ruido_de_mAh_g": float(np.sqrt(m.varianza_ruido())),
        "log_verosimilitud": m.log_verosimilitud(),
        "rmse_linea_base_agrupada": base_ag,
        "anidada": resumen(met_an),
        "anidada_frecuencia_kernels": el_an["kernel"].value_counts().to_dict(),
        "tiempo_s": round(time.time() - t0),
    }
    with open(out / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    main(ap.parse_args().rapido)
