"""Optimización bayesiana sobre el laboratorio virtual.

Etapas (en este orden):
  python ejecutar_bo.py prueba                  # 1 corrida por adquisición (~1 min), verifica que todo funciona
  python ejecutar_bo.py oraculos                # sortea y guarda los LFP virtuales (semillas de selección y evaluación)
  python ejecutar_bo.py seleccion  --n-jobs 4   # xi y beta: todas las combinaciones x semillas de selección
  python ejecutar_bo.py evaluacion --n-jobs 4   # mejores xi/beta x semillas de evaluación x niveles de ruido
  python ejecutar_graficos_bo.py                # figuras

Opciones útiles:
  --n-semillas 5   usa solo las primeras 5 semillas del grupo (para una versión rápida)
  --con-sobol      en evaluación, agrega la línea base sin modelo (Sobol)
  --modo media     usa la media del GP-lab como LFP virtual (por defecto: bo.oraculo.modo)

Cada corrida se guarda en resultados/bo/<etapa>/corridas/ apenas termina: si el proceso se
interrumpe, al volver a lanzarlo se saltan las corridas ya hechas.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from datos.carga import RAIZ, cargar_config
from modelo.gp import ModeloGP

warnings.filterwarnings("ignore")
RUTA_MODELO = RAIZ / "resultados" / "modelo_final.joblib"


def _semillas(cfg, grupo, n=None):
    g = cfg["bo"]["semillas"][grupo]
    return list(range(g["inicio"], g["inicio"] + (n or g["n"])))


def _id(t):
    adq, val, ker, s, sig = t
    k = "iso" if ker.endswith("iso") else "ard"
    return f"{adq}_v{val:g}_{k}_s{s}_sig{sig:g}"


def diseno(cfg):
    """Nombre del diseño de presupuesto, p. ej. 'ini2_bo4' (2 lotes iniciales + 4 de BO)."""
    p = cfg["bo"]["presupuesto"]
    return f"ini{p['lotes_iniciales']}_bo{p['lotes_bo']}"


def _carpeta(cfg, etapa):
    """resultados/bo/<modo del oráculo>/<diseño de presupuesto>/<etapa>"""
    return RAIZ / cfg["bo"]["salida"] / cfg["bo"]["oraculo"]["modo"] / diseno(cfg) / etapa


def _preparar_oraculos(cfg, semillas):
    """Crea (una sola vez, en serie) el LFP virtual de cada semilla antes de paralelizar."""
    from bo.espacio import EspacioBO
    from bo.oraculo import OraculoLFP
    esp, m = EspacioBO(cfg), ModeloGP.cargar(RUTA_MODELO)
    for s in sorted(set(semillas)):
        OraculoLFP(cfg, esp, m, s, 0.0)


def _correr_una(t, etapa, modo):
    """Se ejecuta en un proceso aparte. Guarda ensayos y GP de una corrida."""
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from bo.bucle import correr
    from bo.espacio import EspacioBO
    cfg = cargar_config()
    if modo:
        cfg["bo"]["oraculo"]["modo"] = modo
    carpeta = _carpeta(cfg, etapa) / "corridas"
    archivo = carpeta / f"{_id(t)}.csv"
    if archivo.exists():
        return str(archivo)
    esp = EspacioBO(cfg)
    m = ModeloGP.cargar(RUTA_MODELO)
    adq, val, ker, s, sig = t
    ens, gp = correr(cfg, esp, m, adq, val, ker, s, sig, etapa)
    carpeta.mkdir(parents=True, exist_ok=True)
    gp.to_csv(carpeta / f"{_id(t)}_gp.csv", index=False)
    ens.to_csv(archivo, index=False)           # se escribe al final: marca la corrida como hecha
    return str(archivo)


def _ejecutar(tareas, etapa, n_jobs, modo):
    cfg = cargar_config()
    if modo:
        cfg["bo"]["oraculo"]["modo"] = modo
    _preparar_oraculos(cfg, [t[3] for t in tareas])
    t0 = time.time()
    print(f"[{etapa}] {len(tareas)} corridas con {n_jobs} proceso(s)...")
    if n_jobs == 1:
        for i, t in enumerate(tareas, 1):
            _correr_una(t, etapa, modo)
            if i % 10 == 0 or i == len(tareas):
                print(f"  {i}/{len(tareas)}  ({time.time() - t0:.0f} s)")
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=n_jobs, verbose=5)(delayed(_correr_una)(t, etapa, modo) for t in tareas)
    print(f"[{etapa}] listo en {time.time() - t0:.0f} s")


def _juntar(cfg, etapa, tareas):
    from bo.bucle import metricas
    carpeta = _carpeta(cfg, etapa)
    ens = pd.concat([pd.read_csv(carpeta / "corridas" / f"{_id(t)}.csv") for t in tareas],
                    ignore_index=True)
    gp = pd.concat([pd.read_csv(carpeta / "corridas" / f"{_id(t)}_gp.csv") for t in tareas],
                   ignore_index=True)
    met = metricas(ens, cfg)
    ens.to_csv(carpeta / "ensayos.csv", index=False)
    gp.to_csv(carpeta / "gp_por_lote.csv", index=False)
    met.to_csv(carpeta / "metricas.csv", index=False)
    res = resumir(met, cfg)
    res.to_csv(carpeta / "resumen.csv", index=False)
    return met, res


def resumir(met: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Promedios por estrategia y nivel de ruido. Las corridas que no alcanzan una meta cuentan
    como presupuesto + 1 en la media (y se reporta el % que sí la alcanzó)."""
    p = cfg["bo"]["presupuesto"]
    tope = p["tam_lote"] * (p["lotes_iniciales"] + p["lotes_bo"]) + 1
    filas = []
    for k, g in met.groupby(["adquisicion", "valor", "kernel", "sigma"], sort=False):
        f = dict(zip(["adquisicion", "valor", "kernel", "sigma"], k), n_corridas=len(g))
        for c in ("n_95", "n_95_rango", "n_meta"):
            v = g[c].fillna(tope)
            f[f"{c}_media"] = v.mean()
            f[f"{c}_ee"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            f[f"{c}_pct_alcanza"] = 100 * g[c].notna().mean()
        for c in ("Q_final_recomendado", "regret_final", "Q_final_recomendado_media_gp",
                  "regret_final_media_gp", "sesgo_informado_mejor_medido", "sesgo_informado_media_gp"):
            f[f"{c}_media"] = g[c].mean()
            f[f"{c}_ee"] = g[c].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        filas.append(f)
    return pd.DataFrame(filas)


def elegir(res: pd.DataFrame, cfg: dict) -> list[dict]:
    """Mejor xi/beta por (adquisición, kernel): menor media del criterio; desempate por mayor
    Q final recomendada."""
    crit = cfg["bo"]["metas"]["criterio"] + "_media"
    desempate = ("Q_final_recomendado_media_gp_media" if cfg["bo"].get("recomendacion") == "media_gp"
                 else "Q_final_recomendado_media")
    out = []
    for (adq, ker), g in res.groupby(["adquisicion", "kernel"], sort=False):
        g = g.sort_values([crit, desempate], ascending=[True, False])
        out.append({"adquisicion": adq, "kernel": ker, "valor": float(g.iloc[0]["valor"]),
                    "criterio": crit, "valor_criterio": float(g.iloc[0][crit])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["prueba", "oraculos", "seleccion", "evaluacion"])
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-semillas", type=int, default=None)
    ap.add_argument("--con-sobol", action="store_true")
    ap.add_argument("--modo", choices=["muestra", "media"], default=None)
    a = ap.parse_args()
    cfg = cargar_config()
    if a.modo:
        cfg["bo"]["oraculo"]["modo"] = a.modo
    b = cfg["bo"]
    salida = RAIZ / b["salida"]
    salida.mkdir(parents=True, exist_ok=True)
    kernels = b["kernels"]

    if a.etapa == "oraculos":
        from bo.espacio import EspacioBO
        from bo.oraculo import OraculoLFP
        esp, m = EspacioBO(cfg), ModeloGP.cargar(RUTA_MODELO)
        filas = []
        for grupo in ("seleccion", "evaluacion"):
            for s in _semillas(cfg, grupo, a.n_semillas):
                o = OraculoLFP(cfg, esp, m, s, 0.0)
                filas.append({"grupo": grupo, "semilla": s, "Q_max": o.q_max_funcion,
                              "Q_min_aprox": o.q_min_funcion,
                              **dict(zip(esp.alias, o.x_max))})
                print(f"  {grupo} {s}: Q_max = {o.q_max_funcion:.1f} mAh/g en {o.x_max}")
        pd.DataFrame(filas).to_csv(salida / f"oraculos_{b['oraculo']['modo']}.csv", index=False)
        return

    if a.etapa == "prueba":
        s0 = _semillas(cfg, "seleccion")[0]
        sig = b["oraculo"]["sigma_seleccion_mAh_g"]
        tareas = [(adq, float(d["valores"][1]), kernels[0], s0, float(sig))
                  for adq, d in b["adquisiciones"].items()]
        tareas.append(("sobol", 0.0, kernels[0], s0, float(sig)))
        _ejecutar(tareas, "prueba", 1, a.modo)
        met, res = _juntar(cfg, "prueba", tareas)
        print(met[["adquisicion", "valor", "kernel", "n_95", "n_95_rango", "n_meta",
                   "Q_final_recomendado", "Q_max_oraculo"]].to_string(index=False))
        return

    if a.etapa == "seleccion":
        sig = float(b["oraculo"]["sigma_seleccion_mAh_g"])
        tareas = [(adq, float(v), ker, s, sig)
                  for adq, d in b["adquisiciones"].items() for v in d["valores"]
                  for ker in kernels for s in _semillas(cfg, "seleccion", a.n_semillas)]
        _ejecutar(tareas, "seleccion", a.n_jobs, a.modo)
        met, res = _juntar(cfg, "seleccion", tareas)
        eleg = elegir(res, cfg)
        json.dump(eleg, open(_carpeta(cfg, "seleccion") / "elegidos.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(pd.DataFrame(eleg).to_string(index=False))
        return

    if a.etapa == "evaluacion":
        ruta = _carpeta(cfg, "seleccion") / "elegidos.json"
        if not ruta.exists():
            raise SystemExit("Primero corre: python ejecutar_bo.py seleccion")
        eleg = json.load(open(ruta, encoding="utf-8"))
        estr = [(e["adquisicion"], float(e["valor"]), e["kernel"]) for e in eleg]
        if a.con_sobol:
            estr.append(("sobol", 0.0, kernels[0]))
        tareas = [(adq, v, ker, s, float(sig))
                  for (adq, v, ker), s, sig in product(estr, _semillas(cfg, "evaluacion", a.n_semillas),
                                                       b["oraculo"]["sigmas_mAh_g"])]
        _ejecutar(tareas, "evaluacion", a.n_jobs, a.modo)
        met, res = _juntar(cfg, "evaluacion", tareas)
        print(res.to_string(index=False))


if __name__ == "__main__":
    os.chdir(RAIZ)
    main()
