"""Cantidades de reactivos para una síntesis solvotermal de LFP en el autoclave.

Convención (config.yaml > laboratorio_real):
  - [Li] (mol/L) se refiere al volumen de solventes (60 mL): n_Li = [Li] · V.
  - n_Fe = n_Li / (Li:Fe);  n_P = n_Fe · (P:Fe). El Fe es el limitante (Li:Fe y P:Fe >= 1).
  - Solventes: V_agua = fracción · V y V_EG = (1 − fracción) · V, medidos por separado.
  - El agua que traen los hidratos y el H3PO4 al 85 % NO se descuenta: se informa aparte junto
    con la fracción de agua "efectiva", para que quede trazado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

M_LFP = 157.76      # g/mol, LiFePO4
M_H2O = 18.015
RHO_H2O = 0.997     # g/mL a ~25 °C


def calcular(X: np.ndarray, alias: list[str], cfg_real: dict) -> pd.DataFrame:
    """X en unidades originales (filas = ensayos, columnas en el orden de alias)."""
    r = cfg_real["reactivos"]
    V = float(cfg_real["volumen_mL"])
    asc = cfg_real.get("ascorbico_por_Fe")
    filas = []
    for x in np.atleast_2d(X):
        c = dict(zip(alias, x))
        n_li = c["Li_M"] * V / 1000
        n_fe = n_li / c["Li_Fe"]
        n_p = n_fe * c["P_Fe"]
        li, fe, p = r["LiOH_H2O"], r["FeSO4_7H2O"], r["H3PO4"]
        m_li = n_li * li["M"] / li["pureza"]
        m_fe = n_fe * fe["M"] / fe["pureza"]
        m_p_sol = n_p * p["M"] / p["fraccion_masica"]          # g de solución al 85 %
        v_p = m_p_sol / p["densidad_g_mL"]
        v_agua = c["agua"] * V
        v_eg = V - v_agua
        # agua extra: hidratos + 15 % del H3PO4 comercial
        m_agua_extra = (n_li * li["aguas"] + n_fe * fe["aguas"]) * M_H2O \
            + m_p_sol * (1 - p["fraccion_masica"])
        v_agua_extra = m_agua_extra / RHO_H2O
        fila = {
            "n_Li_mmol": n_li * 1e3, "n_Fe_mmol": n_fe * 1e3, "n_P_mmol": n_p * 1e3,
            "LiOH_H2O_g": m_li, "FeSO4_7H2O_g": m_fe,
            "H3PO4_85_g": m_p_sol, "H3PO4_85_mL": v_p,
        }
        if asc is not None:
            a = r["ascorbico"]
            fila["ascorbico_g"] = n_fe * float(asc) * a["M"] / a["pureza"]
        fila.update({
            "agua_mL": v_agua, "EG_mL": v_eg, "EG_g": v_eg * r["EG"]["densidad_g_mL"],
            "agua_de_reactivos_mL": v_agua_extra,
            "fraccion_agua_efectiva": (v_agua + v_agua_extra) / (V + v_agua_extra),
            "LFP_teorico_g": n_fe * M_LFP,
            "LFP_esperado_g": n_fe * M_LFP * cfg_real["rendimiento"],
        })
        filas.append(fila)
    return pd.DataFrame(filas)
