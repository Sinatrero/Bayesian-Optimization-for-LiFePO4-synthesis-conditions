"""Carga de la tabla de literatura y transformación a matrices para el GP.

Uso:
    from datos.carga import cargar_config, cargar_datos, Transformador
    cfg = cargar_config()
    df = cargar_datos(cfg)              # solo filas "Incluir = sí" y completas
    tr = Transformador(cfg)
    X = tr.a_modelo(df)                 # entradas normalizadas en [0, 1]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def cargar_config(ruta: str | Path = RAIZ / "config.yaml") -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def leer_tabla(cfg: dict) -> pd.DataFrame:
    """Lee la hoja de extracción completa (todas las filas con referencia)."""
    d = cfg["datos"]
    wb = openpyxl.load_workbook(RAIZ / d["archivo"], data_only=False)
    ws = wb[d["hoja"]]
    enc = [ws.cell(d["fila_encabezado"], c).value for c in range(1, ws.max_column + 1)]
    filas = []
    for r in range(d["fila_inicio_datos"], ws.max_row + 1):
        fila = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
        if fila[enc.index("Referencia")] is None:
            continue
        filas.append(fila)
    df = pd.DataFrame(filas, columns=enc)
    df = df.rename(columns={enc[0]: "ID"})
    return df


def cargar_datos(cfg: dict, solo_incluidas: bool = True) -> pd.DataFrame:
    """Devuelve las filas utilizables, con la salida corregida por C-rate (columna 'Q')."""
    d = cfg["datos"]
    df = leer_tabla(cfg)
    nombres_x = [v["nombre"] for v in cfg["variables"]]
    if solo_incluidas:
        df = df[df["Incluir en modelo"] == "sí"].copy()
    # Completa = todas las entradas, la salida y el C-rate presentes
    req = nombres_x + [d["salida"], d["columna_crate"]]
    faltan = df[req].isna().any(axis=1)
    if faltan.any():
        print(f"[carga] {faltan.sum()} filas incluidas con datos faltantes se omiten: "
              f"{', '.join(df.loc[faltan, 'ID'])}")
    df = df[~faltan].copy()
    for c in req:
        df[c] = df[c].astype(float)
    q = df[d["salida"]].to_numpy(float)
    corr = d["correccion_crate"]
    if corr["activa"]:
        q = q + np.where(df[d["columna_crate"]] > corr["umbral"], corr["suma_mAh_g"], 0.0)
    df["Q"] = q
    df["grupo"] = df[d["columna_grupo"]].astype(str)
    return df.reset_index(drop=True)


class Transformador:
    """Convierte entre unidades originales y el espacio normalizado [0, 1] del modelo.

    Los límites vienen de config.yaml (fijos), no de los datos.
    """

    def __init__(self, cfg: dict):
        self.vars = cfg["variables"]
        self.nombres = [v["nombre"] for v in self.vars]
        self.alias = [v["alias"] for v in self.vars]
        lo, hi = [], []
        for v in self.vars:
            f = np.log10 if v["transformacion"] == "log10" else (lambda z: z)
            lo.append(f(v["min"]))
            hi.append(f(v["max"]))
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)

    def _transf(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, float, copy=True)
        for j, v in enumerate(self.vars):
            if v["transformacion"] == "log10":
                X[:, j] = np.log10(X[:, j])
        return X

    def a_modelo(self, X) -> np.ndarray:
        """Unidades originales -> [0, 1]. Acepta DataFrame (por nombre) o array."""
        if isinstance(X, pd.DataFrame):
            X = X[self.nombres].to_numpy(float)
        X = np.atleast_2d(np.asarray(X, float))
        return (self._transf(X) - self.lo) / (self.hi - self.lo)

    def a_original(self, Z) -> np.ndarray:
        Z = np.atleast_2d(np.asarray(Z, float))
        X = Z * (self.hi - self.lo) + self.lo
        for j, v in enumerate(self.vars):
            if v["transformacion"] == "log10":
                X[:, j] = 10 ** X[:, j]
        return X

    def desde_dict(self, d: dict) -> np.ndarray:
        """{'t_h': 4, 'agua': 0.25, ...} o por nombre completo -> array en unidades originales."""
        fila = []
        for v in self.vars:
            if v["alias"] in d:
                fila.append(d[v["alias"]])
            elif v["nombre"] in d:
                fila.append(d[v["nombre"]])
            else:
                raise KeyError(f"Falta la variable '{v['alias']}' ({v['nombre']})")
        return np.array([fila], float)

    def fuera_de_rango(self, X) -> list[str]:
        X = np.atleast_2d(np.asarray(X, float))
        avisos = []
        for j, v in enumerate(self.vars):
            if (X[:, j] < v["min"]).any() or (X[:, j] > v["max"]).any():
                avisos.append(f"{v['alias']} fuera de [{v['min']}, {v['max']}] {v['unidad']}")
        return avisos
