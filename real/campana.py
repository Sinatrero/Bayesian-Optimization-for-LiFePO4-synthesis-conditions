"""Campaña experimental REAL de optimización bayesiana (BO) de la síntesis solvotermal de LFP.

Reutiliza bo/espacio.py (dominio y redondeo), bo/modelo_bo.py (GP-BO) y bo/adquisicion.py
(qUCB por lotes), con la estrategia de config.yaml > bo.estrategia_final.

Archivos de la carpeta de la campaña (config.yaml > laboratorio_real.carpeta):
  ensayos.csv      registro principal: una fila por síntesis (condiciones, celdas, Q, estado y
                   las predicciones hechas AL PROPONER el ensayo, para compararlas luego)
  reactivos.csv    cantidades para 60 mL de cada ensayo
  gp_por_lote.csv  hiperparámetros del GP-BO ajustado antes de proponer cada lote
  lotes/lote_XX.xlsx  hoja de laboratorio de cada lote (condiciones + reactivos + predicciones)
  recomendacion.csv   ranking por la media del GP-BO (comando "recomendar")
  campana.xlsx     todo lo anterior en un libro (solo para ver; el registro es el CSV)
  registro.log     bitácora de cada comando (fecha, versiones, semillas)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, truncnorm

from bo.adquisicion import proponer_lote
from bo.bucle import diseno_inicial
from bo.espacio import EspacioBO
from bo.modelo_bo import ajustar, hiperparametros
from datos.carga import RAIZ, cargar_config

from . import reactivos

COLS_CELDAS = ["Q_celda1", "Q_celda2", "Q_celda3"]
TEXTO = ["id", "origen", "fecha_propuesta", "regla_Q", "fecha_resultado", "estado", "notas",
         "repite_ensayo"]
# Predicciones de la CAPACIDAD del material (sin el ruido de medición), con límite físico 0-170:
#   *_media: media bruta del GP (el BO decide con ella, como en el laboratorio virtual)
#   *_Q: valor más probable = min(media, 170);  *_IC_inf/_sup: IC truncado a [0, 170]
#   *_IC_*_bruto: IC sin truncar;  *_de_funcion: DE de la capacidad
PRED = ["GPBO_media", "GPBO_de_funcion", "GPBO_Q", "GPBO_IC_inf", "GPBO_IC_sup",
        "GPBO_IC_inf_bruto", "GPBO_IC_sup_bruto",
        "GPlab_media", "GPlab_de_funcion", "GPlab_Q", "GPlab_IC_inf", "GPlab_IC_sup",
        "GPlab_IC_inf_bruto", "GPlab_IC_sup_bruto", "GPlab_incert_relativa"]


def _ahora() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


class Campana:
    def __init__(self, carpeta: str | Path | None = None, cfg: dict | None = None):
        self.cfg = cfg or cargar_config()
        self.real = self.cfg["laboratorio_real"]
        self.esp = EspacioBO(self.cfg)
        self.alias = self.esp.alias
        c = Path(carpeta or self.real["carpeta"])
        self.dir = c if c.is_absolute() else RAIZ / c
        self.f_ens = self.dir / "ensayos.csv"
        self.f_rea = self.dir / "reactivos.csv"
        self.f_gp = self.dir / "gp_por_lote.csv"
        self.f_log = self.dir / "registro.log"
        est = self.cfg["bo"]["estrategia_final"]
        self.adq, self.kernel, self.valor = est["adquisicion"], est["kernel"], float(est["valor"])
        self.q = int(self.cfg["bo"]["presupuesto"]["tam_lote"])
        self.z = float(norm.ppf(0.5 + self.real["nivel_ic"] / 2))
        self.semilla = int(self.real["semilla"])
        lab = self.cfg["laboratorio"]
        self.q_min, self.q_max = float(lab["q_min"]), float(lab["q_max"])

    @property
    def es_real(self) -> bool:
        return self.dir.resolve() == (RAIZ / self.real["carpeta"]).resolve()

    def _solo_practica(self, accion: str):
        if self.es_real:
            raise RuntimeError(f"'{accion}' no se permite en la campaña real ({self.dir.name}). "
                               "Usa --demo (o --carpeta <otra>).")

    # ------------------------------------------------------------------ archivos
    def existe(self) -> bool:
        return self.f_ens.exists()

    def leer(self) -> pd.DataFrame:
        if not self.existe():
            raise FileNotFoundError(f"No hay campaña en {self.dir}. Usa primero: iniciar")
        df = pd.read_csv(self.f_ens, encoding="utf-8-sig", dtype={c: str for c in TEXTO})
        for c in TEXTO:
            df[c] = df[c].fillna("")
        return self._recalcular_acotados(df)

    def _guardar(self, df: pd.DataFrame):
        df.to_csv(self.f_ens, index=False, encoding="utf-8-sig", float_format="%.6g")

    def _log(self, texto: str):
        with open(self.f_log, "a", encoding="utf-8") as f:
            f.write(f"[{_ahora()}] {texto}\n")

    def _huella(self) -> str:
        """Huella de config.yaml, para detectar cambios a mitad de campaña."""
        return hashlib.sha256((RAIZ / "config.yaml").read_bytes()).hexdigest()[:12]

    # ------------------------------------------------------------------ utilidades
    def _acotar(self, mu, de_f, prefijo: str) -> pd.DataFrame:
        """Capacidad VERDADERA del material ~ N(mu, de_f²) del GP, con el límite físico
        q_min <= Q <= q_max (0-170 mAh/g; 170 = teórica del LFP).

        - {prefijo}_Q: valor más probable = moda de la normal truncada = min(mu, 170).
          Si mu <= 170 coincide con la media del GP, que en el laboratorio virtual dio una
          recomendación casi sin sesgo; por eso el BO sigue decidiendo con mu.
        - {prefijo}_IC_inf/_sup: intervalo de máxima densidad (HPD) de la normal truncada a
          [0, 170]: el más corto con la probabilidad pedida; siempre contiene el valor más
          probable (si mu >= 170 queda [x, 170]).
        - {prefijo}_IC_*_bruto: IC normal sin truncar (trazabilidad).
        El límite va sobre la capacidad, no sobre una medición: una celda puede marcar algo más
        de 170 por error de pesada; eso se registra tal cual."""
        mu = np.asarray(mu, float)
        de = np.maximum(np.asarray(de_f, float), 1e-9)
        inf, sup = self._hpd_truncada(mu, de)
        return pd.DataFrame({
            f"{prefijo}_Q": np.clip(mu, self.q_min, self.q_max),
            f"{prefijo}_IC_inf": inf,
            f"{prefijo}_IC_sup": sup,
            f"{prefijo}_IC_inf_bruto": mu - self.z * de,
            f"{prefijo}_IC_sup_bruto": mu + self.z * de,
        })

    def _hpd_truncada(self, mu: np.ndarray, de: np.ndarray):
        """HPD de N(mu, de²) truncada a [q_min, q_max]. Como la normal es simétrica y
        unimodal, el HPD es [max(q_min, mu - d), min(q_max, mu + d)] con d tal que encierre la
        fracción nivel_ic de la masa truncada (bisección en d)."""
        nivel = float(self.real["nivel_ic"])
        a, b = (self.q_min - mu) / de, (self.q_max - mu) / de
        masa = norm.cdf(b) - norm.cdf(a)
        def cubre(d):
            return (norm.cdf(np.minimum(b, d)) - norm.cdf(np.maximum(a, -d))) / masa
        d_lo = np.zeros_like(mu)
        d_hi = np.maximum(np.abs(a), np.abs(b)) + 1.0
        for _ in range(80):
            d = 0.5 * (d_lo + d_hi)
            ok = cubre(d) >= nivel
            d_hi = np.where(ok, d, d_hi)
            d_lo = np.where(ok, d_lo, d)
        d = d_hi
        return (np.maximum(self.q_min, mu - d * de), np.minimum(self.q_max, mu + d * de))

    def _recalcular_acotados(self, df: pd.DataFrame) -> pd.DataFrame:
        """Los valores acotados dependen solo de *_media y *_de_funcion: se recalculan al leer
        para que registros hechos con versiones anteriores queden coherentes."""
        for pre in ("GPBO", "GPlab"):
            cm, cd = f"{pre}_media", f"{pre}_de_funcion"
            if cm in df and cd in df:
                ok = df[cm].notna() & df[cd].notna()
                if ok.any():
                    ac = self._acotar(df.loc[ok, cm].to_numpy(float),
                                      df.loc[ok, cd].to_numpy(float), pre)
                    for c in ac:
                        df.loc[ok, c] = ac[c].to_numpy()
        return df

    def X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.alias].to_numpy(float)

    def medidos(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[df["estado"] == "medido"]

    def _nuevo_id(self, df: pd.DataFrame, k: int) -> list[str]:
        n0 = len(df)
        return [f"E{n0 + i + 1:02d}" for i in range(k)]

    def _predicciones_gplab(self, X: np.ndarray) -> pd.DataFrame:
        """Respuesta probable del GP-lab (literatura). IC de una medición, con el ruido aprendido
        (~11.6 mAh/g, que incluye diferencias entre artículos)."""
        from lab_virtual.laboratorio import crear_laboratorio
        lab = crear_laboratorio(modo="media", ruido=False)
        p = lab.predecir(X)
        _, cov = lab._posterior(lab.tr.a_modelo(np.atleast_2d(X)), con_sorteados=False)
        de = np.sqrt(np.clip(np.diag(cov), 0, None)) * lab._sd_y      # DE de la capacidad
        mu = p["Q_media"].to_numpy()
        return pd.concat([pd.DataFrame({"GPlab_media": mu, "GPlab_de_funcion": de}),
                          self._acotar(mu, de, "GPlab"),
                          pd.DataFrame({"GPlab_incert_relativa":
                                        p["incertidumbre_relativa"].to_numpy()})], axis=1)

    def _ajustar_gp(self, df: pd.DataFrame, semilla: int):
        m = self.medidos(df)
        U = self.esp.a_unitario(self.X(m))
        y = m["Q"].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo, est = ajustar(U, y, self.kernel, semilla)
        return modelo, est, m

    def _posterior(self, modelo, est, X: np.ndarray) -> pd.DataFrame:
        """Media y DE de la capacidad (función), DE de una medición nueva y valores acotados."""
        U = torch.as_tensor(self.esp.a_unitario(X), dtype=torch.float64)
        with torch.no_grad():
            pf = modelo.posterior(U)
            po = modelo.posterior(U, observation_noise=True)
            mu = est.desde(pf.mean.numpy().ravel())
            de_f = np.sqrt(pf.variance.numpy().ravel()) * est.de
            de_o = np.sqrt(po.variance.numpy().ravel()) * est.de
        return pd.concat([pd.DataFrame({"GPBO_media": mu, "GPBO_de_funcion": de_f,
                                        "GPBO_de_medicion": de_o}),
                          self._acotar(mu, de_f, "GPBO")], axis=1)

    def _filas_nuevas(self, df, X, lote, origen, pred: pd.DataFrame) -> pd.DataFrame:
        ids = self._nuevo_id(df, len(X))
        nuevo = pd.DataFrame(X, columns=self.alias)
        nuevo.insert(0, "id", ids)
        nuevo.insert(1, "lote", lote)
        nuevo.insert(2, "origen", origen)
        nuevo["fecha_propuesta"] = _ahora()
        for c in COLS_CELDAS + ["Q", "DE_celdas"]:
            nuevo[c] = np.nan
        nuevo["regla_Q"] = ""
        nuevo["fecha_resultado"] = ""
        nuevo["estado"] = "pendiente"
        nuevo["notas"] = ""
        claves_prev = {self.esp.clave(x): i for x, i in zip(self.X(df), df["id"])} if len(df) else {}
        nuevo["repite_ensayo"] = [claves_prev.get(self.esp.clave(x), "") for x in X]
        for c in PRED:
            nuevo[c] = pred[c].to_numpy() if c in pred else np.nan
        return nuevo

    def _guardar_lote(self, nuevo: pd.DataFrame, rea: pd.DataFrame, lote: int):
        """Agrega reactivos al registro y escribe la hoja de laboratorio del lote."""
        rea = rea.copy()
        rea.insert(0, "id", nuevo["id"].to_numpy())
        if self.f_rea.exists():
            prev = pd.read_csv(self.f_rea, encoding="utf-8-sig")
            prev = prev[~prev["id"].isin(rea["id"])]
            rea_tot = pd.concat([prev, rea], ignore_index=True)
        else:
            rea_tot = rea
        rea_tot.to_csv(self.f_rea, index=False, encoding="utf-8-sig", float_format="%.6g")
        d = self.dir / "lotes"
        d.mkdir(exist_ok=True)
        hoja = nuevo[["id", "lote", "origen"] + self.alias + ["repite_ensayo"] + PRED]
        try:
            with pd.ExcelWriter(d / f"lote_{lote:02d}.xlsx") as w:
                hoja.round(3).to_excel(w, sheet_name="Condiciones", index=False)
                rea.round(4).to_excel(w, sheet_name="Reactivos_60mL", index=False)
        except PermissionError:
            print(f"  ! No pude escribir lotes/lote_{lote:02d}.xlsx (¿está abierto en Excel?)")

    def exportar_excel(self):
        """Libro de consulta. El registro oficial es ensayos.csv."""
        try:
            with pd.ExcelWriter(self.dir / "campana.xlsx") as w:
                self.leer().to_excel(w, sheet_name="Ensayos", index=False)
                if self.f_rea.exists():
                    pd.read_csv(self.f_rea, encoding="utf-8-sig").round(4).to_excel(
                        w, sheet_name="Reactivos_60mL", index=False)
                if self.f_gp.exists():
                    pd.read_csv(self.f_gp, encoding="utf-8-sig").to_excel(
                        w, sheet_name="GP_por_lote", index=False)
                f_rec = self.dir / "recomendacion.csv"
                if f_rec.exists():
                    pd.read_csv(f_rec, encoding="utf-8-sig").to_excel(
                        w, sheet_name="Recomendacion", index=False)
        except PermissionError:
            print("  ! No pude actualizar campana.xlsx (¿está abierto en Excel?). "
                  "El registro (ensayos.csv) sí se guardó.")

    def _avisos_reactivos(self, ids, rea: pd.DataFrame) -> list[str]:
        av = []
        mmin = self.real["masa_minima_LFP_g"]
        for i, fila in zip(ids, rea.itertuples()):
            if fila.LFP_esperado_g < mmin:
                av.append(f"{i}: LFP esperado {fila.LFP_esperado_g:.2f} g < {mmin} g")
        if self.real.get("ascorbico_por_Fe") is None:
            av.append("ascorbico_por_Fe = null en config.yaml: no se calculó el ácido ascórbico")
        return av

    # ------------------------------------------------------------------ comandos
    def iniciar(self, sin_sobol: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, list]:
        """Diseño inicial Sobol (lotes_iniciales × tam_lote), redondeado y sin repetidos.
        sin_sobol=True: campaña vacía para cargar los ensayos iniciales con 'importar'."""
        if self.existe():
            raise FileExistsError(f"Ya hay una campaña en {self.dir}. No se sobrescribe: "
                                  "bórrala o usa otra --carpeta.")
        if sin_sobol:
            self._solo_practica("iniciar --sin-sobol")
        self.dir.mkdir(parents=True, exist_ok=True)
        if sin_sobol:
            df = self._filas_nuevas(pd.DataFrame(), np.empty((0, self.esp.d)), 1, "", pd.DataFrame())
            self._guardar(df)
            self._log(f"iniciar --sin-sobol (campaña de práctica vacía), config {self._huella()}")
            return df, pd.DataFrame(), []
        n_ini = int(self.cfg["bo"]["presupuesto"]["lotes_iniciales"])
        X0 = diseno_inicial(self.esp, self.q * n_ini, self.semilla)
        gl = self._predicciones_gplab(X0)
        lotes = np.repeat(np.arange(1, n_ini + 1), self.q)
        df = self._filas_nuevas(pd.DataFrame(), X0, lotes, "sobol", gl)
        rea = reactivos.calcular(X0, self.alias, self.real)
        for b in range(1, n_ini + 1):
            sel = (lotes == b)
            self._guardar_lote(df[sel].reset_index(drop=True), rea[sel].reset_index(drop=True), b)
        self._guardar(df)
        self._log(f"iniciar: {len(df)} ensayos Sobol (semilla {self.semilla}), "
                  f"config {self._huella()}, python {platform.python_version()}, "
                  f"torch {torch.__version__}")
        self.exportar_excel()
        return df, rea, self._avisos_reactivos(df["id"], rea)

    def registrar(self, id_: str, celdas: list[float], mediana: bool = False, nota: str = ""):
        df = self.leer()
        i = self._fila(df, id_)
        n_c = int(self.real["celdas_por_ensayo"])
        if not 1 <= len(celdas) <= n_c:
            raise ValueError(f"Da entre 1 y {n_c} capacidades (mAh/g)")
        v = np.asarray(celdas, float)
        if (v < 0).any() or (v > 200).any():
            raise ValueError("Capacidades fuera de 0–200 mAh/g: revisa los valores")
        if df.at[i, "estado"] == "medido":
            print(f"  ! {id_} ya tenía resultado (Q = {df.at[i, 'Q']:.1f}); se reemplaza.")
        for k, c in enumerate(COLS_CELDAS):
            df.at[i, c] = v[k] if k < len(v) else np.nan
        regla = "mediana" if mediana else "promedio"
        df.at[i, "regla_Q"] = f"{regla} de {len(v)}"
        df.at[i, "Q"] = float(np.median(v) if mediana else v.mean())
        df.at[i, "DE_celdas"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        df.at[i, "estado"] = "medido"
        df.at[i, "fecha_resultado"] = _ahora()
        if nota:
            df.at[i, "notas"] = nota
        self._guardar(df)
        self._log(f"resultado {id_}: celdas {v.tolist()} -> Q = {df.at[i, 'Q']:.2f} ({regla})")
        self.exportar_excel()
        return df.loc[i]

    def marcar_fallido(self, id_: str, nota: str):
        df = self.leer()
        i = self._fila(df, id_)
        df.at[i, "estado"] = "fallido"
        df.at[i, "fecha_resultado"] = _ahora()
        df.at[i, "notas"] = nota
        for c in COLS_CELDAS + ["Q", "DE_celdas"]:
            df.at[i, c] = np.nan
        df.at[i, "regla_Q"] = ""
        self._guardar(df)
        self._log(f"fallido {id_}: {nota}")
        self.exportar_excel()

    def _fila(self, df, id_) -> int:
        id_ = id_.upper()
        idx = df.index[df["id"] == id_]
        if not len(idx):
            raise KeyError(f"No existe el ensayo {id_}")
        return int(idx[0])

    def proponer(self, repetir: int = 0, rehacer: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, list]:
        """Ajusta el GP-BO con todos los ensayos medidos y propone el siguiente lote."""
        df = self.leer()
        pend = df[df["estado"] == "pendiente"]
        if len(pend):
            ultimo = int(df["lote"].max())
            solo_ultimo = (pend["lote"] == ultimo).all() and pend["origen"].ne("sobol").all() \
                and (df.loc[df["lote"] == ultimo, "estado"] == "pendiente").all()
            if rehacer and solo_ultimo:
                df = df[df["lote"] != ultimo].reset_index(drop=True)
                self._log(f"proponer --rehacer: se descarta el lote {ultimo} sin resultados")
            else:
                raise RuntimeError("Faltan resultados de: " + ", ".join(pend["id"]) +
                                   ". Regístralos (resultado/fallido) antes de proponer"
                                   + ("" if not rehacer else
                                      "; --rehacer solo descarta un lote BO completo sin resultados"))
        if not 0 <= repetir <= self.q:
            raise ValueError(f"--repetir debe estar entre 0 y {self.q}")
        if not len(df):
            raise RuntimeError("La campaña no tiene ensayos. Usa 'importar' o 'iniciar'.")
        lote = int(df["lote"].max()) + 1
        n_tot = self.cfg["bo"]["presupuesto"]
        lote_max = n_tot["lotes_iniciales"] + n_tot["lotes_bo"]
        avisos = []
        if lote > lote_max:
            avisos.append(f"El lote {lote} supera el presupuesto ({lote_max} lotes)")
        s = self.semilla + 1000 * lote
        modelo, est, m = self._ajustar_gp(df, s)
        if len(m) < 2:
            raise RuntimeError("Se necesitan al menos 2 ensayos medidos")
        hp = hiperparametros(modelo, est, self.alias)

        X_rep = np.empty((0, self.esp.d))
        if repetir:
            # réplicas: los mejores ensayos ya hechos según la media del GP (ruido de síntesis)
            Xm = np.unique(self.X(m), axis=0)
            mu = self._posterior(modelo, est, Xm)["GPBO_media"].to_numpy()
            X_rep = Xm[np.argsort(mu)[::-1][:repetir]]
        info = {"reemplazos": 0}
        X_bo = np.empty((0, self.esp.d))
        if self.q - repetir > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X_bo, info = proponer_lote(modelo, est, m["Q"].to_numpy(float), self.esp,
                                           self.adq, self.valor, self.q - repetir,
                                           self.cfg["bo"]["optimizacion"], s + 1)
        X = np.vstack([X_bo, X_rep])
        origen = [self.adq] * len(X_bo) + ["repeticion"] * len(X_rep)
        pred = pd.concat([self._posterior(modelo, est, X), self._predicciones_gplab(X)], axis=1)
        nuevo = self._filas_nuevas(df, X, lote, "", pred)
        nuevo["origen"] = origen
        rea = reactivos.calcular(X, self.alias, self.real)
        avisos += self._avisos_reactivos(nuevo["id"], rea)
        for i, r in nuevo.iterrows():
            if r["repite_ensayo"] and r["origen"] != "repeticion":
                avisos.append(f"{r['id']} coincide con {r['repite_ensayo']} (será una réplica)")
        df = pd.concat([df, nuevo], ignore_index=True)
        self._guardar(df)
        self._guardar_lote(nuevo, rea, lote)

        fila_gp = {"lote": lote, "fecha": _ahora(), "n_datos_ajuste": len(m),
                   "adquisicion": self.adq, "valor": self.valor, "kernel": self.kernel,
                   "semilla_ajuste": s, "semilla_adquisicion": s + 1, **hp,
                   "reemplazos_por_repetido": info["reemplazos"], "replicas": repetir,
                   "Q_media_datos": est.media, "Q_de_datos": est.de,
                   "config": self._huella()}
        gp = pd.read_csv(self.f_gp, encoding="utf-8-sig") if self.f_gp.exists() else pd.DataFrame()
        gp = pd.concat([gp[gp["lote"] != lote] if len(gp) else gp, pd.DataFrame([fila_gp])],
                       ignore_index=True)
        gp.to_csv(self.f_gp, index=False, encoding="utf-8-sig", float_format="%.6g")
        self._log(f"proponer lote {lote}: {self.adq} β={self.valor} {self.kernel}, "
                  f"{len(m)} datos, ids {', '.join(nuevo['id'])}, config {self._huella()}")
        self.exportar_excel()
        return nuevo, rea, avisos

    def recomendar(self) -> tuple[pd.DataFrame, dict]:
        """Ensayo con mayor media del GP-BO ajustado con TODOS los datos (no la mayor Q medida)."""
        df = self.leer()
        modelo, est, m = self._ajustar_gp(df, self.semilla + 99991)
        post = self._posterior(modelo, est, self.X(m))
        tab = m[["id", "lote", "origen"] + self.alias + ["Q", "DE_celdas"]].reset_index(drop=True)
        tab = pd.concat([tab, post.rename(columns=lambda c: c.replace("GPBO_", "GPBO_final_"))],
                        axis=1)
        # réplicas: misma condición -> mismo valor del GP; se muestra una vez con el promedio medido
        tab["clave"] = [str(self.esp.clave(x)) for x in self.X(tab)]
        agr = (tab.groupby("clave", sort=False)
                  .agg(ids=("id", lambda s: "+".join(s)), n_sintesis=("id", "size"),
                       Q_medida=("Q", "mean"),
                       **{c: (c, "first") for c in self.alias + list(
                           post.rename(columns=lambda c: c.replace("GPBO_", "GPBO_final_")).columns)})
                  .reset_index(drop=True))
        agr = agr.sort_values("GPBO_final_media", ascending=False).reset_index(drop=True)
        agr.insert(0, "puesto", np.arange(1, len(agr) + 1))
        agr.to_csv(self.dir / "recomendacion.csv", index=False, encoding="utf-8-sig",
                   float_format="%.6g")
        pres = self.cfg["bo"]["presupuesto"]
        n_plan = pres["tam_lote"] * (pres["lotes_iniciales"] + pres["lotes_bo"])
        i_med = int(np.argmax(agr["Q_medida"].to_numpy()))
        info = {"n_medidos": len(m), "n_plan": n_plan,
                "pendientes": int((df["estado"] == "pendiente").sum()),
                "fallidos": int((df["estado"] == "fallido").sum()),
                "mejor_medido": agr.loc[i_med, "ids"], "mejor_medido_Q": agr.loc[i_med, "Q_medida"],
                "hp": hiperparametros(modelo, est, self.alias)}
        self._log(f"recomendar: {agr.loc[0, 'ids']} (media GP {agr.loc[0, 'GPBO_final_media']:.1f}) "
                  f"con {len(m)} ensayos medidos")
        self.exportar_excel()
        return agr, info

    # ------------------------------------------------------------------ práctica
    def fuera_de_dominio(self, X: np.ndarray) -> list[str]:
        av = []
        for x in np.atleast_2d(X):
            malas = [f"{a}={v:g}" for a, v, lo, hi in zip(self.alias, x, self.esp.min, self.esp.max)
                     if v < lo - 1e-9 or v > hi + 1e-9]
            if malas:
                av.append(", ".join(malas))
            else:
                av.append("")
        return av

    def importar(self, archivo: str | Path) -> tuple[pd.DataFrame, list]:
        """Carga ensayos YA MEDIDOS desde un Excel/CSV (solo práctica). Columnas: t_h, agua,
        Li_Fe, P_Fe, Li_M y Q (o Q_celda1..3); opcionales: referencia/ID, usar (sí/no)."""
        self._solo_practica("importar")
        df = self.leer()
        f = Path(archivo)
        if not f.is_absolute() and not f.exists():
            f = RAIZ / f
        tab = pd.read_excel(f) if f.suffix.lower() in (".xlsx", ".xls") else \
            pd.read_csv(f, encoding="utf-8-sig")
        if "usar" in tab:
            tab = tab[tab["usar"].astype(str).str.strip().str.lower().isin(["sí", "si", "x", "1", "true"])]
        faltan = [a for a in self.alias if a not in tab]
        if faltan:
            raise ValueError(f"Faltan columnas en {f.name}: {faltan}")
        celdas = [c for c in COLS_CELDAS if c in tab]
        if "Q" not in tab and not celdas:
            raise ValueError("Falta la columna Q (o Q_celda1..3)")
        tab = tab.dropna(subset=self.alias).reset_index(drop=True)
        if tab.empty:
            raise ValueError("No hay filas para importar (¿marcaste la columna 'usar'?)")
        X = tab[self.alias].to_numpy(float)
        lote0 = int(df["lote"].max()) if len(df) else 0
        lotes = lote0 + 1 + np.arange(len(tab)) // self.q
        nuevo = self._filas_nuevas(df, X, lotes, "importado", self._predicciones_gplab(X))
        ref = next((c for c in ("referencia", "Referencia") if c in tab), None)
        idc = "ID" if "ID" in tab else None
        avisos = []
        for k, fuera in enumerate(self.fuera_de_dominio(X)):
            if fuera:
                avisos.append(f"{nuevo.at[k, 'id']} fuera del dominio del BO ({fuera}): "
                              "el GP-BO lo usa igual, pero extrapola")
        df = pd.concat([df, nuevo], ignore_index=True)
        self._guardar(df)
        for k, r in tab.iterrows():
            id_ = nuevo.at[k, "id"]
            vals = [r[c] for c in celdas if pd.notna(r[c])] if celdas else [r["Q"]]
            nota = "IMPORTADO" + "".join(f" · {r[c]}" for c in (idc, ref) if c and pd.notna(r[c]))
            self.registrar(id_, [float(v) for v in vals], nota=nota)
        self._log(f"importar {f.name}: {len(tab)} ensayos -> {', '.join(nuevo['id'])}")
        for b in sorted(set(lotes)):
            sel = lotes == b
            self._guardar_lote(nuevo[sel].reset_index(drop=True),
                               reactivos.calcular(X[sel], self.alias, self.real), int(b))
        return self.leer().iloc[len(df) - len(tab):], avisos

    def _cfg_demo(self) -> dict:
        return self.real.get("demo", {"modo_gplab": "muestra", "semilla_gplab": 1001,
                                      "sigma_celdas_mAh_g": 3})

    def consultar_gplab(self, X: np.ndarray, ids: list[str] | None = None) -> pd.DataFrame:
        """Respuesta del GP-lab a unas condiciones, como si fuera el laboratorio.

        Campaña real: solo la respuesta probable (media ± IC), sin sortear ni guardar nada.
        Práctica: además el resultado de un "LFP virtual" fijo (modo muestra, la misma función
        en todas las consultas) o la media (modo media), y 3 celdas simuladas reproducibles."""
        X = np.atleast_2d(np.asarray(X, float))
        out = pd.DataFrame(X, columns=self.alias)
        out = pd.concat([out, self._predicciones_gplab(X)], axis=1)
        if self.es_real:
            return out
        from lab_virtual.laboratorio import crear_laboratorio
        dcfg = self._cfg_demo()
        modo, sem = dcfg["modo_gplab"], int(dcfg["semilla_gplab"])
        if modo == "media":
            f = out["GPlab_media"].to_numpy()
        else:
            lab = crear_laboratorio(modo="muestra", semilla=sem, ruido=False)
            estado = self.dir / "lfp_virtual.json"
            if estado.exists():   # misma función en todas las consultas
                d = json.loads(estado.read_text())
                if d.get("semilla") == sem:
                    lab._P, lab._fP = np.array(d["P"]).reshape(-1, self.esp.d), np.array(d["fP"])
                    lab.rng = np.random.default_rng([sem, len(d["fP"])])
            f = np.array([r.Q_funcion for r in lab.ensayar(X)])
            estado.write_text(json.dumps({"semilla": sem, "P": lab._P.tolist(),
                                          "fP": lab._fP.tolist()}))
        f = np.clip(f, 0, 170)
        sd = float(dcfg["sigma_celdas_mAh_g"])
        cel = []
        ids = ids if ids is not None else ["consulta"] * len(X)
        for x, fi, id_ in zip(X, f, ids):
            # semilla por condición y ensayo: consultar y luego registrar da las mismas celdas,
            # y una réplica (otro id) da celdas distintas
            semilla_punto = [sem, sum(map(ord, id_))] + [int(v) for v in np.round(x * 1000)]
            rng = np.random.default_rng(semilla_punto)
            cel.append(np.clip(fi + rng.normal(0, sd, 3), 0, 170).round(1))
        cel = np.array(cel)
        out["GPlab_virtual"] = f
        for k, c in enumerate(COLS_CELDAS):
            out[c] = cel[:, k]
        out["Q_promedio"] = cel.mean(axis=1)
        out["modo"] = modo
        return out

    def ensayo_virtual(self, solo: list[str] | None = None) -> pd.DataFrame:
        """Registra como resultado la respuesta del GP-lab para los ensayos pendientes."""
        self._solo_practica("gplab --registrar")
        df = self.leer()
        pend = df[df["estado"] == "pendiente"]
        if solo:
            pend = pend[pend["id"].isin([i.upper() for i in solo])]
        if not len(pend):
            raise RuntimeError("No hay ensayos pendientes que registrar.")
        res = self.consultar_gplab(self.X(pend), list(pend["id"]))
        modo = res["modo"].iloc[0]
        for id_, (_, r) in zip(pend["id"], res.iterrows()):
            self.registrar(id_, [r[c] for c in COLS_CELDAS], nota=f"GP-lab ({modo})")
        res.insert(0, "id", pend["id"].to_numpy())
        return res

    def reiniciar(self):
        """Borra la carpeta de práctica (nunca la real)."""
        self._solo_practica("reiniciar")
        import shutil
        if self.dir.exists():
            shutil.rmtree(self.dir)

    def grafico(self) -> Path:
        """Figura de avance: Q de cada ensayo, mejor Q hasta el momento y, para las propuestas
        del BO, lo que el GP-BO había predicho (media e IC) antes de medir."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df = self.leer().reset_index(drop=True)
        n = np.arange(1, len(df) + 1)
        INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
        AZUL, NARANJA = "#2a78d6", "#eb6834"
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                             "xtick.color": MUTED, "ytick.color": MUTED})
        fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="#fcfcfb")
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        # separadores de lote
        for b in sorted(df["lote"].unique()):
            idx = n[df["lote"] == b]
            if b > df["lote"].min():
                ax.axvline(idx.min() - 0.5, color=GRID, lw=1)
            ax.text(idx.mean(), 1.01, f"Lote {b}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=MUTED, fontsize=9)
        ini = df["origen"].isin(["sobol", "importado"]).to_numpy()
        med = (df["estado"] == "medido").to_numpy()
        q = df["Q"].to_numpy(float)
        bo = ~ini
        # predicción del GP-BO antes de medir (solo propuestas del BO)
        tiene = bo & df["GPBO_media"].notna().to_numpy()
        ax.axhline(self.q_max, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(0.5, self.q_max + 0.8, f"Capacidad teórica {self.q_max:g} mAh/g", color=MUTED,
                fontsize=8.5, va="bottom")
        ax.errorbar(n[tiene] + 0.18, df.loc[tiene, "GPBO_Q"],
                    yerr=[(df.loc[tiene, "GPBO_Q"] - df.loc[tiene, "GPBO_IC_inf"]).clip(lower=0),
                          (df.loc[tiene, "GPBO_IC_sup"] - df.loc[tiene, "GPBO_Q"]).clip(lower=0)],
                    fmt="D", ms=5, mfc="#fcfcfb", mec=NARANJA, ecolor=NARANJA, elinewidth=1,
                    capsize=0, alpha=0.45, label="GP-BO: predicción al proponer (IC95 de la capacidad)")
        ax.plot(n[ini & med], q[ini & med], "o", ms=8, color=AZUL, mec="#fcfcfb", mew=2,
                label="Ensayos iniciales")
        ax.plot(n[bo & med], q[bo & med], "s", ms=8, color=NARANJA, mec="#fcfcfb", mew=2,
                label="Propuestos por el BO (medidos)")
        mejor = pd.Series(np.where(med, q, np.nan)).cummax().ffill().to_numpy()
        ax.step(n, mejor, where="mid", color=INK2, lw=2, label="Mejor Q medida hasta ese ensayo")
        fall = (df["estado"] == "fallido").to_numpy()
        if fall.any():
            ax.plot(n[fall], np.full(fall.sum(), np.nanmin(q) - 5 if med.any() else 100), "x",
                    color=MUTED, ms=8, label="Fallido (sin Q)")
        try:
            _, info = self.recomendar()
            rec = pd.read_csv(self.dir / "recomendacion.csv", encoding="utf-8-sig").iloc[0]
            for id_ in str(rec["ids"]).split("+"):
                k = int(df.index[df["id"] == id_][0])
                ax.annotate(f"Recomendado: {id_}", (n[k], q[k]), xytext=(-12, 16),
                            textcoords="offset points", ha="right", fontsize=9, color=INK,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
                break
        except Exception:
            pass
        ax.set_xlim(0.4, len(df) + 0.6)
        lo_y = ax.get_ylim()[0]
        ax.set_ylim(lo_y, self.q_max + 9)          # espacio para la etiqueta del recomendado
        ax.set_xticks(n)
        ax.set_xticklabels(df["id"], rotation=90, fontsize=8)
        ax.set_ylabel("Q de descarga a 0.1C (mAh/g)")
        titulo = "Campaña de optimización bayesiana" + ("" if self.es_real else " — DEMOSTRACIÓN (datos simulados)")
        ax.set_title(titulo, loc="left", color=INK, fontsize=12, pad=22)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
        fig.tight_layout()
        d = self.dir / "figuras"
        d.mkdir(exist_ok=True)
        ruta = d / "avance.png"
        fig.savefig(ruta, dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        return ruta
