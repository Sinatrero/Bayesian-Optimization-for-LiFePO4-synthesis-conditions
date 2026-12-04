"""Campaña REAL de optimización bayesiana de la síntesis solvotermal de LFP.

Estrategia: config.yaml > bo.estrategia_final (qUCB · Matérn 5/2 ARD · β = 1), lotes de 4.

Flujo:
  python ejecutar_lab_real.py iniciar                       # 8 ensayos Sobol (lotes 1 y 2) + reactivos
  python ejecutar_lab_real.py resultado E01 152.3 150.1 149.8   # Q de las 3 celdas (mAh/g, 0.1C)
  python ejecutar_lab_real.py resultado E02 140.2 95.0 141.0 --mediana --nota "celda 2 con fuga"
  python ejecutar_lab_real.py fallido E05 --nota "Fe3O4 en DRX"  # síntesis sin Q (no entra al GP)
  python ejecutar_lab_real.py proponer                      # siguiente lote de 4 (qUCB)
  python ejecutar_lab_real.py proponer --repetir 2          # último lote: 2 qUCB + 2 réplicas
  python ejecutar_lab_real.py proponer --rehacer            # vuelve a proponer un lote BO sin resultados
  python ejecutar_lab_real.py estado                        # tabla de la campaña
  python ejecutar_lab_real.py recomendar                    # recomendación por la media del GP-BO
  python ejecutar_lab_real.py reactivos E07                 # repite la hoja de reactivos de un ensayo

  python ejecutar_lab_real.py gplab                          # respuesta probable del GP-lab (pendientes)
  python ejecutar_lab_real.py grafico                        # figura de avance (figuras/avance.png)

Demostración (carpeta aparte, config.yaml > laboratorio_real.carpeta_demo; la real no se toca):
  python ejecutar_lab_real.py --demo iniciar --sin-sobol      # demo vacía
  python ejecutar_lab_real.py --demo importar demo/literatura_para_demo.xlsx   # filas con usar = sí
  python ejecutar_lab_real.py --demo proponer                 # el BO propone el lote 3
  python ejecutar_lab_real.py --demo gplab                    # el GP-lab "hace" esos ensayos (solo muestra)
  python ejecutar_lab_real.py --demo gplab --registrar        # ... y los registra como resultados
  python ejecutar_lab_real.py --demo gplab --t_h 12 --agua 0.5 --Li_Fe 2 --P_Fe 1.2 --Li_M 0.8
  python ejecutar_lab_real.py --demo reiniciar --si           # borra la demo y empieza de nuevo
"""
from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")   # avisos de torch/numpy sin efecto en el resultado
if hasattr(sys.stdout, "reconfigure"):   # consola de Windows: que β, ±, → no rompan la salida
    sys.stdout.reconfigure(errors="replace")

import pandas as pd

from real.campana import Campana

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def _tabla_propuesta(c: Campana, nuevo: pd.DataFrame, rea: pd.DataFrame, avisos: list):
    nivel = int(round(100 * c.real["nivel_ic"]))
    print("\nCondiciones (t en h, agua v/v, Li:Fe, P:Fe, [Li] en mol/L):")
    cond = nuevo[["id", "lote", "origen"] + c.alias].copy()
    print(cond.to_string(index=False))

    print(f"\nPredicción de la capacidad (mAh/g a 0.1C) — valor más probable [IC{nivel}], "
          f"con el límite físico 0–{c.q_max:g}:")
    filas = []
    for _, r in nuevo.iterrows():
        f = {"id": r["id"]}
        if pd.notna(r["GPBO_media"]):
            f["GP-BO"] = f"{r['GPBO_Q']:6.1f}  [{r['GPBO_IC_inf']:.0f}, {r['GPBO_IC_sup']:.0f}]"
        else:
            f["GP-BO"] = "— (sin datos aún)"
        f["GP-lab (respuesta probable)"] = (f"{r['GPlab_Q']:6.1f}  [{r['GPlab_IC_inf']:.0f}, "
                                            f"{r['GPlab_IC_sup']:.0f}]")
        f["extrapola"] = "sí" if r["GPlab_incert_relativa"] > c.cfg["laboratorio"]["umbral_extrapolacion"] else "no"
        if r.get("repite_ensayo"):
            f["réplica de"] = r["repite_ensayo"]
        filas.append(f)
    print(pd.DataFrame(filas).to_string(index=False))
    _tabla_reactivos(nuevo["id"], rea)
    for a in avisos:
        print("  ! " + a)


def _tabla_reactivos(ids, rea: pd.DataFrame):
    print("\nReactivos para 60 mL de solventes:")
    t = rea.copy()
    t.insert(0, "id", list(ids))
    cols = ["id", "LiOH_H2O_g", "FeSO4_7H2O_g", "H3PO4_85_g", "H3PO4_85_mL"]
    if "ascorbico_g" in t:
        cols.append("ascorbico_g")
    cols += ["agua_mL", "EG_mL", "LFP_esperado_g"]
    print(t[cols].round({"LiOH_H2O_g": 4, "FeSO4_7H2O_g": 4, "H3PO4_85_g": 4, "H3PO4_85_mL": 2,
                         "ascorbico_g": 4, "agua_mL": 1, "EG_mL": 1, "LFP_esperado_g": 2})
          .to_string(index=False))
    print("  (agua aportada por hidratos y H3PO4: "
          + ", ".join(f"{i} {v:.1f} mL" for i, v in zip(ids, rea["agua_de_reactivos_mL"]))
          + "; ver fraccion_agua_efectiva en reactivos.csv)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", default=None, help="carpeta de la campaña (por defecto la de config.yaml)")
    ap.add_argument("--demo", action="store_true",
                    help="trabaja en la carpeta de demostración (laboratorio_real.carpeta_demo)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("iniciar", help="genera los 8 ensayos Sobol iniciales")
    i.add_argument("--sin-sobol", action="store_true", help="(práctica) campaña vacía para 'importar'")
    im = sub.add_parser("importar", help="(práctica) carga ensayos ya medidos desde Excel/CSV")
    im.add_argument("archivo")
    g = sub.add_parser("gplab", help="respuesta del GP-lab para los pendientes o unas condiciones")
    for al in ("t_h", "agua", "Li_Fe", "P_Fe", "Li_M"):
        g.add_argument(f"--{al}", type=float)
    g.add_argument("--ids", nargs="+", help="solo estos ensayos pendientes")
    g.add_argument("--registrar", action="store_true", help="(práctica) registrar como resultados")
    rr = sub.add_parser("reiniciar", help="(práctica) borra la carpeta de práctica")
    rr.add_argument("--si", action="store_true", help="confirma el borrado")
    sub.add_parser("grafico", help="figura de avance de la campaña")
    r = sub.add_parser("resultado", help="registra las capacidades de las celdas de un ensayo")
    r.add_argument("id")
    r.add_argument("celdas", nargs="+", type=float, help="Q de cada celda (mAh/g)")
    r.add_argument("--mediana", action="store_true", help="Q = mediana (si una celda falla)")
    r.add_argument("--nota", default="")
    f = sub.add_parser("fallido", help="síntesis sin capacidad medible (no entra al GP)")
    f.add_argument("id")
    f.add_argument("--nota", required=True)
    p = sub.add_parser("proponer", help="propone el siguiente lote con el BO")
    p.add_argument("--repetir", type=int, default=0, help="n.º de réplicas de los mejores (por media del GP)")
    p.add_argument("--rehacer", action="store_true", help="descarta el último lote BO sin resultados")
    sub.add_parser("estado")
    sub.add_parser("recomendar")
    q = sub.add_parser("reactivos")
    q.add_argument("id")
    a = ap.parse_args(argv)

    if a.demo and a.carpeta:
        print("Error: usa --demo o --carpeta, no ambos")
        return 1
    c = Campana(a.carpeta)
    if a.demo:
        c = Campana(c.real.get("carpeta_demo", "campana_demo"))
    if not c.es_real:
        print(f"*** PRÁCTICA / DEMO — carpeta {c.dir.name} (la campaña real no se toca) ***")
    try:
        if a.cmd == "iniciar" and a.sin_sobol:
            c.iniciar(sin_sobol=True)
            print(f"Campaña de práctica vacía creada en {c.dir}. Siguiente: importar <archivo>")

        elif a.cmd == "iniciar":
            df, rea, av = c.iniciar()
            print(f"Campaña creada en {c.dir}")
            print(f"Diseño inicial Sobol: {len(df)} ensayos (semilla {c.semilla}).")
            _tabla_propuesta(c, df, rea, av)
            print("\nHojas de laboratorio: lotes/lote_01.xlsx y lote_02.xlsx")

        elif a.cmd == "resultado":
            fila = c.registrar(a.id, a.celdas, a.mediana, a.nota)
            de = "" if pd.isna(fila["DE_celdas"]) else f", DE entre celdas {fila['DE_celdas']:.1f}"
            print(f"{fila['id']}: Q = {fila['Q']:.1f} mAh/g ({fila['regla_Q']}{de})")
            if pd.notna(fila["GPBO_media"]):
                print(f"   GP-BO había predicho {fila['GPBO_Q']:.1f} "
                      f"[{fila['GPBO_IC_inf']:.0f}, {fila['GPBO_IC_sup']:.0f}]")
            pend = c.leer().query("estado == 'pendiente'")["id"].tolist()
            print("   Pendientes: " + (", ".join(pend) if pend else "ninguno → ya puedes 'proponer'"))

        elif a.cmd == "fallido":
            c.marcar_fallido(a.id, a.nota)
            print(f"{a.id.upper()} marcado como fallido (no entra al GP-BO).")

        elif a.cmd == "proponer":
            print(f"Ajustando GP-BO ({c.kernel}) y optimizando {c.adq} (β = {c.valor:g})…")
            nuevo, rea, av = c.proponer(a.repetir, a.rehacer)
            lote = int(nuevo["lote"].iloc[0])
            gp = pd.read_csv(c.f_gp, encoding="utf-8-sig").query("lote == @lote").iloc[0]
            print(f"\nLote {lote} — GP ajustado con {gp['n_datos_ajuste']} ensayos: "
                  f"amplitud {gp['amplitud_mAh_g']:.1f} mAh/g, ruido {gp['ruido_mAh_g']:.1f} mAh/g, "
                  "escalas " + ", ".join(f"{x} {gp['ls_' + x]:.2f}" for x in c.alias))
            _tabla_propuesta(c, nuevo, rea, av)
            print(f"\nHoja de laboratorio: lotes/lote_{lote:02d}.xlsx")

        elif a.cmd == "estado":
            df = c.leer()
            cols = ["id", "lote", "origen"] + c.alias + ["Q", "DE_celdas", "GPBO_Q", "GPlab_Q",
                                                         "estado", "notas"]
            print(df[cols].round(2).to_string(index=False))
            n = df["estado"].value_counts().to_dict()
            print(f"\nMedidos {n.get('medido', 0)}, pendientes {n.get('pendiente', 0)}, "
                  f"fallidos {n.get('fallido', 0)}")

        elif a.cmd == "recomendar":
            tab, info = c.recomendar()
            nivel = int(round(100 * c.real["nivel_ic"]))
            if info["n_medidos"] < info["n_plan"] or info["pendientes"]:
                print(f"(Recomendación PROVISIONAL: {info['n_medidos']} de {info['n_plan']} "
                      f"ensayos planificados medidos.)")
            cols = ["puesto", "ids"] + c.alias + ["Q_medida", "GPBO_final_media", "GPBO_final_Q",
                                                  "GPBO_final_IC_inf", "GPBO_final_IC_sup"]
            print(tab[cols].head(8).round(2).to_string(index=False))
            m = tab.iloc[0]
            print(f"\nRecomendación (mayor media del GP-BO con todos los datos): {m['ids']}")
            print("  " + ", ".join(f"{x} = {m[x]:g}" for x in c.alias))
            print(f"  Q estimada {m['GPBO_final_Q']:.1f} mAh/g "
                  f"(IC{nivel} de la capacidad, con límite 0–{c.q_max:g}: "
                  f"[{m['GPBO_final_IC_inf']:.0f}, {m['GPBO_final_IC_sup']:.0f}]); "
                  f"Q medida {m['Q_medida']:.1f}")
            if info["mejor_medido"] != m["ids"]:
                print(f"  Nota: la mayor Q medida es {info['mejor_medido']} "
                      f"({info['mejor_medido_Q']:.1f} mAh/g); se prefiere la media del GP por el ruido.")
            if m["GPBO_final_media"] > c.q_max:
                print(f"  (La media bruta del GP es {m['GPBO_final_media']:.1f}: supera la teórica; "
                      f"se informa {c.q_max:g}.)")
            print("  El orden se decide con la media bruta del GP (GPBO_final_media), como en el lab virtual.")
            print("Tabla completa: recomendacion.csv")

        elif a.cmd == "reactivos":
            from real import reactivos
            df = c.leer()
            fila = df[df["id"] == a.id.upper()]
            if fila.empty:
                raise KeyError(f"No existe el ensayo {a.id}")
            _tabla_reactivos(fila["id"], reactivos.calcular(c.X(fila), c.alias, c.real))

        elif a.cmd == "importar":
            imp, av = c.importar(a.archivo)
            print(f"Importados {len(imp)} ensayos (ya medidos):")
            print(imp[["id", "lote"] + c.alias + ["Q", "GPlab_Q", "notas"]].round(2).to_string(index=False))
            for x in av:
                print("  ! " + x)
            print("Siguiente: proponer")

        elif a.cmd == "gplab":
            cond = [getattr(a, al) for al in c.alias]
            nivel = int(round(100 * c.real["nivel_ic"]))
            if any(v is not None for v in cond):
                if any(v is None for v in cond):
                    raise ValueError("Da las 5 condiciones: --t_h --agua --Li_Fe --P_Fe --Li_M")
                if a.registrar:
                    raise ValueError("--registrar solo funciona con ensayos pendientes (sin condiciones)")
                res = c.consultar_gplab([cond])
                res.insert(0, "id", "consulta")
                fuera = c.fuera_de_dominio(cond)[0]
                if fuera:
                    print(f"  ! fuera del dominio del BO: {fuera}")
            elif a.registrar:
                res = c.ensayo_virtual(a.ids)
            else:
                df = c.leer()
                pend = df[df["estado"] == "pendiente"]
                if a.ids:
                    pend = pend[pend["id"].isin([i.upper() for i in a.ids])]
                if pend.empty:
                    raise RuntimeError("No hay ensayos pendientes. Da condiciones con --t_h ... --Li_M")
                res = c.consultar_gplab(c.X(pend), list(pend["id"]))
                res.insert(0, "id", pend["id"].to_numpy())
            print(f"\nGP-lab — respuesta probable (valor más probable [IC{nivel}] de la capacidad, "
                  f"límite 0–{c.q_max:g}):")
            t = res[["id"] + c.alias].copy()
            t["GP-lab media [IC]"] = [f"{m:6.1f}  [{lo:.0f}, {hi:.0f}]" for m, lo, hi in
                                      zip(res["GPlab_Q"], res["GPlab_IC_inf"], res["GPlab_IC_sup"])]
            if "GPlab_virtual" in res:
                t["LFP virtual"] = res["GPlab_virtual"].round(1)
                t["celdas (mAh/g)"] = [f"{x:.1f} / {y:.1f} / {z:.1f}" for x, y, z in
                                       zip(res["Q_celda1"], res["Q_celda2"], res["Q_celda3"])]
                t["Q promedio"] = res["Q_promedio"].round(1)
            print(t.to_string(index=False))
            if "modo" in res:
                print(f"  (modo {res['modo'].iloc[0]}: 'LFP virtual' es el valor que el GP-lab da como "
                      "resultado del ensayo; las 3 celdas añaden dispersión simulada)")
            if a.registrar:
                print("Registrados como resultados. Siguiente: proponer")
            elif "Q_promedio" in res and res["id"].iloc[0] != "consulta":
                print("Para registrarlos: gplab --registrar (o 'resultado Exx c1 c2 c3' a mano)")

        elif a.cmd == "reiniciar":
            if not a.si:
                raise ValueError(f"Esto borra {c.dir}. Repite con --si para confirmar.")
            c.reiniciar()
            print(f"Carpeta {c.dir.name} borrada.")

        elif a.cmd == "grafico":
            ruta = c.grafico()
            print(f"Figura guardada en {ruta}")
    except (FileNotFoundError, FileExistsError, KeyError, ValueError, RuntimeError) as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
