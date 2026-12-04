# lfp_bo — Laboratorio virtual (GP) para la síntesis solvotermal de LiFePO4

Primera etapa del programa de tesis: un proceso gaussiano (GP) entrenado con la tabla de
literatura que, dadas unas condiciones de síntesis, devuelve una capacidad de descarga
simulada a 0.1C. Servirá para probar la optimización bayesiana (BO) antes de ir al laboratorio
y, más adelante, para mostrar la "respuesta probable" junto a cada propuesta.

## Instalación

```bash
pip install numpy scipy pandas scikit-learn openpyxl pyyaml joblib matplotlib
pip install botorch          # solo para la optimización bayesiana (instala también torch)
```

## Uso

```bash
python ejecutar_validacion.py      # selección de kernel + validación + modelo final (~30 min)
python ejecutar_validacion.py --rapido   # versión corta para probar (~4 min)
python -m modelo.indicadores_ortner  # 3 indicadores de Ortner, división aleatoria como Ortner (~15 min)
python -m modelo.indicadores_ortner_agrupado  # los mismos 3 indicadores con 5-fold agrupado por artículo (~12 min)
python fijar_kernel.py             # ajusta el modelo final con el kernel de config.yaml
python ejecutar_graficos.py        # figuras en resultados/figuras/
python pruebas.py                  # pruebas de coherencia del laboratorio virtual
```

En código:

```python
from lab_virtual.laboratorio import crear_laboratorio

x = {"t_h": 4, "agua": 0.25, "Li_Fe": 3, "P_Fe": 1, "Li_M": 0.6}

lab = crear_laboratorio(modo="media")        # mejor estimación del GP
print(lab.predecir(x))                         # Q_media e IC95, sin guardar nada

lab = crear_laboratorio(modo="muestra", semilla=1)   # un "LFP virtual" concreto
r = lab.ensayar(x)                             # un experimento (con ruido)
print(r.Q, r.avisos)
lab.ensayar([x, {**x, "t_h": 10}])             # lote de 2 (dos hornos)
lab.historial_df()                             # todos los ensayos realizados
```

Variables (alias → columna de la plantilla): `t_h` (t síntesis, h), `agua` (fracción de agua v/v),
`Li_Fe`, `P_Fe` (relaciones molares) y `Li_M` ([Li], mol/L).

## Estructura

| Archivo | Qué hace |
|---|---|
| `config.yaml` | Rangos fijos de las variables, transformaciones log, corrección por C-rate, límites del laboratorio, parámetros de validación |
| `datos/carga.py` | Lee la plantilla (filas "Incluir = sí" y completas), corrige 0.2C → 0.1C (+5 mAh/g), normaliza a [0, 1] con los rangos fijos |
| `modelo/gp.py` | 12 kernels candidatos justificados y la clase `ModeloGP` (ajuste, predicción, guardado) |
| `validacion/cv.py` | 5-fold agrupado por artículo (repetido) y 5-fold aleatorio; métricas RMSE, R², NLPD, cobertura IC95, fallas graves |
| `validacion/curva_aprendizaje.py` | Error frente a n.º de filas de entrenamiento y "tasa de aprendizaje" |
| `modelo/seleccion_kernel.py` | Regla de elección (3 criterios) y validación anidada |
| `lab_virtual/laboratorio.py` | `LaboratorioVirtual`: modos media/muestra, ruido, recorte 0–170, avisos |
| `ejecutar_validacion.py` / `ejecutar_graficos.py` | Corren todo y guardan tablas/figuras en `resultados/` |
| `pruebas.py` | Verifica que el laboratorio coincide con el GP y se comporta como se espera |

## Decisiones de diseño

- **Validación**: 5-fold agrupado por artículo, repetido 20 veces. Ningún artículo aparece a la vez
  en entrenamiento y prueba, porque el laboratorio propio será un "artículo nuevo". El 5-fold
  aleatorio se reporta solo para comparar con Ortner (2023).
- **Hiperparámetros**: máxima verosimilitud marginal (L-BFGS-B) con reinicios aleatorios; en cada
  partición de validación se reajustan solo con los datos de entrenamiento.
- **Regla de elección del kernel**: menor NLPD → empates dentro de 1 error estándar → se descartan
  los que no aprenden (tasa ≥ 0) o fallan más → gana el más simple. La validación anidada
  repite la regla completa dentro de cada partición para reportar un error no optimista.
- **Kernel final: Matérn 3/2 isotrópico + ruido blanco**, fijado en `config.yaml`. Se eligió con
  los tres indicadores del segundo paso de selección de Ortner (2023), dando prioridad a la tasa
  de aprendizaje como él: los cuatro kernels isotrópicos empataron y se tomó el más estándar en BO.
  La regla automática (NLPD agrupada) elegía RQ iso, que con α en el tope equivale a RBF iso.
- **Laboratorio, modo `media`**: devuelve la media del GP (un solo "mundo", suave).
  **Modo `muestra`**: sortea una función plausible del GP y la mantiene fija (condicionamiento
  secuencial); cada semilla es un LFP virtual distinto. Para comparar BO contra otras estrategias
  se usan muchas semillas.
- **Avisos**: fase impura si Li:Fe > 3.1 (`accion: aviso` o `penalizar` en config), recorte a
  [0, 170] mAh/g, y extrapolación cuando la incertidumbre relativa > 0.8 o una variable sale del
  rango configurado.

## Para agregar datos

Agrega filas en la plantilla (`datos/Plantilla_literatura_LFP.xlsx`), marca "Incluir en modelo = sí"
y vuelve a correr `ejecutar_validacion.py` y `ejecutar_graficos.py`.

## Optimización bayesiana (BO) sobre el laboratorio virtual

```bash
python ejecutar_bo.py prueba                   # 4 corridas cortas (~1 min): comprueba que todo funciona
python ejecutar_bo.py oraculos                 # sortea y guarda los LFP virtuales de todas las semillas
python ejecutar_bo.py seleccion  --n-jobs 4    # elige xi y beta (semillas de selección, sigma = 2 mAh/g)
python ejecutar_bo.py evaluacion --n-jobs 4    # compara las estrategias afinadas (semillas de evaluación, sigma = 0/2/5)
python ejecutar_bo.py evaluacion --n-jobs 4 --con-sobol   # agrega la línea base sin modelo
python ejecutar_graficos_bo.py                 # 4 figuras en resultados/bo/<modo>/<diseño>/figuras

python analisis_af_ef.py                       # script análisis de AF EF
```

`<diseño>` = `ini2_bo4`, `ini1_bo5`, etc., según `bo.presupuesto`, para comparar presupuestos sin mezclar resultados.
`--n-semillas 5` corre una versión corta; `--modo media` usa la media del GP-lab como LFP virtual.
Si se interrumpe, al relanzar se saltan las corridas ya guardadas en `resultados/bo/<modo>/<diseño>/<etapa>/corridas/`.

| Archivo | Qué hace |
|---|---|
| `config.yaml` (sección `bo`) | Dominio del BO y resolución práctica, presupuesto (2 lotes Sobol + 4 lotes BO de 4), metas, ruido del oráculo, kernels, adquisiciones con sus xi/beta, semillas |
| `bo/espacio.py` | Dominio del BO: unidades originales <-> cubo unitario (log10 en t y [Li]), redondeo a la resolución |
| `bo/oraculo.py` | LFP virtual fijo por semilla (muestra del GP-lab en 4096 anclas + interpolación), ruido N(0, sigma), máximo en la rejilla |
| `bo/modelo_bo.py` | GP del BO en BoTorch: Matérn 5/2 iso o ARD con priors; se reajusta al final de cada lote |
| `bo/adquisicion.py` | EI + Kriging believer, qLogEI, qUCB, Sobol; reemplazo de propuestas repetidas tras redondear |
| `bo/bucle.py` | Una corrida completa (24 ensayos) y sus métricas |
| `ejecutar_bo.py` / `ejecutar_graficos_bo.py` | Etapas, paralelización, resúmenes, elección de xi/beta, figuras |

Decisiones:
- **GP del BO distinto del GP-lab** (evita el *inverse crime*); salida estandarizada internamente,
  xi en mAh/g y beta sin unidades (UCB = media + sqrt(beta) * desviación).
- **LFP virtual fijo por semilla**: todas las estrategias con la misma semilla enfrentan la misma
  función, el mismo ruido y el mismo diseño inicial.
- **Tres grupos de semillas** sin cruce: entrenamiento (ajuste, Sobol, Monte Carlo), selección
  (elegir xi/beta) y evaluación (comparación final).
- **Recomendación final** con dos reglas, ambas registradas: el ensayo con mayor Q medida y el
  ensayo con mayor media del GP-BO ajustado con los 24 datos (`bo.recomendacion` indica la
  principal, por defecto `media_gp`). La segunda filtra el ruido ("maldición del ganador").
- **Métricas** (con el valor verdadero de cada ensayo): `n_95` (95 % del máximo), `n_95_rango`
  (95 % del rango del LFP virtual), `n_meta` (>= 160 mAh/g), Q verdadera del punto recomendado
  y *regret*. La que decide se fija en `bo.metas.criterio`.
- El ruido de cada ensayo del laboratorio virtual ya no está fijado al del GP (~11 mAh/g):
  `laboratorio.sigma_ruido_mAh_g` o el argumento `sigma_ruido` de `crear_laboratorio`.

## Campaña real en el laboratorio (`ejecutar_lab_real.py`)

Usa la estrategia de `config.yaml > bo.estrategia_final` (qUCB · Matérn 5/2 ARD · β = 2) y
reutiliza `bo/espacio.py`, `bo/modelo_bo.py` y `bo/adquisicion.py`. Parámetros en
`config.yaml > laboratorio_real` (semilla, reactivos, purezas, ácido ascórbico).

```bash
python ejecutar_lab_real.py iniciar                          # 8 ensayos Sobol (lotes 1-2) + reactivos
python ejecutar_lab_real.py resultado E01 152.3 150.1 149.8  # Q de las 3 celdas -> Q = promedio
python ejecutar_lab_real.py resultado E02 140 95 141 --mediana --nota "celda 2 con fuga"
python ejecutar_lab_real.py fallido E05 --nota "Fe3O4 en DRX"  # sin Q: no entra al GP-BO
python ejecutar_lab_real.py proponer                         # siguiente lote de 4 (lotes 3-6)
python ejecutar_lab_real.py proponer --repetir 2             # último lote: 2 qUCB + 2 réplicas
python ejecutar_lab_real.py proponer --rehacer               # repropone un lote BO aún sin resultados
python ejecutar_lab_real.py estado
python ejecutar_lab_real.py recomendar                       # mayor media del GP-BO (no la mayor Q medida)
python ejecutar_lab_real.py reactivos E07
```

Para cada propuesta se muestra la media del GP-BO ± IC95 de una medición, la respuesta probable
del GP-lab (literatura; casi siempre marca "extrapola") y los reactivos para 60 mL.
Convención de reactivos: [Li] = mol de Li / 60 mL de solventes; agua = fracción · 60 mL y
EG = el resto; el agua de los hidratos y del H3PO4 al 85 % se informa aparte
(`reactivos.csv > fraccion_agua_efectiva`).

**Límite físico (0–170 mAh/g).** El GP no sabe que la capacidad no puede superar la teórica
del LFP. Lo que se informa (GP-BO y GP-lab) es la capacidad del material: valor más probable
= min(media, 170) e IC95 de máxima densidad (HPD) de la normal truncada a [0, 170], que
siempre contiene el valor más probable. El BO sigue decidiendo con la media
bruta (`GPBO_media`), igual que en el laboratorio virtual; los IC sin truncar quedan en las
columnas `*_bruto`. El límite no se aplica a las mediciones registradas.

Registro en `campana/`: `ensayos.csv` (registro oficial, con las predicciones hechas al proponer),
`reactivos.csv`, `gp_por_lote.csv` (hiperparámetros, semillas, huella de config), `lotes/lote_XX.xlsx`
(hoja de laboratorio), `recomendacion.csv`, `campana.xlsx` (solo consulta) y `registro.log`.
Registra los resultados con el comando, no editando el CSV en Excel (cambia los decimales).

Otros comandos: `gplab` (respuesta probable del GP-lab para los pendientes o para
`--t_h .. --Li_M ..`) y `grafico` (`campana/figuras/avance.png`).

### Modo demostración (`--demo`)

Trabaja en `campana_demo/` (`config.yaml > laboratorio_real.carpeta_demo`); la campaña real no
se toca. `importar`, `gplab --registrar`, `iniciar --sin-sobol` y `reiniciar` están bloqueados
en la carpeta real. El GP-lab hace de laboratorio: por defecto un "LFP virtual" fijo
(`demo.modo_gplab: muestra`, `semilla_gplab`), con 3 celdas simuladas (`sigma_celdas_mAh_g`).

```bash
python ejecutar_lab_real.py --demo iniciar --sin-sobol
python ejecutar_lab_real.py --demo importar demo/literatura_para_demo.xlsx   # filas con usar = sí
python ejecutar_lab_real.py --demo proponer
python ejecutar_lab_real.py --demo gplab              # qué "mide" el GP-lab en esas condiciones
python ejecutar_lab_real.py --demo gplab --registrar  # lo registra como resultado
python ejecutar_lab_real.py --demo proponer           # ... repetir hasta el lote 6
python ejecutar_lab_real.py --demo recomendar
python ejecutar_lab_real.py --demo grafico
python ejecutar_lab_real.py --demo reiniciar --si     # borra la demo
```
