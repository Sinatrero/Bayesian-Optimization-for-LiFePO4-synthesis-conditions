# Bayesian optimization of solvothermal LiFePO₄ synthesis

> **Status: work in progress.** In-silico study finished; experimental campaign in the lab is about to start.
> Part of my undergraduate thesis in Chemical Engineering (Universidad Nacional de Ingeniería, Lima, Peru).

This project uses **Bayesian optimization (BO)** to choose the solvothermal synthesis conditions of LiFePO₄ (LFP)
that maximize its **first-cycle specific discharge capacity at 0.1C** as a Li-ion battery cathode,
with as few syntheses as possible.

Synthesis route: solvothermal in ethylene glycol / water at 180 °C (LiOH·H₂O, FeSO₄·7H₂O, H₃PO₄, ascorbic acid),
4 autoclaves per batch.

## Approach

1. **Virtual lab (GP-lab).** A Gaussian process trained on data extracted from the literature
   (41 rows from 11 papers) acts as a simulator. Each random draw of the GP is a "virtual LFP":
   a plausible capacity landscape consistent with the literature.
2. **Choosing the BO strategy in silico.** Acquisition functions (qUCB, EI + Kriging believer, qLogEI),
   kernels and exploration parameters are compared on 30 virtual LFPs, with three noise levels,
   against a Sobol (model-free) baseline. Separate seed groups are used for tuning and final evaluation.
3. **Real campaign.** 2 initial Sobol batches + 4 BO batches of 4 syntheses = 24 experiments.
   A command-line program proposes each batch, computes the reagents and logs the results.

| Search space (BO domain) | Range |
|---|---|
| Synthesis time | 8–24 h |
| Water fraction in EG/H₂O | 0–1 |
| Li:Fe molar ratio | 2.4–3 |
| P:Fe molar ratio | 1–1.5 |
| [Li] | 0.4–1.2 mol/L |

## Main in-silico results

| Strategy | Experiments to reach 95 % of range | Campaigns that reach it | Regret |
|---|---|---|---|
| qUCB · Matérn 5/2 ARD · β = 2 | 13.2 | 88 % | 1.48 mAh/g |
| EI + Kriging believer · ARD · ξ = 5 | 13.2 | 86 % | 1.64 mAh/g |
| Sobol (no model) | 15.7 | 67 % | 3.51 mAh/g |

Both BO strategies beat the Sobol baseline (paired Wilcoxon test, Holm-corrected p < 0.05); they do not differ from each other.

![Convergence](lfp_bo_v1\resultados\bo\muestra\ini2_bo4\figuras\bo_2_convergencia.png)

## Repository structure

| Folder / file | Content |
|---|---|
| `config.yaml` | All settings: variable ranges, kernels, BO domain, budget, seeds |
| `datos/` | Literature data template and loader |
| `modelo/`, `validacion/` | GP-lab: candidate kernels, grouped cross-validation, kernel selection |
| `lab_virtual/` | Virtual lab (mean / sampled "virtual LFP" modes) |
| `bo/` | BO in BoTorch: search space, GP model, acquisition functions, campaign loop |
| `real/`, `ejecutar_lab_real.py` | Program for the real lab campaign (proposals, reagents, logging) |
| `ejecutar_*.py`, `analisis_*.py` | Entry points for validation, BO study, figures and statistics |
| `docs/GUIA_DE_USO.md` | Detailed usage guide and design decisions (Spanish) |

## Quick start

```bash
pip install -r requirements.txt
python pruebas.py                 # sanity checks of the virtual lab
python ejecutar_bo.py prueba      # short BO test run (~1 min)
```

See `docs/GUIA_DE_USO.md` for the full workflow.

## Data

The training data come from published papers; each row in `datos/Plantilla_literatura_LFP.xlsx` cites its source.
Experimental data from the lab are not included in this repository.

## Acknowledgements and references

- Methodology inspired by L. Ortner, *Bayesian optimization of material synthesis parameters*,
  Bachelor's thesis, Technical University of Munich (2023).
- BoTorch: Balandat et al., *NeurIPS* (2020).

## License

Code released under the MIT License (see `LICENSE`).
