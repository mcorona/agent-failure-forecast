# AUROC según el porcentaje de traza observado

![AUROC macro según el % de traza observado](fig_auroc_vs_prefix.png)

AUROC macro, media ± desviación estándar muestral entre los 5 folds:

| Entrada | 14 modos de falla | 3 categorías MAST |
|---|---|---|
| 10 % | 0.827 ± 0.011 | 0.827 ± 0.010 |
| 25 % | 0.831 ± 0.007 | 0.837 ± 0.010 |
| 50 % | 0.835 ± 0.004 | 0.834 ± 0.016 |
| 100 % | 0.829 ± 0.004 | 0.828 ± 0.018 |
| Control: solo el nombre de la configuración | 0.819 ± 0.006 | 0.816 ± 0.010 |

## Lectura

- **Ver más traza casi no ayuda.** Entre el 10 % y el 100 %, el AUROC se mueve menos de 0.01.
- **Esto no demuestra que las fallas se anticipen con el 10 % de la traza.** Saber solo el
  framework, el modelo y el benchmark ya da 0.819. El texto añade entre 0.007 y 0.016 en
  promedio (14 modos).
- **Dentro de una misma configuración la señal es débil.** El AUROC medio es 0.590, 0.595,
  0.598 y 0.594 para 10, 25, 50 y 100 %. Es un análisis exploratorio que `prefix_exp.py` no
  genera: predicciones fuera de fold agrupadas, media simple de 115 pares configuración-modo
  con al menos 10 positivos y 10 negativos.

## Método

- Datos: 1638 trazas de `mcemri/MAST-Data` (revisión fijada en `load.py`).
- Prefijo: primer k % de los caracteres de cada traza.
- Modelo: TF-IDF de palabras (`sublinear_tf`, `min_df=2`, máximo 50 000 términos), ajustado
  solo con el train de cada fold, y `LogisticRegression` one-vs-rest con `C=1`.
- Folds: los mismos para todas las filas. Los textos idénticos van siempre al mismo fold y se
  estratifica por la etiqueta más rara de cada traza.
- La figura muestra los 14 modos. Los valores por fold están en `prefix_auroc.json`.

## Límites

- Las etiquetas las puso un LLM, no personas.
- El modo `2.4` tiene 24 positivos, 4 o 5 por fold, así que su AUROC es inestable y pesa 1/14
  en el promedio.
- El k % se calcula sobre la longitud final, que en producción no se conoce de antemano.
- La desviación entre folds no es un intervalo de confianza: los folds comparten datos de train.

## Reproducir

```sh
.venv/bin/python load.py
.venv/bin/python prefix_exp.py
.venv/bin/python plot_prefix.py
```
