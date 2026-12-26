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

## ¿Se transfiere a un framework no visto?

`framework_exp.py` entrena con seis frameworks y evalúa en el séptimo. El AUROC se mide
dentro del framework excluido, así que reconocer el framework no ayuda.

| Entrada | AG2 | AppWorld | ChatDev | HyperAgent | Magentic | MetaGPT | OpenManus | Media ± desv. |
|---|---|---|---|---|---|---|---|---|
| 10 % | 0.585 | 0.567 | 0.619 | 0.656 | 0.448 | 0.579 | 0.486 | 0.563 ± 0.073 |
| 25 % | 0.559 | 0.468 | 0.562 | 0.553 | 0.535 | 0.582 | 0.462 | 0.532 ± 0.047 |
| 50 % | 0.532 | 0.539 | 0.513 | 0.612 | 0.608 | 0.585 | 0.478 | 0.552 ± 0.051 |
| 100 % | 0.542 | 0.456 | 0.535 | 0.619 | 0.594 | 0.487 | 0.481 | 0.531 ± 0.060 |
| Control | 0.512 | 0.500 | 0.753 | 0.500 | 0.500 | 0.672 | 0.500 | 0.562 ± 0.105 |
| Modos evaluados | 11 | 4 | 13 | 6 | 12 | 13 | 3 | |
| Trazas | 597 | 30 | 326 | 30 | 195 | 430 | 30 | |

- **Casi no se transfiere.** El AUROC baja de cerca de 0.83 a entre 0.53 y 0.56, y no supera
  de media al control.
- **En ChatDev y MetaGPT el control gana al texto.** Saber qué LLM se usó predice más que leer
  la traza. En los frameworks con un solo LLM el control vale 0.5 por construcción.
- **Dentro de una misma configuración** queda entre 0.51 y 0.53 (análisis exploratorio que el
  script no genera).
- Solo cuentan los modos con al menos 10 positivos y 10 negativos en el framework excluido, así
  que cada columna promedia modos distintos y no es comparable directamente con la tabla de
  arriba. AppWorld, HyperAgent y OpenManus tienen 30 trazas: sus valores son muy ruidosos.
- El control separa el nombre de la configuración en palabras, para que un LLM compartido se
  pueda transferir. Los AUROC por modo están en `framework_auroc.json`.

Esto vale para TF-IDF con regresión logística. No descarta que otro tipo de modelo encuentre
señal que sí se transfiera.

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
uv sync --locked
uv run load.py
uv run prefix_exp.py
uv run plot_prefix.py
uv run framework_exp.py
```
