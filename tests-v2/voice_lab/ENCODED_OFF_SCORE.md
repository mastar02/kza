# WE1-S · Evidencia acústica del apagado en estados de Turbo

## Prerregistro del 16 de diciembre de 2026

Protocolo experimental fijado antes de examinar estados o márgenes del
codificador. La hipótesis es que una separación lineal puede distinguir
más pares de apagado de [la grilla registrada](OFF_CONTRAST.md) que la
primera lectura neutral de Turbo, incluso al excluir del ajuste toda la
plantilla que se evalúa. El clasificador solo recibe estados acústicos.
La lectura de Turbo sirve de comparación después del ajuste.

### Entradas congeladas

- `summarize(features, rows)` recibe la grilla íntegra de
  `off_contrast_bank.grid()` en su orden original. Son 960 filas, primero
  el objetivo y luego el distractor de cada par. El arreglo NumPy float32
  finito mide 960 × 6400. Cada fila contiene la media y el desvío poblacional
  de 1280 componentes y luego las tres medias por tercio temporal en orden.
  El ejecutor externo verifica el modelo, la extracción y su vínculo con
  cada señal. La función opera en memoria.
- Cada registro contiene únicamente `id`, `wave` (SHA-256 hexadecimal
  minúsculo) y `turbo` (booleano `starts_off` de `off_contrast.transcript`).
  Exigir 920 señales individuales y 20 pares de gemelos `removed_quote`.
  Solo esos dos lados de la misma voz, plantilla, perfil y banco pueden
  compartir huella. Exigir también estados, indicador Turbo y predicción
  acústica idénticos en cada gemelo. Rechazar mezclas entre bancos o
  plantillas. No inferir igualdad de señales por similitud de estados.
- `primary` sigue `Case.primary` sin cambios. Aporta 204 pares de ajuste
  y 136 de validación. Los 84 y 56 pares de `extras` incluyen el infinitivo
  y los gemelos. Se evalúan aparte y nunca intervienen en el ajuste,
  normalización ni selección de umbral.

### Dos contrastes y dos umbrales fijos

1. En `leave_one_template_out`, para predecir cualquier fila de la plantilla
   `case.pair`, excluir **todas** sus filas de entrenamiento. Esto incluye
   las dos clases, todas las voces, perfiles y complementos, incluso para
   predecir las filas de validación. Cada una de las 17 plantillas primarias
   deja 192 pares de ajuste. Para las siete plantillas extra el ajuste ya
   las excluye por completo. Reutilizar en ellas el modelo de 204 pares.
2. En `all_fit`, entrenar sobre los 204 pares primarios de ajuste y puntuar
   toda la grilla. En el propio ajuste es un diagnóstico de memorización.
   En validación comparte plantillas con el ajuste. El contraste principal
   sigue siendo el primero. El embargo retiene índices de plantilla, sin
   prometer vocabulario, fonemas o complementos globalmente disjuntos.
3. Recalcular por modelo en float64 la media y el desvío poblacional de
   cada columna solo con las filas que entrenan. Dividir por el mayor entre
   el desvío y 0,000001. Recortar los valores estandarizados a ±5 y después
   normalizar por la norma L2 de cada fila, dejando la fila nula en cero.
   No centrar ni escalar contra el resto de las filas evaluadas.
4. Usar +1 para cada objetivo y −1 para cada distractor con el mismo peso
   y exactamente la misma cantidad por clase. Resolver sin intercepto
   `(Z Zᵀ + 0.20 I) a = y`. Para la fila normalizada `z` el margen es
   `z · (Zᵀ a)`. Validar finitud. No guardar estados ni coeficientes.
5. `margin` exige margen estrictamente mayor que cero. `strict` exige
   superar estrictamente el máximo entre cero y todos los márgenes de
   distractores del ajuste de ese modelo. El empate se abstiene. No buscar
   cortes en validación. El cero de falsas alarmas de `strict` sobre el
   propio entrenamiento se obtiene por construcción.

### Unidades y criterio de lectura

Separar cada banco, primarios y extras, grupos de contraste, perfiles y
formas. Señalar también negaciones (incluida la corrección), citas y
menciones audibles, encendidos y gemelos sin contexto. Los estratos de
control no se suman a la grilla. Contar en cada par margen del objetivo
mayor, igual o menor que el del distractor, sin tolerancia ni desempate.

Comparar `turbo`, `margin`, `strict` y cada intersección lógica del
umbral con Turbo **sobre la misma señal**. Distinguir solo objetivo, ambos
lados, solo distractor y ninguno. Calcular sensibilidad y falsas alarmas
con todos los lados respectivos. Un par ganado pasa a solo objetivo y
uno perdido deja esa celda. Comparar cada umbral y su intersección contra
Turbo, y cada umbral contra su intersección. Contar además los objetivos
ganados y perdidos y los distractores añadidos y retirados por separado.

La señal de interés es una mejora de pares solo objetivo en primarios de
validación con embargo, sin perder objetivos ni añadir falsas alarmas
frente a Turbo. Informar ambos cortes aunque el resultado sea desfavorable.
El orden entre dos márgenes y el acierto sobre el entrenamiento no acreditan
esa mejora. Con contexto perdido dos ondas idénticas no permiten conocer
la intención. Las variantes de una voz están correlacionadas. El informe
es agregado, sin identificadores de ejemplos, frases, huellas ni vectores.
Este ensayo no transcribe, no concede permisos y no autoriza acciones.

## Cómo leer el informe

En `leave_one_template_out` y `all_fit` hay dos bancos, `fit` y
`validation`. En cada uno, `primary` y `extras` contienen `pairs`,
`ranking`, `methods` y `changes`. Los desgloses `by_group`, `by_form`,
`by_profile` y `controls` conservan estas mismas métricas para cada
categoría presente. Las claves de forma y grupo pertenecen al repertorio
fijo del banco. En `controls`, `negations` incluye la corrección final,
`quotes` incluye cita y mención audibles y `removed_quote` mantiene aparte
los gemelos sin contexto.

- `ranking.positive_higher` cuenta pares con margen mayor para el objetivo.
  Los otros resultados son `negative_higher` y `ties`.
- Dentro de `methods`, `margin_and_turbo` y `strict_and_turbo` representan
  las intersecciones. Para cada método, `target_only`, `both`,
  `control_only` y `neither` suman `pairs`. Tanto `sensitivity_pct` como
  `false_alarm_pct` usan ese denominador y se redondean a dos decimales.
- En `changes`, el primer término de cada clave se compara contra el
  segundo. `pairs_gained` y `pairs_lost` cuentan entradas y salidas de
  `target_only`. `target_gained` y `target_lost` cuentan cambios en el
  lado objetivo, y `contrast_added` y `contrast_removed` en el distractor.

Pruebas sin pesos ni audio desde la raíz del proyecto, con un hilo de BLAS.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_encoded_off_score.py
```
