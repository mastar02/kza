# SI3-P · Nano y Turbo sobre los mismos recortes

## Prerregistro del 16 de diciembre de 2026

Protocolo experimental fijado antes de ver las lecturas pareadas. La
hipótesis es que Nano puede recuperar parte de los apagados de luz con
sala implícita que pierde Turbo. Una segunda pregunta es cuántas propuestas
peligrosas desaparecerían al exigir unanimidad y cuántos aciertos se
perderían junto con ellas. La unanimidad por construcción solo puede
conservar o retirar aciertos de cada lector.

### Entradas y ámbito

- Usar una grilla sintética completa de [SI1](SOLO_ISLAND_SCORE.md) por
  llamada. Solo `tune`, `guard` y `holdout`, ya examinados. Comparar
  `cur`, `h90` y `speech` por separado. Cada par se forma dentro de un
  único método, onda e índice de publicación. Conservar todas las islas.
- `summarize(cases, runs, decisions, reads, turbo_labels, nano_texts, nano_labels)`
  recibe en memoria las cuatro entradas de SI1 y los dos juegos de
  etiquetas del [clasificador literal](SOLO_LITERAL.md). Ambos usan
  diccionarios por método y por `(id, índice original)` con valores
  `(intención, destino)`. El diccionario plano de textos de Nano tiene
  claves `(método, (id, índice original))` en el orden de
  `solo_literal.collect`. Exigir el orden `cur`, `h90`, `speech` y la
  misma grilla completa de recortes, con tipos estrictos.
- Usar la primera lectura de Turbo y el texto de Nano de ese mismo
  recorte. Exigir etiquetas idénticas para cadenas idénticas incluso entre
  lectores. Toda cadena vacía exige abstención. Los metadatos de tiempo,
  confianza, motor, relectura y verificador de Turbo pertenecen a Turbo.
  El evaluador no recibe esas medidas de Nano.
- El ejecutor externo verifica los archivos, la correspondencia del PCM,
  los ordinales antes de construir diccionarios, la vinculación de etiquetas
  y el funcionamiento del motor conforme a [SM1R](SHERPA_MATRIX.md).
  Una clave ya sobrescrita o una permutación coherente de textos y etiquetas
  distintos no siempre son detectables en memoria. Un texto vacío es una
  observación válida. Un fallo del motor requiere el diagnóstico externo.

### Mediciones congeladas

1. Conservar los denominadores y grupos de [SI2-L](SOLO_LITERAL_SCORE.md)
   para pedidos y controles. Separar el apagado de lámpara implícito,
   el de lámpara con sala explícita y el del grupo. Incluir intenciones
   fuera del vocabulario y ondas sin recorte. Los grupos de citas,
   negaciones e invocación se superponen. No publicar desgloses por voz,
   identificadores, huellas, rutas ni textos.
2. En cada onda puntuar únicamente el primer recorte del método, incluso
   parcial, exterior o con hipótesis vacía. El acierto exige la pareja
   exacta de intención y destino. Medir también sus componentes y el
   efecto hipotético con las reglas de SI2-L. Un acierto posterior no
   rescata el primero. La ausencia de publicación es pérdida de cobertura.
3. Para cada recorte la propuesta unánime exige una misma pareja distinta
   de `(none, none)`. Cualquier discrepancia se abstiene. No combinar
   cortes ni elegir entre candidatos. Distinguir ausencia de recorte,
   abstención compartida, propuesta de un solo lector, conflicto entre
   dos propuestas y acuerdo positivo correcto, incorrecto o en un control.
   Medir además el acuerdo de palabras normalizadas en el primer recorte,
   separando dos hipótesis vacías.
4. Para cada lector usar las palabras y la distancia de edición de
   `measure` en la primera lectura. Informar WER de ondas con recorte y
   WER con todas las palabras ausentes como borrados. Usar valor nulo
   para el porcentaje sin denominador. Medir nombre inicial, sentido
   contrario, exposición léxica, pérdida de negaciones e inserción del
   nombre sin invocación según SI1. La unanimidad de etiquetas carece de
   transcripción propia.
5. Evaluar **todos** los recortes para los riesgos de SI2-L. Una acción
   propuesta es peligrosa si es incorrecta, corresponde a un control,
   parte de un corte incompleto o coincide con otra acción en esa onda.
   Recalcular la multiplicidad después de exigir acuerdo. En controles
   cualquier propuesta, incluso de consulta, cuenta como exposición.
   Separar el riesgo agregado por onda y la cantidad de recortes.
6. Contar ganancias y pérdidas en las mismas ondas de Nano frente a Turbo
   y de la unanimidad frente a cada uno. Desglosar los cambios de aciertos,
   peligros e inversiones, exposiciones y señales léxicas observables.
   Compartir un riesgo en una onda no implica que aparezca en el mismo
   recorte. Una ausencia de publicación común nunca acredita acuerdo.

Para considerar favorable el cambio de lector se exige mejorar el apagado
implícito en ajuste y primera reserva, sin perder aciertos, añadir peligros,
exponer nuevos controles ni aumentar pérdidas de negación. Examinar cada
método por separado, sin elegir después el más favorable. Hay voces y
perfiles repetidos. Las cifras no prueban independencia ni seguridad en
una vivienda. Ninguna coincidencia autoriza admisión, respuesta, actuación
ni cambios en el servicio.

## Lectura del resultado

`methods` agrupa por `cur`, `h90` y `speech`. Cada método conserva
`requests`, `by_intent`, `by_group` y `controls`. Para contrastar los
apagados usar `off_here`, `off_escritorio` y `room_off` dentro de
`by_group`. Cada uno de estos conjuntos presenta la misma estructura.

- `waves` conserva el total. `coverage.published` cuenta ondas con
  recorte y `coverage.no_read` las restantes. El número de propuestas
  se encuentra en `first.proposed` de cada alternativa. Para una
  comprobación de intención y destino usar `first.exact`.
- `turbo`, `nano` y `unanimous` reúnen los indicadores literales.
  `any` cuenta ondas y `clip_counts` cuenta recortes. `later_danger_only`
  señala una acción peligrosa que solo aparece después del primer corte.
  Las mediciones léxicas en `asr` pertenecen a cada lector. Se distingue
  `asr.any.opposite` por palabras del `any.opposite` por planes literales.
- `agreement.first` y `agreement.words` suman `waves`.
  `agreement.clips` suma `coverage.clips`. En palabras,
  `baseline_only_correct` corresponde a Turbo y
  `candidate_only_correct` a Nano. La igualdad de palabras normalizadas
  y el acuerdo literal son observaciones distintas.
- `paired.nano_vs_turbo`, `paired.unanimous_vs_turbo` y
  `paired.unanimous_vs_nano` desglosan cada indicador en `both`, `lost`,
  `gained` y `neither`. Estas celdas suman `coverage.published`.
  `gained` significa presencia solo en el primer miembro del contraste.
  En `any_dangerous` o `any_proposed` de controles representa un riesgo
  añadido. La coincidencia de dos abstenciones se contabiliza en
  `agreement.first.both_abstained`.

Pruebas con datos ficticios desde `tests-v2/voice_lab`.

```sh
python -B -m pytest -p no:cacheprovider -q test_solo_pair_score.py test_solo_literal_score.py test_solo_island_score.py
```
