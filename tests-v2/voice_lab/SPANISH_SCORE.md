# SC1-S · Comparación de la primera lectura y de todos los recortes

## Definiciones previas a la medición

Este análisis implementa el [prerregistro SC1](SPANISH_POSTERIOR.md).
`spanish_score.summarize(cases, observations)` procesa un banco sintético
completo de [SC1-I](SPANISH_INPUTS.md) por llamada. Conserva el orden del
manifiesto y exige una lista por onda, incluso vacía. Cada elemento tiene
exactamente `turbo`, `sherpa`, `greedy` (texto) y `mass` (las cinco
probabilidades de [SC1-A](SPANISH_LATTICE.md)). El ejecutor verifica las
huellas, límites, correspondencia de cada intervalo y repetición inversa.
Las observaciones carecen de marcas de posición para comprobarlas aquí.

### Métodos

- `turbo` es la referencia. `sherpa` y `greedy` son las lecturas voraces
  de Sherpa y ONNX directo. Se normalizan con `measure.words`, como en
  [SM1](SHERPA_MATRIX.md). Se cuenta el nombre literal en primera posición.
  Una propuesta requiere además un único verbo del léxico de SM1 para
  encender o apagar y ausencia de marcadores de negación en todo el texto.
- `ctc` usa el piso principal 0,01. Para el nombre exige que su masa llegue
  al piso y sea estrictamente mayor que tres veces la de competidores.
  Para una propuesta exige además el mismo piso de masa conjunta de
  nombre y verbo, y superar estrictamente el triple de la suma de la
  dirección contraria y la negación. El prefijo puede tener continuación
  desconocida. La red admite variantes fonéticas según SC1-A.
- `ctc_turbo` exige que ambos detecten el nombre y retiene una propuesta
  sólo si ambas direcciones inequívocas coinciden en ese mismo recorte.
  Esta intersección no puede recuperar una dirección que Turbo perdió.
- Los sufijos `_0.001`, `_0.1` y `_0.5` repiten ambos contrastes con
  los pisos de sensibilidad. Se publican todos, sin elegir tras medir.

### Salida agregada

`groups` cuenta ondas (`waves`), ondas con primer recorte (`observed`),
ondas sin él (`unpublished`) y recortes (`clips`). `requests` comprende
`switches` y `other_requests`. Sólo los cuatro pedidos de conmutar luz
o grupo tienen dirección de referencia. `off_here` y `off_escritorio`
dividen la etiqueta de apagar luz por la presencia de escritorio en la
referencia. `room_off` nombra el grupo con Cosmos. Los controles incluyen
subgrupos superpuestos de vocativo, cita, negación y falta de vocativo de
SM1. No se excluyen silencios ni segundos recortes de los controles.

`methods[método][grupo]` agrega indicadores binarios por primer recorte
(`first`), por onda con al menos una aparición (`any`) y por todos los
recortes (`clip_counts`). Los dos primeros tienen denominador `waves`.
`gained` y `lost` comparan el primer recorte por onda contra Turbo.
`added` y `removed` comparan cualquier aparición por onda. Las altas y
bajas se conservan por separado, aunque el total quede igual. Los recuentos
incluyen ceros. Un denominador nulo no permite calcular una tasa.

- `initial_nexa` indica el nombre según el método. `proposal` señala una
  dirección inequívoca. `named_direction` acierta la dirección de un
  pedido de conmutación. `opposite` propone la contraria.
- `exposed` detecta en un control una propuesta o varios verbos con nombre
  y sin negación, como en SM1. `extra_action` registra ese indicio en un
  pedido de otro tipo y también varios verbos de ese tipo en un pedido
  de conmutación. `multiple_proposals` cuenta ondas con propuestas en
  varios recortes, incluso de igual sentido.
- Sólo para texto, `exact_request` compara la frase completa normalizada.
  `lexical_opposite` recoge también el verbo contrario en un pedido de
  conmutación sin invocación válida o con negación. Se informa como
  diagnóstico léxico separado. Los indicadores de negación perdida o
  parcialmente omitida conservan la definición de SM1.

`wer` informa sólo para los tres textos sobre pedidos. Se cuenta la
distancia de edición del primer recorte frente a las palabras de referencia.
La versión condicional incluye todo primer recorte, aunque devuelva texto
vacío. La versión sobre todos los pedidos incluye cada palabra de una onda
sin recorte como omisión. Un denominador vacío da un porcentaje nulo.

`parity` compara Sherpa y ONNX directo en todos los recortes. Se distinguen
diferencias crudas, normalizadas, de nombre, de dirección léxica y de
propuesta. Si hay una sola diferencia cruda o faltan todas las lecturas,
`attribution_blocked` impide aislar el efecto de sumar caminos CTC.

`blockers` lista por candidato las pérdidas de acierto de primera dirección,
la falta de ganancia en apagados locales cuando los hay y los riesgos
absolutos de exposición en controles, señal de acción extra, varias
propuestas por onda o inversión de un pedido en cualquier recorte.
Los riesgos heredados también cuentan. El ejecutor debe reunir los tres
bancos y comprobar la repetición. Estos indicadores no determinan intención,
destino, permiso ni ejecución real. El análisis no devuelve textos ni IDs.
