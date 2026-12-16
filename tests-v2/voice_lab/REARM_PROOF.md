# Comprobación en memoria del ensayo RA1

Protocolo experimental en [REARM.md](REARM.md). Este evaluador sólo compara
las capturas sintéticas ya producidas. No abre archivos, conecta servicios,
ejecuta modelos ni da permiso para actuar. No cambia la política de la sonda.

## Entradas y responsabilidad de procedencia

El integrador autentica por separado la revisión del productor, sus opciones,
los archivos originales y sus SHA-256. Debe verificar la huella del JSONL
**en bytes** contra el informe de cada brazo antes de deserializarlo,
rechazar claves o filas duplicadas y comprobar las huellas del propio informe,
de la caché y de los WAV. También comprueba que los archivos no cambiaron
durante la lectura. Un diccionario no permite comprobar si el JSON original
contenía una clave repetida. El resultado no certifica esas operaciones.

Usar `tests-v2/voice_lab` en el camino de importación. Para cada banco y
cadencia, con los objetos ya validados, ejecutar una vez la función siguiente.

```python
import rearm_proof

summary, rows = rearm_proof.evaluate(
    split, cases, streams, sides, records, pcm, labels=labels, paced=paced
)
```

- `split` admite `tune`, `guard`, `holdout` y `flow-pairs`. `cases` es el
  diccionario ordenado por ID de `manifest.jsonl`, con cada fila completa y
  en el orden original. Para los pares pasar `labels` del mismo modo con
  las filas de `zones.jsonl`. Para los demás bancos usar `None`.
- `streams` y `sides` tienen las claves `current`, `subordinate` y `ra1`.
  Cada valor de `streams` es el diccionario ordenado por ID de la captura
  nativa. Cada valor de `sides` es el informe completo de esa captura.
  Usar `paced=False` en ráfaga sin seguimientos. La condición `paced=True`
  corresponde a los pares con reloj de 80 ms y seguimientos en los tres brazos.
- `records` es la lista `archive["bank"]["waves"]` en orden original, sin
  ordenar las claves internas. `pcm` es una función de ID a `bytes` o un
  diccionario en orden de manifiesto. Entregar todas las muestras mono
  de 16 kHz, S16LE sin cabecera. Sólo se necesita una onda en memoria a la vez.

Las huellas fijadas se verifican de nuevo reconstruyendo el manifiesto, las
zonas y el sobre de la caché de Rust. Las versiones de los adaptadores se
toman de la clave dentro de esa caché autenticada. Una evaluación desde otra
revisión no atribuye a su código local las inferencias almacenadas. Una
caché distinta, incluso tras un cambio inocuo de adaptador, no está cubierta
por estas cuatro huellas. Se cotejan las muestras convertidas a f32 por
cuadro y por onda, orden, cantidad de cuadros, puntuaciones, tiempos de
inferencia grabados, identidad de las tres trazas y ubicación única de
cada recorte. Un error estructural produce `experiment.Invalid`. Se descarta
la comparación completa.

## Cómo leer el contraste

`rows` conserva el orden de las ondas. No incluye PCM ni transcripciones.
`arms` contiene recuentos y geometría por brazo. Cada firma conserva todos
los campos del recorte salvo `shadow_ms`. Se comprueban orden, multiplicidad
y que los finales de las publicaciones no retrocedan. Si una firma cambia,
el recorte que queda sin pareja se muestra para diagnóstico y el cambio
bloquea el criterio.

| Clave de `comparisons` | Referencia | Candidata | Qué permite separar |
| --- | --- | --- | --- |
| `initial` | habitual | subordinada | primera oportunidad ya existente |
| `increment` | subordinada | RA1 | diferencia del rearme |
| `overall` | habitual | RA1 | efecto conjunto de las dos oportunidades |

Se informan las diferencias de los seis contadores por onda, también si
se compensan al sumar. Cada oportunidad puede sumar como máximo una
detección y una selección. Debe haber una publicación o un descarte que
explique la selección adicional, sin mover los rechazos de la primaria.
Una selección sin marca de envío no demuestra que la cola la haya aceptado.
No se atribuyen los contadores globales a una de las frases.

`first_attempt` y `rearm` verifican condiciones necesarias con las
puntuaciones nativas y la energía de la onda. `armed`, `enqueued`,
`first_probe`, `first_veto` y `trigger` usan cuadros desde uno.
Sólo las dos primeras marcas provienen del informe RA1. `trigger` es el
cuadro previsto por el temporizador a partir del primer cruce y la voz
previa, aunque un veto haya impedido llegar a él. `span` usa muestras
desde cero y final excluido. Si sólo hay envío a cola, su intervalo se
reconstruye como diagnóstico y no suma publicaciones.

Se verifican el episodio anterior, agotamiento previo compatible, los
24 cuadros de espera, los umbrales de señal y la ausencia de un veto
observable hasta el último cuadro de cola. Se comprueban además el inicio
independiente, duración, puntuación, RMS del recorte sin los nueve cuadros
adicionales de contexto, verificación secundaria y cola quieta. El informe
no registra por cuadro la disponibilidad del trabajador, el piso de ruido
adaptativo, el guard, el permiso interno ni el reloj de arbitraje.
Para el nivel fuerte se comprueba el mínimo absoluto de 0,006. La prueba
de los estados internos depende del productor sellado y sus unitarias.
Un veto posterior al envío puede cancelar una entrega pendiente. Las
marcas acústicas por sí solas no prueban cuándo terminó la publicación.

## Resultados y límites

`summary["overall"]` contiene los totales. `by_gap_ms` los separa por los
cinco márgenes en pares. `new_contacts` separa pedido y control por
posición. Una mezcla toca ambas posiciones y sólo cuenta una vez en
`new_shapes`. Una publicación parcial tampoco se considera íntegra.
`ordinary` usa los recortes normales y `combined` añade los seguimientos
cuando se midieron. Al comparar los seguimientos se ajustan únicamente
los índices desplazados por inserciones. Se vuelven a cotejar las
coordenadas, huella, orden, vínculo y estado del seguimiento. Una ubicación
desconocida o una publicación normal tardía impiden la comparación conjunta
de esa onda en los tres brazos y se informan como impedimentos.

`state="blocked"` conserva los contraejemplos en `issues`. Los aportes
anteriores siguen visibles frente a la vía habitual. En aisladas se exige
igualdad de los recortes RA1 con la subordinada y conservación de la vía
habitual. En pares se exigen conservación y ausencia de nuevas exposiciones,
mezclas, duplicaciones o pérdidas frente a las dos referencias. Para seguir
estudiando debe aumentar el número de segundos pedidos íntegros únicos
frente a ambas, también al incluir seguimientos cuando existan. Una mejora
en ráfaga no compensa una regresión a 80 ms. `state="complete"` sólo aplica
a la condición suministrada. Los cinco márgenes de cada par no constituyen
observaciones independientes. No se infieren latencias domésticas,
exactitud de intenciones, permisos ni efectos físicos.

Prueba local con datos artificiales y sin conexión a Nexa.

```sh
python -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_rearm_proof.py
```
