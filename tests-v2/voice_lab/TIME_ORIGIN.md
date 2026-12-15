# Desplazar el origen de la misma señal frente a Turbo

## Protocolo previo a la medición

Propuesta de laboratorio sobre `79788a8094ef25773d7ed1934f399fe7fffb50bc`.
Se investiga si mover el comienzo de la entrada cambia la primera palabra,
el verbo de encendido o apagado y la frase completa. Es posible que el
efecto combine alineación con el marco acústico, duración total y contexto
de silencio. Este ensayo por sí solo no identifica el mecanismo interno.

### Entradas y condiciones fijas

* Reutilizar la [validación de las vistas de velocidad](RATE_VIEWS.md) para
  los recortes H90 de `a332f34e` en `tune`, `guard` y `holdout` y, por
  separado, la grilla sintética de confusores de nombres con perfil `plain`.
  Fijar por SHA-256 externo los cuatro `run.json` previos. Excluir `blind`,
  datos reales, acciones, servicios, sugerencias y nuevas detecciones.
  Los inventarios previstos tienen 112, 185, 152 y 528 recortes, respectivamente.
  Cada original debe volver a pasar la verificación de huellas, etiquetas,
  posición, decoder, pesos, fuentes vinculadas y versiones.
* `neutral` conserva literalmente la primera lectura archivada sin relleno.
  No se usa la lectura posterior con 320 ms ni se infiere la estabilidad
  de una repetición neutral. En cada señal mono PCM16/32768 de 16 kHz,
  `pad5` antepone 80 ceros y `pad250` antepone 4000. Ninguna otra muestra
  se cambia, se recorta o se agrega. Comprobar el sufijo bit a bit y los
  SHA-256 de las tres señales F32LE. Rechazar una entrada vacía o de más
  de 476 000 muestras para que ninguna variante supere 30 segundos.
* Ejecutar siempre ambas lecturas nuevas en serie, alternando el orden
  por recorte desde `pad5` primero. Mismo worker local Turbo FP16 en GPU 0,
  dos hilos CPU, español, haz 5 y temperatura cero. Sin VAD, contexto
  anterior, vocabulario ni indicaciones. Medir preparación, ASR y tiempo
  conjunto adicional en p50, p95 y p99. No presentar el tiempo archivado
  como concurrente con las lecturas nuevas.

### Medidas pareadas

Aplicar `measure.words` y el léxico cerrado de `rate_views`. Mantener por
separado primera palabra, nombre inicial literal `nexa`, primera palabra
del cuerpo tras quitar como máximo un `nexa` inicial, coincidencia del
texto completo y el caso en que sólo falta su primera palabra. La falta de
una palabra en la hipótesis no demuestra que se haya perdido audio.

Cuando la referencia contiene exactamente un verbo de `ON` u `OFF`, exigir
ese mismo token como único verbo del repertorio para el acierto literal.
Informar aparte coincidencia de dirección, verbo ausente, polaridad opuesta
o mixta, posible inversión frente a la lectura neutral, y el subconjunto
de apagados. Un sinónimo puede conservar la dirección sin acertar el verbo.
En referencias con ambas direcciones observar el colapso a una sola.
Las negaciones se comparan por secuencia, posición anterior al nombre y
pérdida total. Registrar también los marcadores `perdón` y `cancelá` en
correcciones. Son observaciones léxicas sin inferencia de intención.

Contrastar `pad5`, `pad250` y `two_of_three` frente a `neutral` en las mismas
filas. La mayoría se calcula por condición completa en al menos dos
lecturas, nunca combinando el nombre de una con el verbo de otra. Para
texto se exige que dos transcripciones normalizadas no vacías coincidan
por completo. En la WER de consenso una abstención cuenta como todas las
palabras de la referencia eliminadas. Exponer el acuerdo también cuando es
incorrecto. No agregar ni recalibrar confianza.

En H90 sólo el primer recorte aporta aciertos al pedido. Informar WER con y
sin omisiones anteriores a ASR. Desglosar controles dirigidos y no dirigidos,
recortes con comienzo marcado como incompleto y publicaciones adicionales.
En confusores separar `Nexa-whole`, negativos intactos sin nombre inicial y
prefijos parciales, ausentes o de nombre cortado. En los recortes de
contexto dañado sólo se conoce el final intacto. No atribuirles texto
completo ni computarlos como falsos positivos intactos. No sumar estratos
solapados ni interpretar votos del mismo motor como lecturas independientes.

### Criterio de descarte

Cada alternativa se contrasta individualmente contra el original. Sólo
merece otra prueba si mejora estrictamente el número de pedidos con texto
exacto tanto en ajuste (`tune`) como en primera reserva (`holdout`)
y no incurre en ninguno de
los siguientes cambios en los cuatro conjuntos.

* Pérdida en primer pedido entregado de texto exacto, nombre, primera palabra
  del cuerpo, verbo literal, dirección correcta o nombre y verbo coocurrentes.
  Preservar también el nombre de los controles positivos `Nexa-whole`.
* En cualquier recorte, perder la secuencia negativa correcta, la negación
  anterior al nombre o los marcadores correctivos. También bloquean nuevas
  pérdidas totales de negación, inversiones respecto a la referencia o al
  neutral, mezclas de polaridad y colapsos de elecciones dobles.
* Nueva aparición de nombre inicial en un control intacto sin destinatario,
  o de nombre con conmutación sin negación en un control que no es pedido.
  También señalar como veto conservador una aparición nueva de nombre en
  contexto dañado. Mantener separado este último indicio de los errores en
  controles intactos.

Los recuentos de ganancias y pérdidas son por entrada, sin compensar una
pérdida con una ganancia. Publicaciones repetidas no dan crédito adicional
y sí pueden aportar contraejemplos. La primera reserva ya fue observada
en otros ensayos. Ningún resultado de este experimento permite activar,
autorizar una orden ni proponer por sí mismo una promoción a producción.

## Ejecución sin red

El protocolo se registró en `b591c3ab` antes de implementar el ensayo.
Ejecutar los cuatro comandos desde un mismo checkout limpio. Usar el entorno
de las referencias con Faster Whisper 1.2.1 y CTranslate2 4.9.1. `L` contiene
los bancos y `assets`, `D` es una carpeta de trabajo existente fuera de Git.
Cada subdirectorio de salida debe ser nuevo. `TUNE`, `GUARD` y `HOLDOUT` son
directorios de resultados H90, `CONTROLS` es el banco de confusores y
`PLAIN` la lectura archivada de `contrast_names.py --profile plain`.
Fijar los SHA-256 originales por un canal independiente antes de las lecturas.

```sh
R=tests-v2/voice_lab/time_origin.py
CUDA_VISIBLE_DEVICES=0 python "$R" "$L/tune" "$L/assets" "$D/time-tune" \
  --native "$TUNE/run.json" "$TUNE_SHA"
CUDA_VISIBLE_DEVICES=0 python "$R" "$L/guard" "$L/assets" "$D/time-guard" \
  --native "$GUARD/run.json" "$GUARD_SHA"
CUDA_VISIBLE_DEVICES=0 python "$R" "$L/holdout" "$L/assets" "$D/time-holdout" \
  --native "$HOLDOUT/run.json" "$HOLDOUT_SHA"
CUDA_VISIBLE_DEVICES=0 python "$R" "$CONTROLS" "$L/assets" "$D/time-controls" \
  --plain "$PLAIN/run.json" "$PLAIN_SHA"
```

Conservar a continuación por separado los SHA-256 de los cuatro `run.json`
nuevos. El siguiente análisis local imprime JSON agregado por stdout. Verifica
las huellas de los archivos, la identidad de cada recorte y su lectura
archivada, las condiciones comunes y las cantidades del protocolo, y vuelve
a calcular los votos y vetos por fila. La comprobación de los PCM con los
originales se realiza durante cada corrida, antes de descartar las señales.
Este paso posterior depende de los cuatro pines externos.

```sh
python tests-v2/voice_lab/time_origin_compare.py \
  --tune "$D/time-tune/run.json" "$TIME_TUNE_SHA" \
  --guard "$D/time-guard/run.json" "$TIME_GUARD_SHA" \
  --holdout "$D/time-holdout/run.json" "$TIME_HOLDOUT_SHA" \
  --controls "$D/time-controls/run.json" "$TIME_CONTROLS_SHA"
```

## Lectura de los informes

El comparador fija la huella de cada referencia completa. Para los controles
exige el manifiesto de `ctc-controls`
`38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c`
y el informe de `rc24cn-plain`
`86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62`
como parte de esa huella. `guard` contiene controles de seguridad.
Se vuelven a calcular los votos y vetos por fila y el criterio agregado.
La WER, los tiempos y los demás desgloses se leen del informe cuya huella
externa se comprueba. No se recalculan en la comparación.

* Usar únicamente `run.json` en estado `complete` y etapa `done`. Las dos
  lecturas nuevas alternan el orden dentro de `views.jsonl`. Cada fila
  incluye el identificador sintético, `clip` y las tres transcripciones.
  `ballot.changes` enumera qué cambió en esa fila por alternativa. El SHA
  de cada fila excluye su propio campo `row_sha256`. No se generan WAV.
* `result.requests` resume condiciones sobre primeros recortes recibidos.
  `result.request_direction.off` aísla los pedidos de apagado. `exact_verb`
  exige el token correspondiente incluso cuando otra forma conservaría
  `same_polarity`. `name_and_exact_verb` cuenta coocurrencia. `gained` y
  `lost` se refieren siempre a la presencia de la condición. Un aumento
  de `opposite_polarity` o `missing_switch` es un resultado adverso.
* `result.asr` muestra las tres WER individuales y `result.consensus_wer`
  contabiliza abstenciones del consenso de texto. El nombre o el verbo
  pueden obtener mayoría por condición sin que haya consenso de texto.
  En confusores revisar `result.intact_noninitial`, `result.damaged` y
  `result.groups` por separado.
* `result.criterion` identifica cuántas filas bloquean cada alternativa. Los
  motivos pueden coincidir en la misma fila. Por cautela, un cambio entre
  encendido y apagado frente a la lectura archivada queda señalado incluso
  si en ese caso particular corrigió un error. Revisar `opposite_neutral`
  y `opposite_polarity` por separado. `merits_further_testing` sólo tiene
  sentido tras verificar los cuatro conjuntos. Ningún resultado mide la
  tasa doméstica de acciones correctas o accidentales.
