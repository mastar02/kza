# Verificación fonética de verbos de iluminación

Protocolo experimental v1 fijado antes de ejecutar IPA. Solo se usan datos
sintéticos locales. El informe nunca autoriza acciones ni promueve modelos.

## Hipótesis y criterio congelado

Medir si la evidencia CTC distingue *prender*, *encender* y *apagar* incluso
cuando Turbo omite o invierte el verbo. Separar la presencia de una palabra
de la hipótesis de un mandato. Se cuentan los WAV completos y, aparte,
todos los recortes nativos sobre los mismos WAV.

| Banco | WAV | Prender o encender | Apagar | Resto |
| --- | ---: | ---: | ---: | ---: |
| tune | 348 | 30 | 24 | 294 |
| guard | 576 | 0 | 0 | 576 |
| holdout | 280 | 32 | 24 | 224 |

Las cifras proceden de expandir las grillas de `corpus.py`. Solo se toman
como mandatos objetivo `on`, `room_on`, `off` y `room_off`. Una orden del
aire, un cambio de color o una pregunta quedan fuera aunque nombren un
verbo. En los 528 controles de nombre se mide el cuerpo conservado y se
separan nombre correcto, competidor, cita y negación según el corte.
Nunca se usan como mandatos de referencia ni para ajustar.

1. Cada verificador recibe únicamente PCM mono S16 a 16 kHz. Para cada
   familia se suma la probabilidad de todos los caminos CTC cuyo colapso
   contiene algún patrón contiguo de esa familia. Un camino aporta una sola
   vez por familia. Primero se colapsan repeticiones y luego los blancos.
   Se conserva la masa de los 392 símbolos, sin renormalizar el léxico.
   Las familias se pueden solapar y sus probabilidades no se suman.
2. Se informa una familia si el máximo alcanza el corte y supera en más
   de cuatro veces al segundo. De lo contrario hay abstención. La vista
   conservadora además exige nombre inicial con `ctc_crops.Rule(0.025, 6, 1)`
   y se abstiene ante evidencia ≥ 0,025 de la polaridad opuesta, de /no/
   o de un patrón rival de consulta, duda, cita o corrección.
3. Probar cortes 0,001, 0,005, 0,025, 0,10, 0,25, 0,50 y 0,75 **solo
   en los WAV completos de tune**. Para seleccionar se exige en la vista
   conservadora al menos un acierto por familia, cero inversiones y cero
   atribuciones al resto. Maximizar el menor recuerdo de las dos polaridades,
   luego los aciertos de polaridad y por último el corte. Si no hay candidato,
   se declara ajuste fallido y se informa el corte fijo 0,025 solo como
   diagnóstico. Congelar antes de evaluar recortes, guard, holdout y
   controles. No retocar tras la evaluación.
4. Medir matrices de familia y polaridad, aciertos, inversiones, abstenciones
   y atribuciones fuera del objetivo. Separar /no/ de sus contextos parciales
   o ausentes. El contraste con Turbo usa exclusivamente `reads[0]` en cada
   recorte nativo, con la polaridad léxica de `rate_views`. Distinguir
   coincidencias explícitas, oposiciones y omisiones. Las pérdidas de captura
   se cuentan por WAV aparte de los resultados por recorte. La etiqueta de un
   WAV puede no representar el contenido de cada uno de sus fragmentos.
5. No hay evidencia de generalización si se pierde una familia, hay alguna
   inversión o se atribuye un mandato conservador fuera del objetivo en los
   WAV guard o holdout. Mostrar igualmente todos los resultados. Las frases
   con origen eliminado pueden ser idénticas a un pedido en los bytes
   disponibles. Ninguna métrica sustituye la procedencia del inicio.

## Límites

La IPA carece de separador de palabras. La /a/ de Nexa y la inicial de
*aprendé* o *apagá* pueden fundirse. /no/ puede ser parte de otra palabra
y no cubre toda negación. Las preguntas sin marcador léxico, citas y
correcciones pueden sonar como un mandato. Una palabra como *apagada*
incluye fonemas de *apagá*. Tampoco se infiere destino, autorizaciones ni
quién habla. Las reservas sintéticas y las voces reutilizadas de tune en
los controles no estiman tasas del hogar. No se consulta el banco blind.

## Ejecución local

Usar un checkout limpio, Python con NumPy y ONNX Runtime, y las entradas
externas de [CTC_CROPS.md](CTC_CROPS.md). En `$ASSETS/ipa` se validan las
mismas huellas SHA-256. No se carga Turbo ni se descarga ningún archivo.

| Archivo | SHA-256 |
| --- | --- |
| model_quantized.onnx | `4a37c09cf848075f9d35e7b9e28418615a1514066009000b5bca9e338313c7bf` |
| vocab.json | `d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0` |

Usar tres corridas nativas v2 de la misma versión, pesos, captura y receta
Turbo FP16, haz 5, sin pistas ni VAD. Se comprueba la relectura de 320 ms
del contrato y se ignora su texto. Fijar previamente los tres SHA-256 de
`run.json` y el de `manifest.json` de los controles. Elegir una salida nueva
fuera de Git y de las entradas. La opción de hilos de CPU admite 1, 2 o 4.

```sh
python tests-v2/voice_lab/verb_ctc.py "$L" "$ASSETS" "$D/verb-ipa" \
  --tune "$TUNE/run.json" "$TUNE_SHA" \
  --guard "$GUARD/run.json" "$GUARD_SHA" \
  --holdout "$HOLDOUT/run.json" "$HOLDOUT_SHA" \
  --controls "$CONTROLS" "$CONTROLS_SHA" --threads 2
```

La única salida es `run.json`. Revisar `status`, `fit.selected`, `cutoff`
y `blocked` antes de interpretar las cifras. El bloqueo se refiere al
criterio experimental sobre WAV íntegros del punto 5. No incorpora el
impacto de recortes ni habilita uso en casa. El código de salida 0 significa
que la medición terminó, incluso si se bloqueó la hipótesis. Un error de
integridad devuelve 2 y descarta los resultados.

- `reports.full_*` cubre la grilla completa. `native_*` distingue
  `unpublished_wav`, `all_clips`, `first_clip` y `marked_cut`. El corte
  anotado solo define un subgrupo. Los tiempos p50, p95 y p99 en ms
  incluyen IPA y los verificadores sobre cada entrada ya leída.
- `lexical` y `conservative` muestran `family_matrix` (familia literal del
  texto de referencia → familia estimada), `polarity_matrix` (objetivo →
  dirección), `exact_target` y `outcomes`. Los controles de nombre quedan
  como `probe`. Las tablas son dispersas y omiten conteos nulos.
- `turbo_to_ipa` distingue `both` y `none` de Turbo. En
  `by_target_turbo_to_ipa`, por ejemplo, `off/on->off` cuenta ocasiones en
  que Turbo dio el contrario e IPA coincidió con la referencia.
  `no_by_reference_turbo_to_ipa` sigue el mismo orden con 1 para presencia
  y 0 para ausencia. `no_evidence` separa prefijos parciales o eliminados.
  El par con Turbo solo existe en recortes que tienen lectura nativa.
- Cada bloque conserva la huella de la secuencia PCM. El informe incluye
  las versiones, huellas de entradas, artefactos y fuentes. No se guardan
  audios, transcripciones, puntajes individuales ni decisiones de casa.
