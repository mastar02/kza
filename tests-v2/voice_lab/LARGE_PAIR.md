# Large v3 frente a Turbo y el verificador de H90

## Prerregistro del contraste

La pregunta es si una única lectura neutra de Whisper Large v3 recupera
pedidos enteros de apagado perdidos por Turbo, y cuántas de esas lecturas
ya tienen corroboración literal de Parakeet. El estudio es exploratorio.
Ya conocemos los resultados agregados anteriores y el techo de invertir
el desacuerdo de Turbo y Parakeet. En ajuste, ningún apagado adicional
tenía ya la transcripción exacta de Parakeet según `measure.words`. En la
primera reserva había uno. Cambiar el primario por sí solo podría mejorar
la lectura en otros casos y seguir dejando ese límite en los disparos
secundarios. No usar estas dos redes Whisper como votos independientes.

### Entradas y lecturas

- Los mismos 977 recortes sintéticos de [PHASE_REPEAT](PHASE_REPEAT.md)
  en orden de inventario. Fijar los cuatro índices de
  `phase_repeat_inputs.PINS` y el informe de rc30p01 con SHA-256
  `9d524029343c9251f93cb36ec1c5757c8121921af0b0976cf5c52a850a625304`.
  Comprobar las tres lecturas neutrales de Turbo, archivo, A y B.
  Exigir las mismas palabras y puntuaciones. Conservar como base el
  archivo completo, con su tiempo histórico. Excluir el banco ciego.
- Ajuste 112, guarda 185 y primera reserva 152 usan H90, incluidos
  recortes adicionales. Conservar el tipo del disparo (1 o 5), corte
  previo, marca de competencia y lectura original de Parakeet por
  identidad de fila. Si el verificador está vacío no hay acuerdo.
  Los 528 controles de nombres y contexto carecen de verificador.
  Declararlos sin medición de acuerdo y comparar solo las dos lecturas
  Whisper. No sintetizar verificaciones ni asignarles ceros.
- Misma señal mono de 16 kHz en coma flotante con digest idéntico.
  Una lectura por recorte con `recognize.load_whisper` y el agregador
  del worker. Copiar la configuración neutra de Turbo cambiando solo
  motor a `large` y precisión a `int8_float16`. GPU 0, español, haz 5,
  dos hilos de CPU, sin VAD adicional, relleno, texto previo, pistas ni
  vocabulario de la casa. CTranslate2 4.9.1, faster-whisper 1.2.1 y
  los cinco archivos Large de `signal_rpc.LARGE` con huella agregada
  `db12093975db062581a0d41acf8862175cf00b4835cd3aff13db4bc81345e6f0`.
  Dos calentamientos de silencio de 1 y 3 segundos fuera del cómputo.
  Registrar tiempos de carga, p50, p95 y p99, CPU, RSS y observación
  de memoria de GPU si se dispone. Los tiempos de Turbo proceden de
  otra corrida. No inferir un efecto causal de su diferencia.
- Nada de seleccionar la lectura que parezca una orden. Conservar las
  puntuaciones originales sin mezclarlas ni tratarlas como calibradas.
  Sin ajustes de umbral, clasificación de intención, llamadas a servicios,
  ejecución o cambios de producción. El segundo lector comprueba los
  insumos y el informe fijado y recalcula resultados en CPU a partir de las
  lecturas conservadas. No pretende reproducir los logits ni los tiempos.

### Métricas pareadas y criterio previo

- Puntuar texto con `measure.words`. Medir WER y exactitud del primer
  recorte, con y sin omisiones del detector, y recordar las no entregas
  por tipo de pedido. Incluir adquisiciones y pérdidas brutas, unión de
  aciertos como techo sin selector, por pedido y por tipo de disparo.
  Separar apagados (`off` y `room_off`), también por tipo. Mantener
  los recortes adicionales para exposiciones, sin sumarlos como aciertos.
- Para el acuerdo con Parakeet usar `third_vote_report.words`, que
  conserva dígitos y guiones bajos como `nexa_nlu`. Exigir igualdad
  completa y no vacía. Distinguir acuerdo, texto exacto con acuerdo,
  texto exacto recuperado que además tiene acuerdo, pérdida de ese
  respaldo y acuerdo con texto incorrecto. Separar también coincidencias
  después de normalizar porcentajes con `measure.words` como diagnóstico.
  El acuerdo literal mide solo una de las condiciones de
  `crates/nexa-brain/src/pipeline/dispatch.rs`. No acredita confianza,
  permisos, enrutamiento ni ejecución.
- Reutilizar los contrastes y vetos de [WORD_GAP](WORD_GAP.md) entre
  Turbo y Large, incluidos cambios de nombre, verbo literal, objeto,
  polaridad opuesta o mixta, negación, corrección, riesgo léxico y
  errores por pedido. Registrar pérdida de indicios observados de cita
  y de contexto inicial antes del nombre. Desglosar controles por
  rival o familia de contexto, vista, indicios de cita, negación,
  prefijo dañado y nombre intacto. No asignar una transcripción completa
  a controles dañados. En controles y recortes extra, registrar también
  nuevas coincidencias con Parakeet que empiecen con el nombre y tengan
  un verbo de riesgo sin negación.
- Solo merece ampliación como primario si **en ambos** bancos de
  pedidos suben los aciertos completos totales y de apagado, sin
  empeorar WER ni perder aciertos corroborados. Exigir además cero
  vetos o nuevas exposiciones en los cuatro bancos, incluida pérdida
  de indicios de cita o contexto en controles, y ningún nuevo acuerdo
  erróneo con Parakeet en pedidos. Para justificar la vía corroborada
  exigir además recuperación de apagados completos con acuerdo en
  ambos bancos. Contabilizar por separado el beneficio textual si
  falla esta última condición. Ningún resultado da autorización para
  actuar. No extrapolar de señales sintéticas correlacionadas a la casa.

## Ejecución reproducible

El protocolo previo está en `b6cb9c435c8e01d20dac5cd989b9d2e7d6b2a989`.
El lector lo verifica por contenido. Los tres archivos de pruebas Rust
y `TIME_ORIGIN.md` que cambiaron desde el archivo rc30p01 se verifican
contra sus huellas de `0d442a94` al comprobar ese archivo histórico.
No se ejecutan esos programas. El nuevo informe conserva las huellas
actuales y las históricas por separado. Las fuentes del decodificador,
las lecturas, los modelos, los manifiestos y los recortes permanecen
sujetos a sus verificaciones originales.

En Linux como `yo`, usar el checkout limpio del ensayo y el mismo
entorno Python de [PHASE_REPEAT](PHASE_REPEAT.md). Definir `L` como
la raíz externa de los experimentos y `OUT` como un directorio nuevo.
Large se espera en `$L/assets/models/whisper-large-v3`.

```bash
set -euo pipefail
umask 077
S=tests-v2/voice_lab
ARGS=(
  --assets "$L/assets"
  --repeat "$L/rc30p01/run.json"
  --tune "$L/tune" "$L/h90-native-tune/run.json"
  01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c
  --guard "$L/guard" "$L/h90-native-guard/run.json"
  6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7
  --holdout "$L/holdout" "$L/h90-native-holdout/run.json"
  f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc
  --controls "$L/ctc-controls" "$L/rc24cn-plain/run.json"
  86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62
)
CUDA_VISIBLE_DEVICES=0 python -B "$S/large_pair.py" "$OUT" "${ARGS[@]}"
```

Conservar el SHA-256 impreso junto a `complete`. Para verificar en
otro proceso, asignar esa huella registrada a `PIN` sin recalcularla
desde el archivo bajo inspección. Repetir con las mismas entradas,
revisión y versiones. Esta vía no carga un decodificador, no consulta
la GPU ni crea resultados nuevos. Una discrepancia devuelve código 2.

```bash
CUDA_VISIBLE_DEVICES='' python -B "$S/large_pair.py" "$OUT" \
  --verify "$PIN" "${ARGS[@]}"
```

### Lectura del informe

En `run.json`, cada banco de `splits` tiene un resumen por `groups`.
Las métricas de `requests`, `requests_off`, `type_off`, `type_room_off`,
`kind_5` y sus cruces corresponden a primeras entregas. Los recortes
posteriores quedan en `extra_clips`. Los grupos se solapan.
`coverage` distingue pedidos esperados, entregados y ausentes por tipo.
`asr` conserva el WER tanto sobre lo entregado como sobre el total.

Para cada métrica, `base` cuenta Turbo y `hits` cuenta Large.
`gained`, `lost` y `net` cuentan cambios a nivel de recorte.
`exact_text.union_ceiling` cuenta el techo de elegir retrospectivamente
el mejor texto. `agrees_exact` puede subir aunque ambos textos fueran
correctos según la métrica de transcripción. Solo
`recovered_exact_with_agreement` exige además que Turbo haya fallado.
Los controles sin Parakeet omiten las métricas de acuerdo. Las lecturas,
puntuaciones y motivos de veto por fila se guardan en los cuatro JSONL
sintéticos. Los tiempos originales de cada banco se resumen en `timing`.

`eligibility` separa los impedimentos para estudiar el primario y las
condiciones adicionales para estudiar la corroboración. Incluso un
resultado favorable requiere validación independiente en el recorrido
completo y en señales reales autorizadas.
