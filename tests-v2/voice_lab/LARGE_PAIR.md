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
