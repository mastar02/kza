# OF6 · Qué conserva el segundo turno de luz después de la respuesta

Protocolo de laboratorio propuesto el 16 de diciembre de 2026 antes de
observar resultados. Parte de `93393da5`. Complementa OF5-P (reloj del
productor) y OF5-S (texto de la casa simulada). Hipótesis contrastables

- El recorte nativo de una continuación puede perder el vocativo o el
  verbo pese a recibir una frase íntegra. Contrastar los mismos intervalos
  con la frase anotada y márgenes conocidos.
- Con una pausa breve puede conservarse «Nexa» aun si el límite temporal
  conservador del PCM impide usarlo como pedido posterior a la respuesta.
  Separar ambas magnitudes y conservar cualquier ausencia de publicación.

## Matriz fija

Usar únicamente `tune`, SHA-256 del manifiesto
`c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da`.
Validar sus 348 casos en el comparador. Tomar en orden las voces 0, 1
(exploración) y 2 (validación aparte para OF6). Todas pertenecen a ajuste
en otros ensayos. La voz 2 sólo comprueba transferencia interna. Se dejan
intactos los bancos de reserva y la ciega.

Por voz usar `near`, índices 000 y 001 («Nexa, prendé/apagá la luz»),
018 («Apagá la luz», válido en un contexto adecuado, control de inserción
del nombre) y 056 («Nexa, no prendas la luz», control de negación). Para
vincular con OF5-S, el primer turno representaría encendido antes de apagar
y apagado antes de prender o negar. En el productor sólo se emite una orden
sintética de arranque común, sin semántica ni efecto. El micrófono simulado
es living. La etiqueta histórica de sala del corpus no decide el destino.

Cada WAV da seis ensayos, primero acelerados y luego temporizados, con
160, 560 y 1120 ms hasta `onset` a partir del recibo TTS completado. En
total son 72 cronologías con 12 ondas. Los ensayos reutilizan contenido.
No inferir intervalos estadísticos como si fueran hablantes independientes.

- En cada ensayo reiniciar servicio UDS y canal de captura simulados,
  `RoomPipeline`, estado y Silero nativo. Único pulso 0,9 en el primer
  cuadro del turno marcador de 14 cuadros con VAD doble. Confirmar su
  publicación primaria inequívoca y cola tranquila. Durante los siguientes
  24 cuadros de fondo y 3 de reproducción local usar Silero real, igual
  que para toda la continuación. TTS de tono simulado sin acoplamiento
  acústico. Comprobar zona hablando y reproducción completada sin corte.
  No hay segundo disparo, STT en vivo ni captura de ambiente.
- Leer sin modificar desde `onset − pausa × 16` hasta fin del WAV. En
  estos perfiles `onset` cae en la grilla de 1280 muestras y quedan al
  menos 66 cuadros de fondo tras la frase. Respetar 16 kHz, S16LE dividido
  por 32768. Ninguna ganancia, mezcla ni relleno al segmentar. La primera
  entrega de un cuadro temporizado ocurre a los 80 ms del recibo.
  Hacer una barrera tras dos cuadros en ambos relojes. Los tiempos de
  pared acelerados no son edades físicas. Invalidar un atraso de envío
  de un cuadro completo en la pasada temporizada.
- La síntesis conserva hasta 480 muestras de margen antes del umbral de
  recorte de Piper. Informar en la onda mezclada el primer bloque de
  10 ms de dos consecutivos con RMS ≥0,006 y el final del último par
  dentro de la frase. Es una referencia de energía, no una etiqueta
  fonética. Indicar además el primer cruce Silero ≥0,5 por cuadro de 80 ms
  y el límite temporal de captura respecto al recibo. No atribuir el
  margen de origen al segmentador.
- Admitir cero o una continuación. Registrar `Quiet`, `Continued` o falta
  de prueba consultando la cola real. Exigir parentesco, sala, época,
  unicidad, salud del servicio y ausencia de reactivación, pérdidas,
  recuperaciones o descartes internos. Distinguir ausencia comprobada de
  un fallo de transporte. Para cada entrega exigir coincidencia única
  bit a bit en el WAV en límites de cuadro y RMS idéntico. Guardar sólo
  índices, huellas y metadatos relativos, sin PCM ni identificadores de
  ejecución. Reconstruir el PCM en memoria a partir del WAV sellado.
- Contrastar geometría y traza de VAD entre ambos relojes. Una diferencia
  en VAD con señal y prehistoria idénticas invalida el ensayo. Informar
  discrepancias de entrega, cortes y cola sin seleccionar la mejor.

## Lectura y límites

Referencia por onda desde `onset − 5120` hasta `end + 5120`. Conservar
el tipo 3 de la continuación y usar tipo 0 exclusivo de la referencia sin
autoridad. Reutilizar EA13, Turbo FP16 local, español, haz 5, sin pistas
ni VAD adicional. Una lectura primaria y una segunda con 320 ms de ceros
antepuestos. Compartir un par sólo cuando los límites y la huella coinciden
en la misma onda. Nunca elegir lectura por etiqueta. Vincular cada fila con
la entrega por brazo, ID sintético e índice. La segunda lectura sirve de
contraste, sin presuponer que Brain la solicitaría.

Informar por grupo, reloj, pausa y lectura las ausencias, pérdidas de
principio y fin de la anotación y de la zona energética, las diferencias
pareadas de nombre «Nexa» inicial, verbo, frase exacta, inserción en la
forma sin nombre y pérdida de «no». Normalizar con `measure.words`.
Separar las pérdidas de texto con entrega de las ausencias. Contar aparte
límite posterior al recibo y cola tranquila dentro de ocho segundos.
Para atribuir una pérdida a la geometría se necesita que acierte la
referencia y falle la continuación. La comparación por sí sola no localiza
el fonema ni distingue un recorte de una sensibilidad al margen del ASR.

No ajustar ventanas, pesos, verbos ni permisos. Un faltante, pérdida de
contenido, riesgo en controles, diferencia entre relojes o falta de prueba
temporal impide inferir que el recorrido sea fiable. Ningún resultado
autoriza acciones ni cambia el software desplegado. Sólo señales sintéticas
del laboratorio fuera de Git, sin micrófonos, servicios externos ni HA.

## Reproducción en Linux

Ejecutar como `yo` con el árbol limpio y la raíz absoluta externa `L`
del laboratorio. Verificar la identidad del commit antes del test, exigir
código de salida cero y cotejar el SHA-256 impreso con el archivo. ORT CPU
y Silero usan los pines de EA13. Cada ejecución requiere rutas nuevas.

```sh
export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
export NEXA_OF6_ROOT="$L" NEXA_OF6_OUT="$L/of6-native-a.jsonl"
COMMIT_NATIVE=$(git rev-parse --verify HEAD)
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test command_tail followup_audio::of6_origin_matches_only_complete_pcm_frames -- --exact
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test command_tail followup_audio::synthetic_followup_audio -- --ignored --exact --nocapture
sha256sum "$NEXA_OF6_OUT"
```

En el entorno Python de EA13, tomar `SHA_JSONL` del sello nativo ya
verificado. El lector comprueba que el productor y el comparador contienen
el mismo árbol de `audiod/src` y el mismo módulo de OF6. Registra el blob
del arnés exterior del productor para admitir la incorporación de OF5-P
por separado. El SHA-40 externo identifica el checkout del productor y
debe ser atestiguado por quien invocó Cargo. El archivo de salida por sí
solo no acredita qué binario lo produjo.

```sh
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OF6=tests-v2/voice_lab/followup_audio.py
python -B "$OF6" "$L" "$L/of6-reads-a" \
  --capture "$NEXA_OF6_OUT" "$COMMIT_NATIVE" "$SHA_JSONL"
```

Usar como `SHA_REPORT` el SHA-256 devuelto. La verificación requiere
el mismo checkout del lector, paquetes y archivos de pesos. Reconstruye
los intervalos y las relaciones entre lecturas sin cargar el modelo,
hacer inferencia ni consultar la GPU.

```sh
python -B "$OF6" "$L" "$L/of6-reads-a" \
  --capture "$NEXA_OF6_OUT" "$COMMIT_NATIVE" "$SHA_JSONL" --verify "$SHA_REPORT"
python -B -m pytest -q tests-v2/voice_lab/test_followup_audio.py
```

## Vinculación con matrices de texto

`load_verified(root, out, (ruta, commit, sha_jsonl), sha_report)` acepta
rutas `Path` y devuelve `cases, events, columns, report`. Para cada brazo
`fast160`, `fast560`, `fast1120`, `paced160`, `paced560` y `paced1120` hay
12 eventos en orden de `cases`. Cada uno lleva `clip` nativo opcional y
`clips` de cero o un elemento para EA13. La referencia `reference` sólo
tiene `clips` y la anotación energética. `columns[arm]` son bytes JSONL
canónicos EA13 en el mismo orden, una fila de índice 0 por entrega. No
reclasificar un tipo 3 como primario. Para una matriz posterior usar el
vínculo de padre comprobado, época cero, sala real de la simulación,
marcas, estado de cola y las dos lecturas en orden. Asignar identificadores
nuevos dentro de la casa simulada. Nunca tratar la referencia como entrega.

En `clip`, las marcas `*_ms` son relativas al acuse de reproducción.
`bound_ms=null` indica que falta prueba de reloj. Un valor numérico ≤0
indica que el límite conservador no prueba un inicio posterior. El estado
`unknown` nunca equivale a `quiet`. La comparación de ocho segundos usa
simultáneamente el reloj civil y el monotónico al resolverse la cola.
Son condiciones parciales de transporte. Faltan el permiso previo, la
latencia del ASR, la validez en Brain y la decisión de la casa.

`report.assessment.groups` separa `explore` de `validation`. Cada brazo
cuenta entregas, pérdidas geométricas y cambios de lectura observados en
intervalos publicados. `reads[0]` y `reads[1]` se contrastan cada uno con
su homólogo de referencia. Una ausencia incrementa `missing` y no figura
como borrado de una palabra. En `assessment.slots` constan por ID las
pérdidas en muestras [inicio, fin], los márgenes propios de la señal,
las dos comparaciones léxicas y el primer final de cuadro con cruce VAD
desde el recibo en tiempo de señal. La grilla temporal de Silero es más
gruesa que la energética. Un cruce no demuestra que se abrió captura.
