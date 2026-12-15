# Interrupción de playback con voz sintética

El ensayo reproduce una respuesta hablada y le superpone el pedido sintético de
otra voz. Por cada positivo hay un control con el mismo programa de reproducción
y sin pedido. Se miden la parada, las activaciones en los controles y cuánto
audio del usuario llega a la primera publicación de `nexa-audiod`.

## Ejecución local en Linux

Desde el checkout limpio de desarrollo como `yo`, usá el banco `tune` congelado
descrito en [el laboratorio de voz](README.md). La ruta del informe debe ser
nueva, en un directorio ya existente fuera de Git y del banco. Se requieren las
dependencias locales de Cargo para la característica `hardware`, ONNX Runtime
y los modelos de captura. El test usa sólo el proveedor CPU.

```sh
cargo test --locked --offline -j1 -p nexa-audiod --features hardware --test barge_lab -- --test-threads 1
python3 tests-v2/voice_lab/barge_lab.py "$TUNE" "$MODELS" "$EVID/barge.json" --ort "$ORT" --threshold 0.4
```

El primer comando prueba la conexión en memoria, la reflexión al cancelar y la
contabilidad de fragmentos sin cargar modelos. El segundo habilita la prueba
ignorada que usa los modelos reales. El parámetro `--threshold` se registra en
el informe. Usá el valor de la configuración que desees comparar. `$ORT` debe
apuntar a la biblioteca local de ONNX Runtime. Se cargan los archivos siguientes.

- `$MODELS/vad/silero_vad.onnx`.
- `$MODELS/wakeword/nexa.onnx`, reemplazable con `--wake`.
- `melspectrogram.onnx` y `embedding_model.onnx` junto al clasificador elegido.

No hace falta Parakeet. El proceso usa la vía primaria de OpenWakeWord, Silero
y el final de frase de producción. La transcripción y la continuación están
desactivadas. El cliente gRPC generado se conecta directamente al servicio en
memoria. No abre puertos, sockets de usuario, ALSA, USB ni Home Assistant.

## Grilla y mezcla

El programa valida todos los registros del banco antes y después de ejecutar
la grilla. Guarda hashes de modelos, biblioteca, código y plan, junto al commit
y las métricas agregadas. Los archivos intermedios se eliminan al terminar.
Un resultado con estado `measured` indica una medición completa. Un error de
insumos o ejecución devuelve código 2.

- Se toman los índices 6, 14 y 9 respectivamente de las tres voces de ajuste,
  cada uno en sus variantes `near` y `far`. La respuesta usa la frase sintética
  49, sin invocación, de la siguiente voz. Se repite únicamente su intervalo
  hablado, con remuestreo lineal de 16 a 24 kHz para el parlante simulado.
- La respuesta comienza 4 o 16 bloques antes del bloque de inicio del pedido.
  Cada bloque dura 80 ms. Se conserva la fase de la muestra de inicio dentro
  del bloque, por lo que el tiempo exacto puede incluir hasta 79.94 ms más.
- Hay una referencia sin eco en la señal capturada y cuatro combinaciones de
  ganancia 0.20 o 0.70 con retardo 80 o 200 ms. Se añade una segunda reflexión
  del 14 % con 13 ms adicionales. El positivo conserva el WAV original con su
  ruido. El control repite sólo el ruido previo al inicio del mismo WAV.
- En total hay 60 pares y 120 casos. Añadí `--full` y elegí otro informe para
  cubrir los 17 pedidos de las tres voces en ambas condiciones, 1020 pares.
  Son pruebas relacionadas del conjunto de ajuste.

El simulador espera el comienzo del VAD del bloque siguiente antes de leer el
estado de la zona. En ese punto terminó la decisión del bloque anterior.
Cada avance del parlante confirma dos escrituras de 40 ms. Al interrumpir, se
exige el recibo de cancelación por voz y se conserva únicamente el eco que
corresponde a muestras ya emitidas. Si la respuesta sigue activa, termina por
sí sola ocho bloques después del bloque final del pedido.

## Lectura del JSON

`groups.all` resume el ensayo. Los demás grupos separan distancia, adelanto,
ganancia y retardo. `g200_d80` representa ganancia 0.20 y 80 ms de retardo.
`g0_d0` mantiene el mismo playback sin sumar eco al micrófono. `vs_no_echo`
compara cada mezcla con esa referencia para la misma entrada y adelanto.

- `stop` separa parada prematura, durante el intervalo, posterior y ausente.
  La decisión se fecha al final del bloque que la provocó.
  `control_interruptions` cuenta toda parada en los controles.
- `audio_ms` usa el número de muestras desde el inicio conocido hasta la
  decisión. `burst_to_receipt_ms` mide reloj real desde que se libera el VAD
  del primer bloque de usuario hasta que llega el recibo, en inyección acelerada.
  `onnx_ms` acumula únicamente las llamadas a los dos motores. Los percentiles
  p50, p95 y p99 incluyen paradas durante o después del pedido, con su propio
  denominador. No equivalen al tiempo acústico hasta el silencio del parlante.
- `user` y `control` distinguen publicaciones únicas, ausencias y duplicados.
  `during_with_single_publication_and_clean_control` exige parada a tiempo, una
  publicación y un control sin parada ni publicación.
- `interval_retained` compara la primera publicación con cada bloque inyectado
  por igualdad exacta, en orden y sin acreditar dos veces un mismo bloque.
  Las regiones enmascaradas con ceros, perdidas, ambiguas o sin publicación
  suman cero muestras retenidas. `prefix_320ms_retained` mide la entrada.
  `speech_retained` usa el VAD de Silero a partir de 0.5 en el WAV previo a la
  mezcla. Los denominadores se expresan en muestras y `no_dry_vad` cuenta
  los casos sin voz marcada. `leading_lost_ms` imputa la totalidad del
  intervalo si el primer envío carece de audio del pedido.

La retención sólo prueba que llegó la mezcla de ese intervalo. La inteligibilidad,
el acierto de transcripción, las órdenes ejecutadas y la interrupción con
parlantes físicos requieren pruebas independientes. El informe no contiene
audio ni texto de conversaciones.

## Separar la activación, la reproducción y el eco

La grilla original queda disponible sin opciones adicionales. Podés combinar
`--contrast` y `--named-playback` o pedir cada ampliación por separado. Los
informes ampliados llevan el esquema `nexa-synthetic-barge-v2`. Conservan los
grupos originales y sus denominadores. La salida breve de consola sigue
correspondiendo a `groups.all`. Leé el JSON guardado para ver los contrastes.

```sh
python3 tests-v2/voice_lab/barge_lab.py "$TUNE" "$MODELS" "$EVID/contrast.json" \
  --ort "$ORT" --threshold 0.4 --contrast --named-playback
```

| Opción | Casos adicionales | Con `--full` |
| --- | ---: | ---: |
| `--contrast` | 24 | 408 |
| `--named-playback` | 120 | 2040 |
| Total con ambas y la grilla original | 264 | 4488 |

`--contrast` reproduce en el micrófono exactamente los mismos bloques que
`g0_d0` y conserva la fase, el ruido y los tiempos del ensayo. La referencia
omite la llamada al parlante. Enviar ceros por esa llamada activaría las
reglas de reproducción. Los controles correspondientes siguen usando sólo
ruido. No se calcula tiempo de interrupción para la referencia.

- `contrast.no_playback` resume los resultados sin parlante. Se repite cada
  WAV por cada adelanto para conservar el emparejamiento. En modo breve hay
  6 entradas distintas y 12 observaciones de usuario. `repeat_disagreements`
  cuenta cuántas entradas discrepan entre repeticiones de cada etapa.
- `playback_vs_no_playback` compara la referencia con `g0_d0`.
  `echo_vs_playback` compara `g0_d0` con cada ganancia y retardo. Cada
  transición usa la misma entrada y adelanto. `both` y `neither` son los casos
  coincidentes. `lost` y `gained` cuentan por separado pérdidas y recuperaciones.
- `paths` cruza los tres resultados por pedido. Los bits siguen el orden de
  `path_order`, primero sin parlante, luego con reproducción sin eco y por último
  con eco. Por ejemplo, `paths.g700_d80.published_once.110` cuenta los pedidos
  con una publicación en las dos primeras condiciones que pierden esa
  propiedad al sumar eco. Una doble publicación también pierde esa propiedad.
- Cada contraste separa un bloque que alcanzó el umbral (`above_threshold`),
  una activación admitida (`detected`) y una única publicación (`published_once`).
  En los totales por grupo, `threshold_frames` y `detected` cuentan bloques
  y activaciones respectivamente. `above_threshold` y `trials_detected`
  cuentan ensayos con al menos uno. `unpublished_stages` clasifica las ausencias
  de publicación según la última etapa alcanzada.

El detector recibe la señal posterior al veto de eco. `masked_frames` cuenta
bloques con entrada no nula reemplazados por silencio antes del VAD.
`interval_masked` y `prefix_320ms_masked` miden su intersección con el pedido
y sus primeros 320 ms, incluso si nunca hubo publicación. El nombre puede
estar sólo parcialmente dentro de esos 320 ms. Estos datos ayudan a localizar
el fallo, pero no prueban cómo habría clasificado el detector la mezcla original.

## Riesgo de que la respuesta interrumpa a Nexa

`--named-playback` añade dos conjuntos de controles, siempre sin usuario.
El parlante simulado de otra voz pronuncia «La palabra Nexa aparece en la
pantalla» (`mention`) o «Nexa, no prendas la luz» (`invocation`). Ambas frases
pertenecen a los negativos de `tune`. Se programa al menos una frase completa
y se respeta cualquier interrupción anterior. El micrófono recibe únicamente
ruido de fondo y el eco de lo ya emitido.

En `named_playback`, cada conjunto separa las cinco combinaciones de ganancia
y retardo. Revisá en particular `g700_d80` y `g700_d200`. `false_detections`,
`false_stops` y `false_publications` cuentan ensayos con alguna activación,
parada o publicación, respectivamente. `detected`, `published` y
`duplicate_trials` permiten ver repeticiones. Una parada por energía o VAD
puede ocurrir sin activación. Las publicaciones aquí son errores de captura
simulada. La prueba carece de una vía de ejecución doméstica.
