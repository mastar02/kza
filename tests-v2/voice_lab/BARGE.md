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

## Interrupción para el apagado local

### BM1 · Prerregistro del 16 de diciembre de 2026 UTC

Los índices de la grilla breve no incluyen el apagado de la luz local.
El grupo completo diluye ese caso entre otras 16 expresiones. Agregar
`--local-off` como alternativa excluyente de `--full`. Exigir el texto
literal de ajuste «Nexa, apagá la luz» y la etiqueta `off` para todas las
voces, sin seleccionar las que ya daban detección. Mantener inalterados
el resto del plan, los modelos y el simulador. La grilla breve original
sin las nuevas opciones conserva su plan bit a bit.

Repetir en CPU con el modelo primario (0,40) y con P12 aislado (0,90).
Usar `--contrast --named-playback` en cada caso y las tres condiciones
`--acoustics pair`, `diffuse` y `moving`. No activar un filtro adicional
en el contraste de referencia. El identificador del modelo se determina
por el SHA-256 de sus pesos. P12 sustituye a la cabeza del ensayo sólo
en el laboratorio. Esto no representa H90 ni la configuración del hogar.

Cada plan usa seis ondas fuente, dos inicios y cinco condiciones de eco,
con control de reproducción sin hablante, las referencias sin reproducción
y 120 controles adicionales con nombre. Contrastar los 12 casos sin
reproducción con los 12 sin eco, y cada condición de eco con los mismos
12 sin eco. No sumar réplicas idénticas de las referencias entre salas
simuladas. Registrar interrupción durante el pedido, entrega única,
ambas con control limpio, demora de interrupción desde el inicio anotado,
sustitución de muestras por el veto de eco y falsas interrupciones.

Distinguir un cruce de umbral de la activación y de la entrega al lector.
Una ventaja en el número de interrupciones pierde interés si desaparece
el inicio o el único recorte. No se mide la acción doméstica. Un efecto
adverso en controles, pérdida en una condición o ausencia de contraste
con voz real impiden usar BM1 como criterio suficiente de promoción.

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

## Candidata experimental de cancelación de eco

Usá `--cancel-echo` para comparar las dos arquitecturas en el mismo proceso.
El ensayo conserva los índices, muestras, controles y denominadores de la
grilla elegida. Para revisar también la autoactivación y el comportamiento sin
parlante, incluí las otras dos opciones.

```sh
python3 tests-v2/voice_lab/barge_lab.py "$TUNE" "$MODELS" "$EVID/cancel.json" \
  --ort "$ORT" --threshold 0.4 --contrast --named-playback --cancel-echo
```

La candidata se encuentra sólo en el test Rust. `cancel.rs` recibe el bloque
actual de micrófono y las escrituras del parlante de 24 kHz que **ya terminaron
en el bloque anterior**. Cada bloque dura 80 ms. El filtro conserva hasta
640 ms de referencia a 16 kHz. Busca la mayor correlación a 4 kHz, afina el
retardo a 16 kHz y estima por mínimos cuadrados un trayecto directo y, cuando
hay evidencia suficiente, una reflexión posterior. Congela el ajuste al
detectar energía residual compatible con otra voz. Los parámetros aprendidos
en un bloque se aplican a partir del siguiente. Respeta los ceros del micrófono
y libera el historial al expirar la referencia o terminar el ensayo.

El filtro carece de acceso a las etiquetas, la voz de usuario original, los
tiempos del pedido y los parámetros de mezcla. La tubería habitual recibe el
resultado y mantiene el veto de eco, el VAD, el detector y las condiciones de
interrupción. El ensayo cubre retardos de al menos un bloque y caminos
acústicos sintéticos estables. La adecuación a habitaciones, sonidos con muy
poco retardo, cambios de volumen y ecos no lineales sigue pendiente de medir.

### Cambiar la acústica sin ajustar el filtro

El argumento `--acoustics` elige el recorrido simulado de la respuesta.
El valor por defecto `pair` conserva byte a byte el plan anterior. Para
poner a prueba la hipótesis de dos trayectos, repetir la misma ejecución
con `--acoustics diffuse` y `--acoustics moving`, usando informes distintos.
No se alteran el detector, la voz directa, los textos, los tiempos de
inicio, los controles ni los límites de las muestras.

- `diffuse` usa siete trayectos a 0, 73, 267, 516, 1021, 1711 y 2601
  muestras después del retardo nominal. Los pesos son 1, −0,31, 0,26,
  0,19, −0,13, 0,09 y 0,06.
- `moving` agrega retardo fraccional inicial de 0,35 muestras, deriva de
  90 ppm y compresión suave. A los 960 ms se desplazan los trayectos en
  otras 121 muestras y se multiplica el nivel por 0,62.

Estas respuestas son construcciones de prueba. Para validar los tiempos
de los XVF3800 y el camino de salida real hace falta medirlos en la sala.
El estimador solo ve la referencia emitida y el micrófono mezclado.
Revisar interrupciones y publicaciones del parlante solo, incluso si la
métrica de entrega de voz mejora.

### Criterios previos al segundo filtro

Hipótesis anotada antes de evaluar la segunda candidata y antes de conocer
los resultados de `moving`. Un filtro que deja pasar sólo parte del sonido
del parlante puede quitar la correlación que permitía vetarlo y conservar
suficiente voz para una falsa interrupción. Se evaluará una estimación de
varios trayectos con protección ante una cancelación incierta.

Para la grilla breve con P12 a 0,90 se fijan los siguientes criterios. Son
objetivos de laboratorio. No autorizan cambios en la casa.

- En las tres acústicas y en las dos comparaciones se exigen cero cortes
  y cero publicaciones sin usuario en `control`, `mention` e `invocation`,
  además de cero duplicados. Se revisan por separado las falsas activaciones.
- En cada acústica se busca superar las publicaciones únicas sin filtro.
  En `pair` se busca conservar al menos el 90 % de las entregas de la primera
  candidata, 53 y 54 de 60 respectivamente con entrada fija y lazo cerrado.
  En `diffuse` se busca al menos 31 y 30 de 60 respectivamente. Para `moving`
  se anticipa una caída frente al caso estacionario y se exige mejora sobre
  su propia referencia sin filtro.
- Como presupuesto orientativo de CPU compartida se usan p95 de 8 ms y p99
  de 20 ms por bloque activo, con cero bloques por encima de 80 ms.
  Registrar el perfil de compilación y comparar sobre la misma máquina.
- Si se itera tras abrir los resultados de un escenario, ese escenario pasa
  a ser de ajuste. La generalización requiere configuraciones independientes.

### Criterios previos a la tercera candidata

La segunda candidata, congelada en `7a134244`, redujo las interrupciones
indebidas en `diffuse` pero perdió entregas en `pair`. En `moving` también
hubo falsas interrupciones. Las tres acústicas pasan a ser escenarios de
ajuste. En pruebas numéricas aparte, una señal independiente débil puede
inflar la estimación del error de eco. La tercera candidata intentará
conservar un ajuste fiable cuando aparece otra voz y proteger la entrada
del VAD cuando las reflexiones o el ajuste cambian mucho.

Antes de ejecutar esta candidata con P12 a 0,90 se exige, en entrada fija
y lazo cerrado respectivamente, superar la referencia sin filtro y alcanzar
al menos estas publicaciones únicas con usuario sobre 60 intentos.

| Acústica | Entrada fija | Lazo cerrado |
| --- | ---: | ---: |
| `pair` | 48 | 49 |
| `diffuse` | 31 | 30 |
| `moving` | 35 | 36 |

En cada combinación se exigen cero detecciones, interrupciones y
publicaciones sin usuario, y cero duplicados en toda la grilla. Rige el
mismo presupuesto de p95 ≤ 8 ms, p99 ≤ 20 ms y máximo ≤ 80 ms por bloque
activo. Se deben revisar también las latencias, los prefijos recibidos y
el error de señal. Cumplir estos objetivos en datos de ajuste no bastaría
para recomendar el uso en casa.

### Criterios previos a la cuarta candidata

La tercera candidata, congelada en `b307bced`, consiguió 43 y 45 entregas
en `pair`, 34 y 35 en `diffuse` y 35 y 36 en `moving`. En esa última
acústica se observaron siete interrupciones del control de invocación en
cada comparación. Un ajuste que explica su primer bloque puede fallar al
llegar otras reflexiones o al moverse la fuente. Se evaluará la predicción
de un bloque posterior antes de relajar la supresión.

Para esta prueba con P12 a 0,90 se mantienen los mínimos de la tabla
anterior, la exigencia de cero errores en controles y duplicados y el mismo
presupuesto por bloque activo. Se comprobará por separado la sensibilidad
en otras simulaciones numéricas con semillas reservadas, pendientes de
evaluar al fijar la candidata. Sus energías y proyecciones de señal no miden
activaciones, comprensión del pedido ni respuesta en una sala.

### Hipótesis pendiente sobre los cambios de trayecto

En la grilla breve con P12 a 0,90 y `moving` en lazo cerrado, la cuarta
candidata (`fe9bb082`) redujo de siete a dos las interrupciones de los 60
controles de invocación. Hubo 34 entregas útiles sobre 60 pedidos. Siguen
fallando los criterios de aceptación. Se descarta su promoción.

Una voz independiente y una pérdida de alineación pueden aumentar el error
de predicción. Un trayecto que se movió debería dejar un residuo que otro
ajuste al parlante pueda explicar también en un bloque posterior. Antes de
ensayar más supresión, conviene contar cuántos cortes indebidos estuvieron
precedidos por esa señal, y cuántos pedidos legítimos presentaron lo mismo.

Prueba propuesta, todavía sin implementar. Cuando el filtro descarte un
ajuste por empeorar frente al último aceptado, comparar cuánto error de la
predicción anterior eliminaría ese ajuste. Si elimina al menos la mitad,
guardar sólo sus coeficientes durante un bloque. Al cerrar el bloque
siguiente, antes de volver a ajustar, calcular los errores de ambos modelos.
Contar una posible pérdida de alineación sólo si el alternativo vuelve a
reducir a la mitad el error. Reutilizar la referencia existente. Mantener
el cálculo en sombra y separar los resultados por tipo de ensayo sólo al
puntuar.

Descartar la hipótesis si el aviso llega en el bloque de la interrupción
o después, si falta antes de algún corte indebido o si afecta a pedidos
que ya se entregaban. Si anticipa los fallos sin esas regresiones, recién
entonces evaluar en el laboratorio una revalidación de la alineación. La
decisión podría influir como pronto en el bloque siguiente al aviso.

### BM2 · Prerregistro de avisos de movimiento del 16 de diciembre de 2026 UTC

Evaluar sólo la hipótesis anterior. La prueba se activa con `--motion` junto
a `--cancel-echo --echo-filter predictive`. Mantener la grilla breve y repetir
con `--local-off`, ambas con `--contrast --named-playback`. Contrastar en primer
lugar `moving` y usar `pair` y `diffuse` como controles de acústica. Usar por
separado primaria a 0,40 y P12 aislado a 0,90, identificados por sus huellas.
Sin cambiar ondas, semillas, detector, escala de entrada ni regla de parada.

```sh
python3 tests-v2/voice_lab/barge_lab.py "$TUNE" "$MODELS" "$OUT" \
  --ort "$ORT" --wake "$P12" --threshold 0.90 --acoustics moving \
  --contrast --named-playback --cancel-echo --echo-filter predictive --motion
```

1. Repetir sólo el filtro, en orden, después de finalizar cada trayectoria.
   Usar la entrada sintética ya disponible y las escrituras efectivas del
   bloque anterior. Comparar cada muestra de salida f32 bit a bit con la
   que ya se entregó a la tubería. Cualquier cambio invalida la corrida.
   Sin segunda inferencia, sin reconstruir referencias desde el plan ni
   acceder a las etiquetas, al perfil acústico o a la parada desde el filtro.
   Las escrituras permanecen en memoria durante esa repetición.
2. Al rechazar una propuesta en `guarded_uncertainty`, conservar sólo sus
   coeficientes si la suma de cuadrados del residuo ajustado es como máximo
   la mitad de la suma del residuo de predicción. Comparar antes de la
   supresión, con error previo positivo y finito. Al cierre del **siguiente**
   bloque de 80 ms, antes de ajustar ese bloque, probar la misma reducción
   con los coeficientes congelados frente a la predicción mantenida. Avisar
   sólo si se repite. Descartar siempre la propuesta tras ese bloque, incluso
   si la historia caducó, la entrada quedó por debajo del piso del filtro,
   el error previo es cero o no queda un bloque. Nunca aplicar ese ajuste.
3. Comparar el **primer** aviso con la parada de esa misma trayectoria.
   Numerar los finales de bloque desde uno y comparar con
   `stop_sample / 1280`. El avance en el simulador observa una decisión
   ya tomada para el bloque precedente. Un aviso simultáneo llega tarde.
   Separar anterior, simultáneo, posterior, sin aviso con prueba válida y
   sin prueba evaluable. Separar los casos sin parada y las referencias sin
   reproducción. Informar el coste instrumentado de comparar y conservar
   coeficientes aparte del coste habitual del filtro.
4. Puntuar por separado `same_input` y `closed_loop` de la candidata predictiva.
   Una parada de control sin aviso estrictamente anterior refuta la hipótesis
   para esa trayectoria. Marcar como riesgo cualquier aviso en un pedido ya
   publicado por esa candidata, incluso si no hubo parada. Separar entregas
   únicas con habla procesada según BM1. El tiempo exacto de publicación no
   figura en el ensayo. No inferir que el pedido habría cambiado. Sin paradas
   de control no hay evidencia de sensibilidad. Ningún resultado autoriza
   supresión adicional o despliegue. No sumar repeticiones de entrada idéntica.

El informe opcional `cancel_echo.motion` debe distinguir pedidos, controles
habituales, menciones e invocaciones. Conserva sólo agregados, sin audio,
coeficientes ni texto. Los formatos anteriores se mantienen sin esta opción.

Dentro de cada trayectoria, `groups` separa los tipos de ensayo. `stopped`
y `no_stop` cuentan ensayos, igual que `warned_with_publication`. En cambio
`rejected`, `proposed`, `checked` y `warnings` cuentan bloques. La ausencia
de una comparación válida se desglosa en `not_evaluable_by_cause`.
`stops_without_prior_check` incluye también una primera comparación en
el bloque del corte o después. `lead_ms` es positivo al anticiparse y
sólo se calcula si hubo aviso y parada. `observer_ns` suma el tiempo de
guardar y comparar ajustes en la repetición. Excluye la repetición del
filtro, las ramas inactivas y el cotejo de las muestras. Los resultados
`rejected`, `no_control_stops` y `study_only` separan un contraejemplo,
la ausencia de cortes exigibles y el caso para estudiar en laboratorio.

`warned_user_deliveries` cuenta ensayos del grupo `user` con al menos una
publicación y un aviso. Su denominador es `groups.user.published_trials`.
Una entrega duplicada sigue contando una vez en este indicador. Las
menciones e invocaciones son controles. `reference_user` carece de
reproducción y se informa aparte. La decisión de anticipación usa finales
exactos de bloque y se expresa en milisegundos después de clasificarlos.

### Contrastar los filtros causales

Con `--cancel-echo`, omitir `--echo-filter` o indicar `sparse` mantiene la
candidata original. Los valores `robust`, `guarded` y `predictive` ensayan
las siguientes en `robust.rs`. Todos reciben la misma información de entrada y
comparten la conversión de las escrituras a 16 kHz. Ninguno recibe el
perfil acústico, la respuesta futura, el plan ni la voz seca.

```sh
for perfil in pair diffuse moving
do
  for filtro in sparse robust guarded predictive
  do
    python3 tests-v2/voice_lab/barge_lab.py "$TUNE" "$MODELS" \
      "$EVID/barge-${filtro}-${perfil}.json" --ort "$ORT" --wake "$P12" \
      --threshold 0.90 --contrast --named-playback --cancel-echo \
      --acoustics "$perfil" --echo-filter "$filtro" || exit 1
  done
done
```

Para cada perfil comprobá la igualdad de `plan_sha256`, `assets`, `bank` y
`threshold`. Compará en primer lugar los resultados con entrada fija y
después los de lazo cerrado. Cada informe contrasta una candidata con la
misma tubería sin filtro. `cancel_echo.filter` identifica
`causal_sparse_two_path_v1`, `causal_multipath_v2`,
`causal_guarded_multipath_v3` o `causal_predictive_multipath_v4`.
El análisis rechaza filas de otra candidata,
incluso si los identificadores de ensayo coinciden.

La segunda candidata busca en los últimos 640 ms de salida y estima hasta
diez trayectos por correlación y mínimos cuadrados. Puede corregir fracciones
de muestra y desplazamientos graduales. Si la estimación falla, exige que un
trayecto nuevo explique al menos el 55 % de la energía de entrada para
reemplazarla. Agrega como máximo dos reflexiones por bloque y acota su
búsqueda a los 240 ms posteriores al trayecto principal. El ajuste aprendido
se usa recién en el bloque siguiente. Un supresor causal compara en cada
muestra la energía residual con el error estimado y atenúa los restos de
eco. Si la corrección inyectaría energía excesiva, deja pasar el original
al veto de la tubería. Conserva los ceros del micrófono y descarta estado
al caducar las escrituras del parlante.

La tercera candidata usa una sonda de correlación más densa a 4 kHz. Busca
hasta cinco reflexiones nuevas por bloque y vuelve a ajustar el conjunto
cuando hay más de un trayecto. Mantiene el límite de diez. Si el trayecto
principal apenas se mueve, el error anterior era menor al 3 % de la energía
de entrada y la nueva estimación supera tanto el 2,2 % como 2,5 veces el
error anterior, descarta el ajuste. Así una segunda voz simultánea tiene
menos posibilidades de convertirse en el nuevo ruido esperado. El supresor
toma en cuenta el error restante, la magnitud de la última corrección y la
energía relativa de las reflexiones. Mantiene una cola de eco más larga y
permite un piso menor de atenuación si el ajuste es estable y preciso.

La cuarta candidata parte de la tercera. Antes de actualizar los trayectos
compara la predicción del bloque anterior con el micrófono actual. Hasta
lograr un error menor al 9 % de la energía de la entrada mantiene una
supresión más fuerte. Si restar el eco eleva la energía por encima del
150 % de la original o cambia el trayecto directo en más de dos muestras,
exige una nueva validación. Cuando la predicción y el ajuste son precisos
relaja la supresión gradualmente para conservar los comienzos débiles.
La decisión se aplica al bloque siguiente. Estas comprobaciones no dependen
de un retardo concreto de la sala, el texto ni el momento del pedido.

Una voz débil puede parecerse al residuo y perderse. Un cambio brusco de
trayecto puede dejar eco sin cancelar hasta el siguiente ajuste. Revisá
los errores de señal, la cobertura procesada y cada control, incluso si
aumenta el número de publicaciones con usuario.

### Dos comparaciones sobre la misma grilla

El informe `nexa-synthetic-barge-v3` mantiene los resultados originales en la
raíz y agrupa el experimento bajo `cancel_echo`. El parlante simulado se detiene
al recibir una interrupción. Si cambia la decisión, también puede cambiar el
eco que llega a los bloques siguientes.

- `closed_loop` usa las escrituras confirmadas del parlante de la candidata.
  Cada parada modifica el eco futuro respetando lo ya emitido.
- `same_input` usa los mismos bloques de micrófono y las mismas escrituras
  anteriores que la referencia, comparados muestra a muestra. Cuando difieren,
  se repite el caso en sombra a partir de la trayectoria original guardada
  en memoria sólo para ese ensayo sintético. Puede llegar eco después de la
  parada prevista. Este contraste aísla el cambio de tratamiento de la señal.
- `shadow_replays` cuenta cuántos casos requirieron esa repetición. Cuando
  coinciden todas las entradas se reutiliza la observación de `closed_loop`.
  Ninguna repetición aumenta el número de pedidos medidos.

### Métricas

Cada comparación contiene los mismos grupos de resultados y una sección
`paired` con pérdidas y recuperaciones frente a la referencia. Consultá
`paired.user.all` para los pedidos y, por separado, `control`, `mention` e
`invocation` para los negativos. Para las falsas activaciones, paradas,
publicaciones y duplicados, `gained` indica una regresión.

- `interval_retained`, `speech_retained` y `prefix_320ms_retained` sólo
  acreditan bloques idénticos a la mezcla original, aun con cancelación.
  Se descuenta el bloque completo ante cualquier modificación de la porción
  publicada. Cada bloque debe coincidir de forma única y en la misma posición
  tanto en la mezcla original como en la señal que recibió la tubería.
- `processed_interval_delivered`, `processed_speech_delivered` y
  `processed_prefix_delivered` cuentan la cobertura después del filtro.
  `single_with_speech` exige una sola publicación y alguna muestra entregada
  en una región marcada como voz por el VAD del original. Es una prueba de
  transporte. No mide contenido lingüístico ni corrección de la orden.
- `input_error_rms` y `output_error_rms` comparan la mezcla y el resultado del
  filtro con el WAV previo al eco, **después** de terminar el ensayo. Usan el
  intervalo del pedido para los positivos y toda la secuencia de ruido para
  los controles. `error_reduction_db` compara las sumas de errores cuadrados.
  Un valor positivo indica menor error. Si una suma es cero queda en `null`.
- `cost` mide el tiempo local dentro del filtro en lazo cerrado, sin sumar
  repeticiones en sombra. `total_ms` cubre todas las llamadas. Los percentiles
  de `active_frame_ms`, el máximo y `over_80ms` consideran sólo los bloques
  con referencia viva. El costo varía con la máquina y el perfil de compilación.
  `burst_to_receipt_ms` comienza después del filtrado del primer bloque del
  pedido y puede incluir el tratamiento de los siguientes.

Descartá una mejora aparente si recupera publicaciones a costa de
autoactivaciones, controles que interrumpen o nuevas publicaciones duplicadas.
Los resultados describen el banco de ajuste sintético. No habilitan por sí
solos cambios en producción.
