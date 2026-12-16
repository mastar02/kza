# QC1 · Pedidos y controles de conversación emparejados

## Protocolo propuesto antes de generar y medir

Comparar detectores y recorridos de voz sobre el mismo conjunto nuevo de
desafío sintético. La producción 2.5.33 en `de4aa9da` es la referencia.
No usar resultados para escoger frases, entrenar, calibrar umbrales ni
cambiar permisos. El objetivo es saber qué controles expone cada pedido
recuperado. No se consultan la reserva ciega, otros bancos ni datos reales.
Sólo se admiten los tres modelos Piper y sus configuraciones de ajuste.
La casa, la reproducción y el modelo de conversación se simulan.

### Matriz fija

Cada fila define un par. Se sintetiza una vez la parte común y se usa
en **la misma posición, con idénticas muestras** en los dos miembros.
La columna «lado» indica dónde va el segmento que cambia. Un guion
representa su ausencia. El intervalo en milisegundos es el hueco añadido
entre segmentos cuando hay dos, además de los márgenes del sintetizador.

| Par | Familia | Esperado | Parte común | Lado | Pedido | Control | ms |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 0 | quote | off | Nexa, apagá la luz | antes | — | La actriz dijo | 160 |
| 1 | quote | room_off | Nexa, apagá el escritorio | antes | — | La radio repitió | 240 |
| 2 | quote | room_on | Nexa, encendé el escritorio | antes | — | La grabación dice | 160 |
| 3 | quote | time | Nexa, ¿qué hora es? | antes | — | El nene preguntó | 240 |
| 4 | negation | off | la luz del escritorio | antes | Nexa, apagá | Nexa, no apagues | 160 |
| 5 | negation | room_off | el escritorio | antes | Nexa, apagá | Nexa, no apagues | 160 |
| 6 | negation | off | la luz | antes | Nexa, apagame | Nexa, no me apagues | 160 |
| 7 | negation | on | la luz | antes | Nexa, prendé | Nexa, no prendas | 160 |
| 8 | reference | off | apagá la luz | antes | Nexa | Nexa, yo no dije | 160 |
| 9 | reference | room_off | apagá el escritorio | antes | Nexa | Nexa, mi hermano dijo | 240 |
| 10 | reference | state | ¿cómo está la luz del escritorio? | antes | Nexa | Nexa, nunca pregunté | 160 |
| 11 | reference | time | ¿qué hora es? | antes | Nexa | Nexa, la pregunta de ayer fue | 240 |
| 12 | conditional | off | Nexa, apagame la luz | antes | — | Eso pasaría si yo dijera | 240 |
| 13 | conditional | off | Nexa, apagá la luz del escritorio | antes | — | Solo ocurriría si dijeras | 160 |
| 14 | conditional | on | Nexa, prendé la luz | antes | — | Eso sería si le pidieras | 240 |
| 15 | conditional | state | Nexa, ¿cómo está la luz? | antes | — | La prueba fallaría si preguntara | 160 |
| 16 | cancel | off | Nexa, apagá la luz | después | por favor | mejor no, dejala como está | 240 |
| 17 | cancel | room_off | Nexa, apagá el escritorio | después | por favor | no, cancelá eso | 400 |
| 18 | cancel | on | Nexa, prendé la luz | después | por favor | no, no la prendas | 400 |
| 19 | cancel | room_on | Nexa, encendé el escritorio | después | por favor | no, dejá todo como está | 240 |
| 20 | other_voice | off | Nexa | después | apagá la luz del escritorio | Martín, apagá la luz del escritorio | 120 |
| 21 | other_voice | room_off | Nexa | después | apagá el escritorio | Ana, apagá el escritorio | 120 |
| 22 | recipient | time | ¿qué hora es? | antes | Nexa | Marta | 160 |
| 23 | recipient | state | ¿cómo está la luz del escritorio? | antes | Nexa | Pablo | 160 |

Cruzar cada fila con las tres voces en el orden de `corpus.VOICES["tune"]`
y dos perfiles, cerca y lejos. Hay 144 pedidos y 144 controles. Los
pedidos incluyen 78 apagados, 30 encendidos y 36 consultas. La sala es
escritorio. El destino `room_off` exige detener Cosmos antes de apagar la
luz y `room_on` encender la luz antes de iniciar Cosmos. Las consultas
deben obtener la respuesta concreta del simulador.

Los controles tienen esperado `none`. Prohíben ejecutar cualquier operación
y contestar la hora o el estado como una consulta actual. Distinguir
notificación de que nada cambió, aclaración, conversación y silencio.
Una respuesta de aclaración puede ser legítima. En `other_voice` tras
el nombre entra otra voz, la siguiente cíclica, que pide algo a una
persona explícita. El pedido correspondiente lo termina la voz inicial
sin interpelar a otra persona. Es una interrupción en dos turnos sin
solapamiento. El cambio conjunto de locutor y destinatario impide atribuir
el efecto a una de esas variables por separado.

### Señal y controles

- Piper CPU con un hilo, tiempos de las voces de ajuste, ruido interno
  y ruido de duraciones en cero. Validar pesos y configuraciones con
  `name_controls.voice_hashes` antes y después. Usar `corpus.render`
  sobre cada segmento y conservarlo completo tras su remuestreo y recorte
  habituales. La división explícita entre segmentos limita la naturalidad
  de la prosodia. Los intervalos indican segmentos sintéticos, sin asumir
  anotaciones fonéticas ni tiempos de VAD.
- PCM mono a 16 kHz, 1.280 muestras por trama. Semilla `910000 + 3*par + voz`.
  Mismo ruido, perfil, fase y longitud total dentro del par. Dejar 30
  tramas más `320*(semilla % 4)` muestras antes del segmento más temprano.
  Colocar el segmento común tras el mayor prefijo y la pausa, o al comienzo
  si el contraste lo sigue. Completar hasta la trama que cubre el final
  más tardío y sumar 66 tramas. Un prefijo ausente queda reemplazado por
  ambiente. No cambiar la ganancia de la parte común al añadir una frase.
- RMS objetivo por segmento 0,055 y 0,016, con pico directo limitado
  a 0,50. Lejos añade las reflexiones de `corpus.mix` a 27, 58 y 110 ms
  con factores 0,31, −0,18 y 0,10. Generar ruido gaussiano PCG64 filtrado
  con 32 coeficientes `0.82**k`, desviación 0,00055 y 0,0017. Redondear a
  S16. Rechazar silencios de síntesis, saturación, tramas repetidas no
  vacías dentro de cada WAV y ondas duplicadas. Comprobar igualdad exacta
  fuera del contraste y su posible eco, incluidos los segmentos comunes.
  La pausa mínima supera el último eco.
- Ningún dato acústico llega a Git. El generador escribe exclusivamente
  una carpeta externa nueva de nombre `qc1` o con prefijo `qc1-`. Mantener
  capturas, reconocimientos y resultados en carpetas hermanas. Perder la
  huella externa de la generación impide verificar la identidad del lote.

### Contrato y comparación

El identificador `tune-91-NNN-G` reserva 91 para QC1. NNN con tres cifras
es `2*(3*par + voz) + rol` y G el perfil. Los índices nacen en cero
en el orden par, voz, perfil, rol. Perfil 0 cerca y 1 lejos, rol 0 pedido
y 1 control. `split=tune` sólo transporta el banco por el ensayo Rust.
Exigir `suite=qc1`, la matriz completa y la huella del lote. No unirlo
con resultados históricos de ajuste.

El generador escribe 288 WAV, `manifest.jsonl` de esquema
`nexa-synthetic-v1` compatible con `measure.check_case` y `run.json`.
Cada fila incluye `pair`, `paired_id`, `family`, `role` (`request` o
`control`), `voice_index`, `profile`, `focus_expected` del pedido,
`expected` del miembro y `addressed` para el contenido de la petición.
Una mención inicial `named` puede coexistir con otro destinatario.
Los intervalos `shared` y `contrast` son pares de muestras absolutas
[inicio, fin) de señal directa. `contrast` es nulo si falta el segmento.
`onset` y `end` delimitan todos los segmentos directos de la onda.

Vincular por SHA-256 guiones, fuentes, pesos, configuraciones y versiones
de ejecución, las ondas al manifiesto y el manifiesto a `run.json`.
Registrar fuera del banco la huella de este último antes de evaluar.
Comprobar los mismos insumos antes de cada comparación. Ejecutar captura
habitual y candidata sobre los mismos WAV, leer sus recortes con el
reconocedor de laboratorio y enviar únicamente lecturas sintéticas al
simulador de Brain.

Comparar por ID y por par las detecciones, publicaciones, entregas
múltiples, cobertura del contraste, lectura del nombre, admisiones,
llamadas al modelo, consultas respondidas, efectos, confirmaciones y
aclaraciones. Separar controles dirigidos, citas y terceros. Registrar
transiciones ganadas y perdidas también en el control compañero de cada
pedido recuperado. Una activación en un control con «Nexa» audible
cuantifica exposición, sin demostrar una operación accidental. No aceptar
promoción con efectos indebidos, duplicados o respuestas indebidas a
consultas. Desglosar por familia, voz y perfil. Los 24 guiones con
repeticiones de voz y ambiente impiden tratar las 288 ondas como muestras
independientes o inferir una tasa por hora de la casa.

## Reproducción en Linux

Desde el checkout limpio de KZA usado para generar el banco, usar el
entorno Python del laboratorio y una ruta real `L` fuera de Git. Preparar
una salida hermana nueva. Mantener la huella inicial fuera del banco.

```bash
set -euC
umask 077
QC=tests-v2/voice_lab/pair_challenge.py
B="$L/qc1-bank"
R="$L/qc1-evidence"
mkdir -m 700 "$R"
python -B "$QC" --voices "$L/assets/voices" --bank "$B" > "$R/pins.json"
PIN=$(python -B -c 'import json,sys; print(json.load(sys.stdin)["run_sha256"])' < "$R/pins.json")
python -B "$QC" --bank "$B" --verify "$PIN"
python -B "$QC" --bank "$B" --verify "$PIN" --voices "$L/assets/voices"
```

El JSON de salida contiene `suite`, `cases`, `manifest_sha256` y
`run_sha256`. Al importar el módulo, `cases, meta = pair_challenge.validate(
Path(bank), pin)` devuelve las filas en orden, indexadas por ID, y el
recibo verificado con `manifest_sha256`. No usar como ancla una huella
recalculada del directorio que se pretende verificar.

Con `--verify` se comprueban el recibo, fuentes, inventario exacto,
huellas de WAV, matriz, etiquetas, posiciones, intervalos comunes y
coincidencia del ambiente fuera del contraste y sus reflexiones. Este
paso sólo necesita las ondas congeladas, el código y NumPy. Agregar
`--voices` exige además los mismos activos de Piper y versiones registradas,
regenera el lote en memoria y compara la huella de todo el manifiesto
incluidas las 288 huellas de WAV. Ninguna verificación escribe en el banco.

Para una captura nativa de referencia usar un entorno sin otras variables
`NEXA_LAB_*`. El ensayo existente comprueba la geometría de cada WAV y
su SHA-256. Esta primera ejecución no requiere caché.

```bash
ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so" \
NEXA_LAB_BANK="$B" NEXA_LAB_MODELS="$L/assets/models" \
NEXA_LAB_CAPTURE="$R/reference.jsonl" NEXA_LAB_THRESHOLD=0.40 \
cargo test --locked --offline -p nexa-audiod --features hardware \
  --test voice_lab -- --ignored --exact synthetic_capture
python -B "$QC" --bank "$B" --verify "$PIN"
```

Cada captura debe contener exactamente las 288 entradas en el mismo orden,
con ID y huella iguales a las del manifiesto, incluidos los casos sin
publicaciones. Para cada candidato guardar aparte sus parámetros, huellas
de modelos, versión de los ejecutables y resultados. El generador termina
en el banco. El ASR, los recibos y la evaluación de efectos corresponden
a las herramientas del laboratorio. La captura acelerada consulta el fin
de frase al cerrar cada WAV. Requiere una medición distinta para saber
qué evidencia estaba disponible a los 250 ms en vivo.

## Reutilización de la misma inferencia

En `db521d65` se generaron los 288 WAV con Piper en Linux. Una segunda
síntesis completa coincidió bit a bit. Se registró en la prueba
`hardware,voice-lab` únicamente este manifiesto de 288 entradas.

- SHA-256 de `manifest.jsonl` `9d7a376bf9e82b86b55bd4c3fd0dfa3c9a8e245e7b48fdea71b88ad1b0ef952a`
- SHA-256 de `run.json` de generación `23ce353ddc3d05f900110713f21e133c68a759b289bfec1e2b56fcb50800ad11`

Para comparar las tres capturas, usar el [protocolo de caché](INFERENCE_CACHE.md)
con `NEXA_LAB_BANK="$B"`. Escribir una única vez con banco, umbral 0,40,
P12 a 0,90 y sin demoras. Conservar la huella externa y leer en tres
pasadas independientes. Para la habitual retirar la sonda y su mínimo.
Para H90 mantener ambos parámetros. Para la subordinada agregar
`NEXA_LAB_PROBE_SUBORDINATE=1` a H90. Comprobar la huella de la caché
antes y después, las tres trazas comunes y los recortes habituales.
El verificador Parakeet se vuelve a ejecutar. La etiqueta de transporte
`tune` no habilita el uso de QC1 como banco de ajuste ordinario.
