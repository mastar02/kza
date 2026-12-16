# RW6 · Tiempo y CPU de la relectura privada

Protocolo sintético de laboratorio fijado sobre `79ec300a`. La pregunta es
si variar únicamente `cpu_threads` de Large v3 INT8 merece otro ensayo.
Ningún resultado cambia los permisos, la revisión o el servicio.

## Muestra y orden

Usar exclusivamente los 348 WAV sintéticos de ajuste y su captura
`rc25pre2-cur-tune/capture.jsonl`, SHA-256
`29e98e63f94eef0905126e69291c727ada54a5fc6b7e2c68fedf270969bb63f2`.
Hay 62 pedidos y 11 controles publicados, 44 por primaria y 29 por
secundaria. Seleccionar antes de decodificar. Por separado en cada
estrato, ordenar por duración del intervalo entregado y desempatar por
orden del manifiesto. Para i de 0 a 7, tomar la posición desde cero
`(i * (n - 1) + 3) // 7`. Intercalar el pedido i y el control 7−i.
Calentar con el primer pedido publicado del manifiesto que no haya sido
seleccionado. Sin relleno, recortes alternativos ni filtros por resultado.

* Dos pasadas completas con los mismos 16 cortes y una carga nueva por
  configuración. Primero 4, 2, 6, 8 hilos. Luego 8, 6, 2, 4 hilos e
  invertir también el orden de las 16 llamadas. Ejecutar los ocho procesos
  secuencialmente, un modelo, un trabajador y una llamada a la vez.
  Informar por separado carga y calentamiento de cada proceso.
* Linux sin CUDA, modo desconectado con pesos y tokenizador locales,
  nivel nice al menos 10 sin elevar la prioridad heredada, BLAS a un hilo.
  Usar el decodificador y la agregación de `whisper_slot.transcribe_blocking`
  con opciones REVIEW del checkout, español, haz 1, temperatura 0, sin VAD,
  contexto ni pistas. Excluir gRPC, cola, cancelación y repetición acústica.
  La carpeta de cinco archivos de `whisper-large-v3` debe coincidir con la
  huella conjunta de `signal_rpc.py` y la de `model.bin`.

## Registro y límites

Registrar el sello de código, paquete, entradas y calendario antes de la
primera carga y repetir la validación al terminar. Conservar SHA-256 del
PCM f32le y del texto UTF-8 exacto, las tres puntuaciones finitas y sus
huellas binarias en f64 y f32. Prohibido imprimir o guardar transcripciones
o muestras. La verificación exige la huella externa del informe, repite el
enlace a las entradas y recalcula las métricas sin ejecutar el modelo.

Por llamada cronometrar el intervalo del decodificador, CPU del proceso y
del hilo llamante, RSS antes y después y máximo acumulado del proceso.
Las diferencias de CPU de hilos presentes en ambos extremos son parciales,
cuantizadas por el reloj del sistema. Registrar altas y bajas sin TID. La
CPU del proceso es la referencia para el coste total y los núcleos medios
equivalentes por llamada. Resumir p50 como mediana, p95 por rango superior
y máximo. Separar la carga fría y el calentamiento de las 128 mediciones.

Comparar siempre contra los 4 hilos de la misma pasada, por corte. Comprobar
además la repetición de cada configuración incluida la referencia. Descartar
la alternativa si se observa cualquiera de estas condiciones.

* Texto o puntuaciones distintos en la comparación o repetición, incluida
  deriva del control. Comparación exacta en f64 y en la representación f32.
* En alguna pasada, mediana superior a 4200 ms o reducción inferior al 5 %
  frente al control, p95 de tiempo peor, o llamada medida de al menos 18 s.
* En alguna pasada, CPU acumulada superior al 105 % del control o p95 de
  núcleos medios por llamada mayor que 4,2.

Revisar también los límites absolutos del control en cada pasada. El orden
inverso reduce el sesgo de orden, pero no reproduce la contención de un
servidor ni garantiza un coste sostenido. La paridad tampoco mide acierto.

## Ejecución

Desde un checkout limpio, con el entorno del laboratorio y una carpeta
absoluta externa a Git. El primer comando verifica los insumos sin inferir.
El segundo imprime el sello previo y al final el SHA-256 del archivo nuevo.
El tercero solo verifica y vuelve a imprimir esa huella.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/workers/nexa-ml/src"
P=tests-v2/voice_lab/review_perf.py
nice -n 13 python -B "$P" "$L" "$L/rc42rw6.json" --preflight
nice -n 13 python -B "$P" "$L" "$L/rc42rw6.json"
python -B "$P" "$L" "$L/rc42rw6.json" --verify "$SHA"
```
