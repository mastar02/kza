# RW18-B · Coste de repetir el silencio inicial del detector

El ensayo mide el detector de activación sobre señales generadas en memoria.
Compara la ejecución completa con la reutilización de las filas de silencio
artificial al principio de cada vista. No incluye Whisper, VAD, CTC, captura,
colas ni RPC. Sus tiempos describen este proceso de laboratorio. No estiman
cuánto tarda Nexa en responder ni autorizan cambios en producción.

## Ejecución en Linux

Usar un checkout limpio, el entorno de Python de nexa-ml con NumPy y
ONNX Runtime para CPU y una raíz de laboratorio `$L` absoluta, externa al
checkout y sin enlaces. La única entrada de la CLI es esa raíz. Debe contener
`assets/models/wakeword/{melspectrogram,embedding_model,nexa}.onnx` y
`assets/review-models/probe-12.onnx`. No se leen WAV ni se aceptan salidas,
semillas o modelos por argumento.

```sh
python -B tests-v2/voice_lab/wake_warmup_time.py "$L"
```

La salida estándar contiene un único JSON agregado. Una medición completa
sale con código 0 incluso si `passes` es falso. Los argumentos incorrectos
devuelven 2. Ante una preparación inválida o una lectura incompleta, el
programa devuelve 1 y emite un motivo fijo por stderr. No escribe informes.

Se oculta CUDA y se limita a un hilo cada biblioteca de cálculo del proceso
antes de importar NumPy y ORT. `_Models.open` comprueba las cuatro huellas y
carga una sola vez las sesiones CPU. Se exigen un hilo intraoperador y uno
interoperador. La referencia `full` comparte esas sesiones con `fast` mediante
`replace(fast, _reuse_warmup=False)`. Cada vista reinicia su propio historial.
Registrar el JSON completo con las versiones, huellas del código, protocolo,
biblioteca ORT, modelos y secuencias de señales para poder repetir el ensayo.

## Paridad fuera del cronómetro

La semilla es 18121926. Para cada una de las 16 longitudes de `edge_samples`,
de 1 a 192.000 muestras, generar silencio, ruido uniforme y un tono modulado
a 16 kHz en f32. Se incluyen los bordes de 480, 1.280 y 12.800 muestras y los
máximos de siete y doce segundos. Se comparan las tasas 10, 11 y 12 décimos.
La primaria usa las tres y P12 sólo la original. Se conservan los 30, 33 y
36 bloques iniciales y las colas de la receta del trabajador.

Las 144 vistas contienen 10.362 pares de vectores de 96 valores. Se comparan
todos los bits de cada f32 y se cuentan las diferencias de valores y vectores.
Se comparan también 192 pares de máximos y sus primeros índices. Los contadores
envuelven sólo las sesiones de mel y embedding durante esta fase. Deben pasar
de 20.724 a 12.804 llamadas, con 96 de mel y 69 de embedding evitadas por
recorte de tres vistas. Un recuento incompatible invalida el ensayo.

## Tiempo y criterio de descarte

Se retiran los contadores antes de medir. Las dos rutas reciben una lectura
de calentamiento por modo sobre ruido de 32.768 muestras. El modo `signal`
ejecuta `evaluate` y `review` ejecuta `evaluate_with_rates`. Se mide cada
lectura completa sin recortarla por un límite de servicio.

Cada modo usa ocho longitudes distintas de las de paridad, tres familias
de señal y tres réplicas con semillas desde 18122926. Las réplicas de
silencio son idénticas. Los 72 casos se barajan con semilla fija y se
repiten en cuatro bloques. Ambos brazos reciben el mismo arreglo de sólo
lectura. Se alterna cuál va primero y se invierten el orden de modos y el
de cada pareja entre bloques. Hay 288 pares por modo y 1.152 lecturas
medidas. Las repeticiones no son observaciones independientes de voz.

Sólo la llamada al detector queda entre las lecturas de `perf_counter_ns`
y `process_time_ns`. La síntesis, las huellas, el control de mutaciones y
el contraste de resultados quedan fuera. Se informan p50, p95 y p99 por
rango superior en ms para cada ruta y para la diferencia pareada
`fast − full`. Una diferencia negativa favorece a `fast`. Los máximos de
RSS en KiB al cargar y al finalizar corresponden al proceso compartido.

Descartar la mejora si cambia un vector, máximo o índice, incluida cualquier
diferencia en los resultados cronometrados. Además, exigir en cada modo
un ahorro de al menos 5 % tanto de CPU acumulada como de tiempo de pared
acumulado, p95 de pared sin aumento y reducción simultánea de CPU y pared
en al menos tres bloques. El p99 y el RSS quedan como diagnósticos.
