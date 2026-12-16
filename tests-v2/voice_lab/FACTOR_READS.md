# FA1-R · Lecturas factoriales de Turbo en cortes sintéticos

Estado propuesto, prerregistro del productor antes de programar o medir. Base
`27f1f280c3f4492b95457845616be68c59971ade`. Sólo laboratorio sin acciones.
La segunda lectura de archivo para pedidos cambia conjuntamente el relleno,
el modo y las pistas (`archive/mod.rs:789–813`). Para estimar cada diferencia
y sus interacciones se necesita observar las ocho variantes sobre cada mismo
intervalo. Una lectura rechazada por calidad puede obedecer al filtro aplicado.
Este productor conserva también sus resultados vacíos o de baja puntuación.
No selecciona una lectura, no puntúa ni cambia ningún filtro.

## Entradas y diseño fijado

1. Regenerar por `spanish_inputs.load(root, split)` los bancos de SI1 en orden
   tune, guard, holdout. Son 348, 576 y 280 ondas, respectivamente, con 348,
   601 y 281 cortes. Incluir cada onda, incluso sin cortes, y todos los cortes
   cronológicos, incluso sin detección. Se usan sólo el inventario y los
   intervalos de SC1. Ninguna inferencia de SC1, reserva ciega, pista elegida
   por etiqueta, grabación privada, red ni llamada a servicios.
2. Convertir cada mono S16LE de 16 kHz a F32LE dividiendo por 32768. Sin
   normalización adicional, recorte ni concatenación. Clave binaria `pvh`
   de `000` a `111`. Con p=1 anteponer y posponer 4000 muestras cero cada
   lado (16 000 bytes F32, 250 ms por extremo). Con v=1 activar únicamente
   `vad_filter` de Faster Whisper, y con h=1 enviar el literal fijo
   `recognize.HINTS` a toda clase de onda. En cero se omite la intervención.
   Conservar huellas de ambas entradas y comprobar su inmutabilidad.
3. Un solo Turbo local validado por `solo_island.weights`, CUDA 0 FP16,
   dos hilos CPU y un trabajador. `whisper_slot.transcribe_blocking` del
   checkout limpio, español, haz 5, sin prompt, temperatura 0, opciones del
   trabajador sin sobreescritura. Fijar versiones y registrar las huellas de
   código, pesos y VAD empaquetado. Conservar el texto del trabajador y los
   tres puntajes tras redondear cada agregado una vez a F32 y promoverlo a
   float de Python como en los campos 2–4 de `nexa/v1/ml.proto`.
   No imponer el filtro del archivo ni confundir este experimento con la
   reproducción del planificador, gRPC, el detector o la respuesta doméstica.
4. Exactamente ocho lecturas medidas por corte, 9840 en total. Para el corte
   k desde cero dentro de cada banco, sumar k módulo 8 a cada elemento de
   `(0,1,7,2,6,3,5,4)` y convertir a binario de tres dígitos. Es un diseño
   de Williams. Cada ocho cortes, cada brazo ocupa cada posición una vez y
   cada par ordenado distinto aparece una vez como vecinos dentro de un corte.
   Los últimos grupos parciales se conservan. No se pide otra lectura tras
   un resultado desfavorable. Antes de cada banco se calientan `000` y `111`
   con un segundo sintético de ceros fuera de la serie.
5. Medir por llamada tiempo de pared, CPU del proceso y milisegundos del
   trabajador. Separar carga y calentamiento. Informar RSS máxima del proceso,
   memoria de GPU muestreada y presupuesto observado. Comprobar GPU 0 antes
   de cargar, después de cargar, al calentar, cada 20 lecturas y al
   terminar el banco.
   Exigir antes del constructor 4096 MiB libres, utilización menor que 30 %
   y temperatura menor que 77 °C para dejar espacio a la carga.
   Si la memoria libre cae por debajo de 1350 MiB, la temperatura llega a
   79 °C o falta la medición obligatoria, abortar el banco en curso. Las
   muestras no garantizan cobertura de picos entre controles.

## Compatibilidad fijada antes de la implementación

Se concreta el formato de transporte para la evaluación independiente y el
margen inicial de carga previo a toda medición. Se fijan Faster Whisper 1.2.1,
CTranslate2 4.9.1, NumPy 2.5.5, ONNX Runtime 1.32.0, tokenizers 0.23.3,
av 19.1.0, soundfile 0.14.0 y psutil 7.2.2. El esquema y la etiqueta FA1-R
distinguen estas lecturas del ensayo FA1 de alineamiento de prefijos.

## Conservación y rechazo

Directorio nuevo de salida bajo la raíz de laboratorio fuera de Git. Un
archivo canónico por banco completo, sin PCM, con cada intervalo identificado,
orden de ejecución, texto sintético, puntajes, mediciones y procedencia.
Entregar el SHA-256 de cada archivo al cerrar el banco. Reanudar sólo desde
el prefijo completo autenticado con sellos externos y entorno coincidente,
sin mezclar lecturas parciales. La repetición de un banco descartado requiere
una nueva ejecución explícita. Para leer en CPU exigir el sello externo,
regenerar las entradas y validar fuente, pesos, estructura, orden y valores
finitos. Rechazar sustituciones, archivos extra y fallas del motor. El sello
no prueba que el motor acierte ni que una transcripción sea una orden.

La API `run(root, out)` devuelve los sellos por banco. `load(root, out, split,
seal)` devuelve casos, observaciones y metadatos. Observaciones conserva en
orden todas las claves de casos con listas de cortes. Cada corte contiene
las ocho claves, cada una con sólo `text`, `compression_ratio`, `avg_logprob`
y `no_speech_prob`. Los tiempos siguen la misma grilla en `meta["timings"]`.
Los sellos autentican los resultados íntegros, incluidos los tiempos variables.
El análisis de resultados queda separado del productor.

## CLI reproducible

Desde el checkout limpio, como `yo`, con `L` igual a la ruta absoluta de
la raíz del laboratorio y el Python del entorno de laboratorio. La raíz y
el destino deben estar fuera de Git, sin enlaces. El destino es un hijo
directo nuevo cuyo nombre comienza con `fa1-`.

```sh
F=tests-v2/voice_lab/factor_reads.py
O="$L/fa1-rc38fa1r1"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nice -n 10 python -B "$F" run "$L" "$O"
```

Cada línea de salida estándar da el banco y el SHA-256 del archivo
`$O/<banco>.json` ya publicado. Conservar los sellos por separado. La API
`run(root, out)` también devuelve el diccionario de sellos. La comprobación
no acepta como prueba de integridad un sello leído del archivo a validar.
Con los tres sellos externos en las variables indicadas se puede comprobar
cada banco sin CUDA, en el mismo entorno y con las mismas fuentes, activos
y entradas de SI1. En lectura se admite un commit posterior que conserve
los scripts fijados y permita añadir el evaluador.

```sh
CUDA_VISIBLE_DEVICES= python -B "$F" verify "$L" "$O" tune "$SHA_TUNE"
CUDA_VISIBLE_DEVICES= python -B "$F" verify "$L" "$O" guard "$SHA_GUARD"
CUDA_VISIBLE_DEVICES= python -B "$F" verify "$L" "$O" holdout "$SHA_HOLDOUT"
```

Para una interrupción después de tune, repetir el comando de producción
con `--resume "$SHA_TUNE"` al final. Si guard también quedó completo, usar
`--resume "$SHA_TUNE" "$SHA_GUARD"`. Si el directorio quedó vacío, usar
`--resume` solo. La API recibe esa lista en `resume=`. Conservar el mismo
commit y entorno para reanudar. El archivo de un banco completo nunca se
sobrescribe. Sin los sellos anteriores se requiere un nuevo destino.

La huella de bytes de `silero_vad_v6.onnx` está anclada en
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`.
Las muestras de GPU en `meta["cost"]` son ternas de MiB libres, temperatura
en °C y utilización porcentual en GPU 0. `loading` se registra sólo cuando
se carga el motor. `gpu_samples` contiene una observación tras calentar,
una cada 20 llamadas y otra al cierre. `process_gpu_mib` estima por separado
la asignación del proceso cuando está disponible. Un valor ausente en esta
serie opcional nunca sustituye el control de margen. `peak_rss_kib` es el
máximo de RSS del proceso Linux hasta ese banco. Los tiempos por lectura
son `wall_ms`, `cpu_ms` y `worker_ms`. Excluyen la preparación de la vista
y las consultas de recursos. El tiempo total de la serie sí incluye las
comprobaciones intermedias y excluye la carga y el calentamiento.
