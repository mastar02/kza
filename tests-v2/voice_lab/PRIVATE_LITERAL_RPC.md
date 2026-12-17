# WN10-D · Comparación local por el socket de revisión

Protocolo experimental del 17 de diciembre de 2026, previo a la corrida.
Sólo usa las 2.567 ventanas sintéticas de [WN10](PRIVATE_LITERAL.md). Mide
el coste y la conservación de la respuesta al pedir una medición adicional.
No aporta autorización, validación ciega, precisión de la casa ni decisiones
sobre dispositivos.

## Selección y orden fijos

Reconstruir las dos pasadas de WN10-R del productor
`a23ac79c337de88a79fa7767fc93b3fd87e87140` con los SHA externos del
índice y de cada recibo, la procedencia congelada, el entorno numérico y
el cotejo de masas y votos de ambas réplicas. No modificar el productor.
Seleccionar por banco, ordinal y cantidad de muestras. El selector no
recibe votaciones, texto, picos, aciertos ni tiempos de inferencia.

Tomar 28 ventanas distintas. Dentro de cada grupo ordenar por longitud
ascendente y desempatar por ordinal de la fuente. El cuantil k/d usa el
índice entero inferior de (n − 1) × k/d, desde cero.

- En BA15 tomar la más corta y la más larga de cada una de las cuatro
  fórmulas literales de referencia. Corresponden a los pedidos de índices
  0, 4, 6 y 7 según WN9.
- En WN4-V tomar la más corta y la más larga de los pedidos de apagado
  de la luz y del escritorio por separado.
- En cada uno de esos bancos tomar una ventana de cada control de
  negación, cancelación, cita, nombre parecido y nombre omitido. Usar
  el primer cuartil en BA15 y el tercero en WN4-V. Informar cuántas
  abstenciones efectivas había, sin cambiar la selección para buscarlas.
- Sumar seis ventanas de FJ1 en los cuantiles 0/5 a 5/5, incluidos los
  extremos. Si falta una posición, detener la prueba.

Ordenar los seleccionados por SHA-256 de la codificación canónica de
`["wn10-d", banco, ordinal]` de hybrid_run. En un solo proceso y socket
privado ejecutar primero A y B sobre la primera ventana para medir el
arranque. Dejar este par separado. Luego medir los 28 pares alternando
AB y BA desde AB. No repetir un fallo ni excluirlo del denominador.
Identificar la primera carga efectiva del modelo opcional aunque ocurra
después del par inicial.

## Comparación y descarte

A y B pasan los mismos bytes F32LE sin modificar a REVIEW local en
castellano, haz 1, sin pistas ni GPU. Ambos piden el replay de base y
sus dos velocidades. Sólo B pide la comparación literal. Usar Large v3
INT8 CPU, OWW y P12 locales y el lector de caracteres WN10. Mantener los
18 s del RPC, los 2 s compartidos de replay, 100 ms de margen y 900 ms
máximos para la evaluación adicional. Cronometrar por separado el RPC,
el replay del servidor y el evaluador, distinguiendo entrega y cómputo.
El coste de pared incluye planificación y carga de modelos. La caché
del sistema operativo puede estar caliente.

Exigir para paridad dos respuestas a tiempo, con texto no vacío idéntico,
modelo y tres indicadores numéricos idénticos válidos, picos y cuadros
idénticos y completos para los tres replay, ausencia en A y par explícito
en B con receta, tamaño y clasificación exactos de la referencia. Una
abstención exige dos ceros presentes. La latencia del modelo se compara
como coste. Medir ausencias, respuestas inválidas y discrepancias
incluidos controles, plazos y resultados tardíos. Mostrar diferencia
pareada B menos A, percentiles de costes y cobertura por banco, orden
y clase de referencia. Sin paridad completa no se declara equivalencia.

Sólo se conservan la procedencia técnica, códigos cerrados, tiempos e
indicadores de igualdad o disponibilidad. Sin texto, huellas de texto,
picos, etiquetas por ventana, PCM ni rutas de usuario. La verificación
con el SHA externo vuelve a autenticar las entradas y reconstruye las
métricas sin abrir un socket ni ejecutar un modelo. Las comparaciones
en memoria sólo se pueden auditar con otra corrida independiente.

## Ejecución local

El protocolo anterior quedó fijado en `56e0d435`. Usar el checkout
integrado con el servidor WN10 y los bindings Python regenerados, como
usuario de laboratorio en Linux x86_64. Se necesita el mismo entorno
de WN10-R (Python 3.13.18, NumPy 2.5.5, ORT 1.32.0), gRPC y el
reconocedor local. El lector no ejecuta Git. Vincula por separado el
productor original y las huellas de las fuentes que ejecutan WN10-D.

`L` es la carpeta absoluta 0700 fuera de Git con `wn10-synthetic/`, los
dos lotes `wn9-ctc1/` y `wn9-ctc2/`, los dos recibos `wn10-review1.json`
y `wn10-review2.json` y los pesos ya comprobados. Usar las sumas externas
del índice sintético y de los dos recibos originales, en ese orden. Bajo
`assets/` se comprueban `char/`, `models/whisper-large-v3/`,
`models/wakeword/`, `models/vad/silero_vad.onnx` y
`review-models/probe-12.onnx`. El VAD sólo se verifica por la procedencia
anterior. No se carga ni se solicita al trabajador.

Desde la raíz del checkout, con el entorno Python seleccionado y las
variables de entrada fijadas por separado, ejecutar en Bash.

```bash
export PYTHONPATH="$PWD/workers/nexa-ml/src" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
args=("$L" --inputs "$INPUT_SHA" --reviews "$REVIEW1_SHA" "$REVIEW2_SHA")
python tests-v2/voice_lab/private_literal_rpc.py "${args[@]}"
```

El comando crea sólo `$L/wn10-rpc.json` en 0600, se niega a sustituir
un archivo y muestra únicamente su SHA-256. Guardar la suma por
separado. Para reconstruir el informe con ese mismo entorno y un valor
externo de `RPC_SHA`, ejecutar el comando siguiente.

```bash
python tests-v2/voice_lab/private_literal_rpc.py "${args[@]}" --verify "$RPC_SHA"
```

La salida exitosa indica integridad del ensayo. Consultar `all_equal`
para la paridad estricta. `startup` presenta el primer par, `series` los
28 pares posteriores y `by` sus cortes por banco, orden y clase de WN10-R.
Cada partición tiene su propio denominador. Los tres cortes se superponen.
Los indicadores `same` separan igualdad, cambio y comparación imposible.
La salida del evaluador nativo (`native_returned`) puede no llegar al
cliente. `literal.match` indica entrega del mismo par de enteros que en
WN10-R, mientras que `parity` además exige todo el contrato y los plazos.

En `costs_ms`, el tiempo de RPC incluye todos los intentos. Los demás
percentiles usan sólo relojes disponibles y cada diferencia usa los
dos extremos del mismo par. `complete_costs_ms` limita el cálculo a
pares con paridad completa. `native_cold_ms` y `native_warm_ms` clasifican
cada llamada por la presencia real de una sesión al entrar. El tiempo
nativo contabiliza hasta el retorno aunque haya vencido el RPC. El
reloj del replay tiene resolución de milisegundos enteros. La variación
de los tiempos incluye carga y planificación compartidas de la máquina.
