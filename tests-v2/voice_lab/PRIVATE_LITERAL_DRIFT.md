# WN10-E · Deriva en los tres niveles de la comparación literal

Análisis posterior al primer contraste WN10-R del 17 de diciembre de 2026.
Se observaron diferencias en 2, 1 y 0 decisiones sintéticas a los pisos
0,0001, 0,01 y 0,1 respectivamente. Esos conteos no se usan para elegir
entradas ni como condición de validación. Un mismo recorte puede cambiar
en más de un piso. Se conservan las reglas de [WN9](WAKE_LITERAL_TRANSFER.md)
y [WN10](PRIVATE_LITERAL.md), sin elegir una banda nueva. El análisis no
habilita ninguna acción ni modifica la revisión de la casa.

## Entradas y alcance

- Reconstruir ambas lecturas directas del productor `a23ac79c` sobre las
  2.567 ventanas, cotejando procedencia, orden, muestras y matrices
  autenticadas de WN9, las masas obtenidas a matriz constante y los dos
  pares de enteros por ventana. Usar el entorno numérico de WN10-R.
- Reconstruir las posiciones originales de BA15 y WN4-V con los recibos
  de WN5 y WN6. En FJ1 usar la matriz de etiquetas de los manifiestos
  firmados y sólo la geometría de WN8, comprobada también contra la
  huella de inventario de WN7. El campo llamado `wn6` en WN8 corresponde
  a otra red y queda excluido. WN7 sólo guardó los resúmenes y las huellas
  de decisiones individuales. Se excluyen las comparaciones por voto
  de WN6 y el brazo condicionado a su acuerdo en los tres bancos.
- Recalcular todos los contadores independientes de WN6 de los tres
  niveles en los dos recibos de WN9 antes de aceptar los contrastes.
  El denominador completo incluye 2.740 entradas. El original conserva
  las 173 ausencias de ventana, los recortes parciales y todos los
  controles. La cuadrícula de FJ1 ya formó parte de WN9. No se abre
  reserva ciega ni se releen archivos WAV.
- Sólo donde difiere el par de enteros repetir el lector real de WN10
  en CPU. En cada sentido abrir un lector independiente, medir y hacer
  otra pasada por la misma sesión ONNX con el acondicionamiento WN6.
  Exigir igualdad con los dos recibos para clase y banda y entre las dos
  repeticiones nuevas para la huella de la matriz float32 y las masas.
  Las matrices nuevas se reducen en memoria. Los recibos previos de
  WN10-R no permiten probar igualdad de valores internos anteriores.
- Para las demás ventanas, la misma clase y banda garantizan los mismos
  resultados de las tres reglas. Sólo para recontar decisiones se usa
  ese resultado de WN9. No se estima que las matrices o masas sean
  idénticas ni se extrapola al diagnóstico a 0,000001 que WN10 no envía.

## Lectura

`slot` es el índice global entre las ventanas cerradas, `position` es
la posición original del banco. Ambos empiezan en cero. Cada cambio
incluye la clasificación sintética, el control o fórmula, la cobertura
del recorte y las cuatro masas absolutas en el orden encendido de luz,
apagado de luz, encendido de escritorio y apagado de escritorio. Se
muestran por separado la diferencia de pico al piso inclusivo y el
margen frente a cuatro veces la suma de las restantes, estrictamente
positivo. Un empate no identifica una clase ganadora.

`predicates_changed` registra todos los cambios de piso, dominancia o
ganador de cada caso. `introduced` y `removed` indican qué contadores
del protocolo varían en esa entrada. `changes` permite detectar una
pérdida individual aunque haya otra ganancia. `rules` incluye el veto
original y el recalculado de cada piso. `requires_analysis` preserva
el indicador de WN10-R para una discrepancia a 0,01 o 0,1. El informe
no cambia el descarte anterior. El contraste entre entornos observados
incluye versión de bibliotecas, configuración, tratamiento numérico y
ejecución. No identifica por sí solo la causa de la diferencia.

## Ejecución

Usar la raíz absoluta 0700 del laboratorio fuera de Git, con los dos
recibos `wn10-review*.json`, las entradas de WN10-R, `wn5-transfer*.json`,
`wn6-transfer*.json`, `wn7-transfer*.json`, `wn8-transfer1.json`, los
recibos `wn9-literal*.json`, ambas cachés `wn9-ctc*`, los tres manifiestos
de FJ1 y los activos comprobados de WN10-R. Correr desde el checkout
integrado con el entorno de WN10-R en Linux x86_64.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/workers/nexa-ml/src"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=("$L" --inputs "$INPUT_SHA" --reviews "$REVIEW1_SHA" "$REVIEW2_SHA")
python tests-v2/voice_lab/private_literal_drift.py "${args[@]}"
```

Crea únicamente `$L/wn10-drift.json` con modo 0600 sin sobrescribir y
devuelve el SHA-256. Guardar la suma por separado. Verificar con la
misma fuente y el mismo entorno. La verificación repite las inferencias
sobre las discordancias invirtiendo el orden de las pasadas y exige un
recibo idéntico byte a byte.

```bash
python tests-v2/voice_lab/private_literal_drift.py "${args[@]}" --verify "$DRIFT_SHA"
```
