# WN13-R · Dos lecturas CPU de las entregas BA15

Ensayo sintético de laboratorio sobre las 521 posiciones GR5 congeladas en
[WN13-I](LITERAL_DELIVERY_INPUTS.md). Mide repetibilidad por posición y coste
del lector de [WN10](PRIVATE_LITERAL.md). No habilita decisiones de la casa,
entrenamiento ni promoción. Las dos pasadas reutilizan exactamente las mismas
ondas. La segunda invierte el recorrido, por lo que no es validación independiente.

## Ejecución

Desde la raíz de la revisión de medición limpia, con Python 3.13.18, NumPy
2.5.5, ORT 1.32.0 en Linux x86_64 y el proveedor CPU (dos hilos intra, uno
inter). Usar el directorio privado absoluto de WN13-I de modo 0700, fuera de
Git, con el catálogo, el índice y los dos bancos originales. El lector abre
los pesos locales en `$L/assets/char` al procesar la primera entrada elegible
y valida los bytes de `model_int8.onnx` y `vocab.json`. Cada réplica arranca en
un proceso nuevo. No se da permiso de red ni se abre un servicio.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/tests-v2/voice_lab:$PWD/workers/nexa-ml/src"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
IN=04674dbe628ad72a15fe27eaa39531c12c3d8c044247c250f218f4213718899d
R1=$(python -BsuP -m literal_delivery_run "$L" --inputs "$IN" --replica 1)
R2=$(python -BsuP -m literal_delivery_run "$L" --inputs "$IN" --replica 2)
python -BsuP -m literal_delivery_run "$L" --inputs "$IN" --verify "$R1" "$R2"
```

Cada réplica crea exclusivamente `wn13-review1.json` o `wn13-review2.json`
en `$L` con modo 0600 y devuelve su SHA-256. Guardar los dos sellos y el
SHA de Git de la medición por separado. La verificación desde la misma
revisión reconstruye ambos recibos completos en memoria y escribe un resumen
JSON canónico en la salida estándar. No carga ORT ni sobrescribe archivos.

## Criterio de medición

Cada fila lleva posición de base cero, SHA-256 del PCM, muestras, voto,
nanosegundos de pared y de CPU del proceso. Sigue el orden de ejecución.
Solo se evalúan de 5120 a 112000 muestras inclusive. Fuera del intervalo los
últimos tres valores son nulos. Dentro del intervalo, una lectura ausente o
incoherente invalida la medición. El voto `[0,0]` registra abstención. Los
demás son las clases 1 a 4 y bandas 1 a 3 del lector congelado. Ningún
recibo contiene PCM, referencias lingüísticas o transcripciones.

La primera lectura elegible incluye carga y verificación del modelo.
Los percentiles calientes excluyen esa lectura. Se cronometra
`LiteralProbe.evaluate` sin límite impuesto, fuera de colas y de RPC.
`over_900` y `over_1600` cuentan excesos estrictos de tiempo de pared
en milisegundos usando valores enteros en nanosegundos. `at_least_*`
incluye también las igualdades. Se publican para el total y las calientes.
El coste de CPU agrega todos los hilos y el máximo de RSS es del proceso
completo. No se infiere una entrega a tiempo por el servicio.

Una discordancia de clase o banda conserva los dos votos en `changes` con
su posición GR5 y activa `blocked_by=["order_drift"]`. La ejecución de
verificación sigue siendo válida si la integridad se conserva. Un resumen
reconstruido diferente, una ventana alterada, otro productor o una divergencia
de fuentes invalida la comprobación.

## Lectura desde el productor histórico

Con el banco ya autenticado por `granite_inputs.inventory` en su entorno
histórico, importar desde la revisión nueva el módulo y sus fuentes de
WN13. Fijar `producer` al SHA de Git de 40 caracteres de las dos mediciones,
obtenido fuera de los recibos.

```python
from literal_delivery_run import verified

directa, inversa = verified(root, inputs_pin, (pin1, pin2), bank, producer=producer)
```

Devuelve dos listas en el mismo orden GR5. Cada celda contiene una tupla
de enteros `(label, band)` o `None` fuera de rango. El cotejo reconstruye
la asignación original del catálogo y el manifiesto completo a partir de
`bank.keys` y `bank.pcm`. Verifica los módulos portables por contenido y
las fuentes del lector en el checkout de WN13-R sin atribuirle la revisión
histórica de adquisición. No importa el trabajador, no requiere los pesos y
no vuelve a inferir. Un sello externo autentica el contenido observado.
Por sí solo no demuestra que la medición de tiempo sea genuina.
