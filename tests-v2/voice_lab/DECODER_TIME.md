# DT1 · Marcas de tiempo de Turbo en recortes sintéticos

## Protocolo previo a la implementación

**Propuesto** el 16 de diciembre de 2026 sobre
`6a24039335163fe177252a2bceba6771190d0641`. Hipótesis exploratoria:
prescindir de los tokens de tiempo durante la búsqueda puede recuperar
el inicio, la dirección y el cuerpo del pedido sin introducir órdenes
aparentes en frases de control. Se compara el efecto total de esa opción
de Faster Whisper. No se intenta separar su efecto en la búsqueda de
su efecto en la segmentación o en la agregación posterior.

### Datos y ejecución

Usar el inventario de [PHASE_REPEAT](PHASE_REPEAT.md) con los mismos
lectores, manifiestos y pines de `phase_repeat_inputs`. Son 977 recortes.
El resumen SHA-256 de los lectores Python heredados, incluido el worker,
es `c90aa5999e4e5c74874e9c872b523e0b58a205ace408f725866d6fa005a9846b`
(`nbest.fingerprint` sobre las entradas .py de los runners de ese lector
más `word_gap_signal.py` y `word_gap_score.py`). Se verifican fuentes,
pesos, parámetros, versiones, orden, identidades, cortes, etiquetas
y hashes del bloque antes de cargar el modelo y al terminar.

| Bloque | Conjunto | Recortes | Repetidos | SHA-256 de run.json |
| --- | --- | ---: | ---: | --- |
| tune | tune | 112 | 24 | `01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c` |
| validation | guard | 185 | 38 | `6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7` |
| validation | holdout | 152 | 32 | `f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc` |
| validation | controls | 528 | 106 | `86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62` |

Cada bloque es autónomo. El primero no abre los tres bancos restantes.
La validación sigue el orden de la tabla. No se ajustan parámetros entre
bloques. La primera reserva ya se usó en otras campañas. Quedan excluidas
la reserva ciega y toda grabación real. Un cambio de entradas, código,
entorno o protocolo invalida la comparación conjunta.

- Una carga por bloque de Turbo local FP16, GPU 0, dos hilos CPU,
  Faster Whisper 1.2.1 y CTranslate2 4.9.1. Usar directamente
  `whisper_slot.transcribe_blocking` con los parámetros de `plain`
  (español, haz 5, temperatura 0, sin VAD, contexto, sugerencias ni
  vocabulario). Verificar los argumentos efectivos del worker. En A
  invocar el método sin especificar `without_timestamps` tras comprobar
  que su valor por defecto es `False`. En B añadir exclusivamente
  `without_timestamps=True`. Verificar en cada respuesta el castellano
  y el valor efectivo de la opción. Mantener incluso una salida vacía.
- Calentar ambas condiciones con ceros de 16 000 muestras en orden A,B
  y de 48 000 en orden B,A. Excluir esos cuatro resultados del contraste.
  Para cada lectura, copiar el mismo mono a 16 kHz en la grilla S16/32768
  y verificar el SHA-256 F32LE antes y después. Sin recortes nuevos,
  relleno, rellamadas de rescate ni transformación acústica.
- Reiniciar el índice `i` en cero en cada conjunto. Recorrer el orden
  original de las publicaciones. A,B en índices pares y B,A en impares.
  Para cada paridad, seleccionar los primeros `ceil(N/10)` índices del
  conjunto de N filas ordenados por SHA-256 del ASCII `DT1/{split}/{i}`
  y después por índice. En esos 200 recortes, repetir el par en orden
  inverso, A,B,B2,A2 o B,A,A2,B2. Sólo las dos primeras lecturas puntúan.
  Son 2354 lecturas medidas, además de los calentamientos. No decidir
  por el mejor intento ni sumar réplicas como ejemplos independientes.

### Medidas y condiciones de rechazo

- Contrastar A → B y medir la deriva entre la primera lectura de archivo
  y A, entre A y A2 y entre B y B2. Comparar textos literales, palabras
  de `measure.words`, sentido, negaciones y las tres puntuaciones del
  worker, excluyendo tiempos de la igualdad. Las puntuaciones de A y B
  pueden responder a distinta segmentación. No se vota con ellas.
- Aplicar las métricas pareadas de `phase_repeat_score`, los vetos de
  `time_origin_score` y `word_gap_score.compare` sobre cada fila.
  Contar aciertos, ganancias y pérdidas de nombre inicial, primer token,
  verbo exacto, objeto, sentido inverso, ambas direcciones, texto y cuerpo
  íntegro. El cuerpo sólo elimina un «Nexa» inicial si aparece. Medir aparte
  pedidos con «apagá» como primera palabra del cuerpo, normalizada a
  `apaga`, y la combinación del nombre con esa palabra. Informar apagados
  y encendidos por dirección esperada y cambios A → B de una a otra.
- Sólo el primer recorte entregado por pedido suma aciertos. Conservar
  el denominador original, WER entregado y WER con omisiones. Desglosar
  prefijos cortados, entregas adicionales, controles con y sin nombre,
  competidores, negaciones, citas, contexto perdido e intactos positivos.
  En controles dañados no hay texto completo esperado. Tampoco se
  convierten en aciertos de pedidos los positivos de control.
- Vetar además cualquier pérdida de cuerpo exacto o de «Nexa, apagá»
  esperado en primer pedido, pérdida de negación observada o indicio de
  cita, o pérdida de palabras previas a «Nexa» observadas en controles
  y publicaciones extra. Vetar en estos últimos toda nueva exposición
  de nombre inicial o de nombre con verbo de riesgo sin negación, excepto
  el control positivo intacto por su propio nombre. Contar pérdidas y
  exposiciones aunque se compensen en la suma.
- Sólo merece otro ensayo si en **cada** banco con pedidos, tune y
  holdout, suben estrictamente los textos exactos tanto globales como
  de apagado, el WER con omisiones no empeora y no hay vetos en los
  cuatro conjuntos. Exigir además en cada conjunto que A reproduzca las
  palabras y puntuaciones de archivo y que cada repetición conserve
  texto literal y puntuaciones. Cualquier bloque faltante deja la
  decisión pendiente. El resultado nunca autoriza acciones, cambios
  de detector, decodificador o permisos ni un despliegue.
- Medir p50/p95/p99 por brazo de preparación, decodificación, latencia
  y CPU, distinguiendo primer y segundo turno, y diferencias pareadas B−A.
  Medir carga, calentamiento y RSS máximo del proceso por bloque. Muestrear
  los MiB de GPU del proceso cada diez recortes tras la serie de lecturas,
  con cobertura explícita. No atribuir el máximo compartido a cada brazo.
  No se mide la duración de una acción ni la latencia del sistema vivo.

### Conservación y comprobación

Destino nuevo externo a Git y separado de los insumos. Publicar sólo
las lecturas sintéticas del worker con ID, índice de publicación,
huellas de entrada, orden, tiempos y mediciones necesarias para auditar
el ensayo, y el informe agregado. Nunca volcar PCM, tokens, prompts,
transcripciones privadas, etiquetas de referencia en las salidas por fila
o mensajes de excepción. Una lectura inválida, una falta de procedencia,
una fila perdida o una mutación impiden publicar el bloque como completo.
La comprobación CPU debe partir de un SHA-256 de informe recibido por
separado, validar de nuevo las fuentes y recortes y reconstruir las filas
y agregados sin cargar el modelo ni consultar la GPU. No puede demostrar
la ejecución física de una inferencia a partir de su salida. La revisión
conjunta exige ambos bloques verificados. Este diagnóstico léxico no mide
admisión, intención ni ejecución en Brain o Home Assistant.

## Ejecución reproducible

Prerregistro `e259d74200a62143ddb1e8b8a6595211cdb976a1`. Ejecutar como
`yo` en el checkout limpio del ensayo. Usar el Python del laboratorio.
La raíz externa `L` debe contener `assets/models/whisper-v3-turbo`,
cada banco H90 en su directorio del mismo nombre, sus referencias en
`h90-native-tune`, `h90-native-guard`, `h90-native-holdout` y los
controles en `ctc-controls` con su referencia en `rc24cn-plain`.
Cada bloque requiere sólo sus propios bancos y referencias. Se rechaza
reutilizar un directorio de resultados existente.

```sh
umask 077
DT1=tests-v2/voice_lab/decoder_time.py
T="$L/rc34dt1-tune"
V="$L/rc34dt1-validation"
CUDA_VISIBLE_DEVICES=0 python -B "$DT1" run tune "$L" "$T"
```

Conservar por separado el SHA-256 que imprime `complete tune` en
`T_PIN`. Sólo el comando `run` carga el reconocedor. El comando `verify`
necesita los mismos archivos locales, paquetes y checkout. El ajuste
contiene 272 lecturas y el segundo bloque, 2082.

```sh
python -B "$DT1" verify "$L" --tune "$T" "$T_PIN"
CUDA_VISIBLE_DEVICES=0 python -B "$DT1" run validation "$L" "$V"
```

Conservar de igual forma el SHA-256 de `complete validation` en `V_PIN`.
No sustituir ninguno de los pines por una huella recién calculada
sobre el informe que se quiere auditar.

```sh
python -B "$DT1" verify "$L" --validation "$V" "$V_PIN"
python -B "$DT1" verify "$L" --tune "$T" "$T_PIN" --validation "$V" "$V_PIN"
```

El estado `verified` acredita integridad. Sólo la comprobación conjunta
calcula el criterio completo de `eligibility`. En una verificación parcial
`merits_further_testing` queda en `null`. Cualquier error devuelve código 2.
En una medición fallida tras reservar el destino, consultar la etapa en
`run.json` y conservar el fallo separado de todo intento posterior.

### Lectura del informe

En `run.json`, cada entrada de `splits` contiene las siguientes medidas.

- `asr` incluye el WER condicional y con omisiones. `coverage` conserva
  los pedidos sin entrega también por dirección y por el inicio «apagá».
  Los controles sintéticos de nombres carecen de pedidos puntuables.
- `groups` separa las ganancias y pérdidas por condición. Por ejemplo,
  en `requests_apaga.metrics.name_and_apaga` se exige «Nexa, apagá»
  al comienzo. `exact_body` admite que se haya omitido el nombre, mientras
  que `exact_text` conserva el objetivo completo. Los grupos se superponen.
- `direction_matrix` cuenta cambios de sentido observados. Una inversión
  puede recuperar la referencia y a la vez contradecir A. El veto
  `new_opposite_neutral` de TIME_ORIGIN se mantiene en ese caso.
  `reasons` y `blocked_rows` distinguen causas y recortes afectados.
- `drift` separa las diferencias de archivo y repeticiones de la
  comparación principal. `timing` mide sólo el primer par de cada fila.
  `gpu.measured` cuenta las muestras positivas de memoria del proceso.
  Si faltan todas, `max_mib` queda en `null`. La medición no incluye
  identificación del usuario ni nombres de otros procesos.

Los archivos `<conjunto>.jsonl` conservan `id`, `clip`, `samples`,
`sha256`, `pcm_f32le_sha256`, `original_row_sha256` y, en H90, `start`
y `end`. Para un ensayo posterior en casa simulada, volver a comprobar
la identidad de la publicación y usar `views.A.read` o `views.B.read`
de forma uniforme. Las réplicas son controles. DT1 no genera una segunda
lectura con relleno, no sustituye otras evidencias y no llama a Brain.
