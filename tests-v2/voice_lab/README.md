# Laboratorio sintético de voz

`experiment.py` reproduce un banco congelado y guarda la evidencia de un ensayo
en una carpeta privada nueva. Todos los WAV deben provenir de `corpus.py`. No
uses capturas, textos, perfiles ni credenciales de una casa. El ensayo no abre
micrófonos ni servicios de producción. Las decisiones se prueban con el
`Harness` de Rust, servicios locales simulados y Home Assistant de prueba.

## Preparación

Ejecutá desde la raíz del checkout de desarrollo. Usá Python 3.13, un entorno
local con las dependencias del motor y los pesos ya preparados. En los ejemplos,
`LAB` es una carpeta privada existente fuera de Git, `VOICES` contiene voces
sintéticas de Piper y `ASSETS` contiene `models/` y `candidates/`. Para la
captura, `MODELS` es el directorio con `wakeword/`, `vad/` y `stt/`. Si coincide
con `$ASSETS/models`, podés omitir `--models`.

- La generación usa `piper_tts`, NumPy, SciPy y SoundFile. El reconocimiento
  Python usa NumPy, SoundFile y psutil. El entorno del worker aporta
  `faster-whisper` y CTranslate2 para `turbo` y `large`. Para Nemotron o Qwen3
  se usa `sherpa-onnx`, para Vosk se usa `vosk` y para `whisper.cpp` se pasa
  `--bridge` con la biblioteca local compilada desde `whisper_bridge.c`.
- La ruta nativa y Parakeet requieren Linux y dependencias de compilación de
  `nexa-audiod` con `hardware`. La simulación requiere `nexa-brain`. Cargo se
  ejecuta con `--locked --offline` y selecciona un único test ignorado por
  nombre exacto en cada etapa. Prepará la caché antes del ensayo. El laboratorio
  fija `CARGO_TARGET_DIR` en `target/` del worktree actual para aislar los
  artefactos generados. Podés ajustar `CARGO_BUILD_JOBS`.
- Para captura nativa o Parakeet se exige `--ort` o `ORT_DYLIB_PATH` con la
  ruta de la biblioteca local. El informe registra su SHA-256 y compara las
  dependencias, incluidas las versiones de los paquetes del reconocedor.
- Con `--compare`, declará cambios de código que afecten a los recortes con
  `--capture-change segmentation` u otra opción de `--help`. El laboratorio
  detecta cambios de parámetros y modelos de captura. Las diferencias sin
  explicación generan el bloqueo `capture_drift`. Los tiempos de cómputo
  quedan fuera de la comparación de contenido.
- `max_in_flight` cuenta decisiones simultáneas del cerebro simulado. El ASR
  corre en serie. `serial_asr_plus_mock_dispatch_ms` estima el costo por clip
  con las lecturas solicitadas, incluidas las relecturas. La latencia real
  del sistema completo requiere medición independiente.
- La captura usa Silero, OpenWakeWord y Parakeet. El clasificador principal
  predeterminado es `wakeword/nexa.onnx`. Cada clasificador, incluido
  `--probe`, requiere `melspectrogram.onnx` y `embedding_model.onnx` al lado.

## Banco congelado

Generá cada partición una sola vez. `tune` sirve para ajustar parámetros,
`holdout` reserva otras voces y frases para validación y `guard` contiene
solo negativos. Reutilizá exactamente los mismos archivos al comparar motores.

```sh
umask 077
L=tests-v2/voice_lab
python "$L/corpus.py" "$VOICES" "$LAB/tune" --split tune
python "$L/corpus.py" "$VOICES" "$LAB/holdout" --split holdout
python "$L/corpus.py" "$VOICES" "$LAB/guard" --split guard
```

El comando comprueba etiquetas, voces y frases registradas, formato mono
PCM16 a 16 kHz y los hashes del manifiesto y los WAV. Un banco reducido sirve
para comprobar la instalación, pero sus tasas no describen la partición entera.

## Captura nativa y decisiones simuladas

```sh
python "$L/experiment.py" "$LAB/tune" "$ASSETS" "$LAB/base" \
  --models "$MODELS" --engine turbo --device cuda --beam 5

python "$L/experiment.py" "$LAB/tune" "$ASSETS" "$LAB/candidato" \
  --models "$MODELS" --engine large --device cpu --precision int8 \
  --cpu-threads 4 --beam 1 --compare "$LAB/base/report.json"
```

`native` es el modo predeterminado. La captura genera los recortes reales de la
máquina de estados sobre audio sintético. Whisper conserva los indicadores de
confianza de cada lectura. La segunda lectura agrega 320 ms de silencio al
inicio del mismo recorte. El cerebro simulado decide cuándo consultarla.
Una entrada sin activaciones sigue contando en los denominadores. Un recibo
incluye el hash de las lecturas usadas. Un POST por sí solo no confirma la
ejecución del pedido.

Para cambiar solo el detector, repetí el ensayo de referencia con las mismas
opciones ASR y otro directorio de salida. `--threshold` ajusta el umbral
principal entre 0,01 y 1, con 0,4 por defecto. `--wake ARCHIVO` reemplaza
ese clasificador. `--primary-only` desactiva las dos variantes adicionales de
velocidad. La sonda se habilita por separado con `--probe ARCHIVO --probe-min
0.75`. El mínimo debe estar entre 0,55 y 1. Las variables `NEXA_LAB_*` del
entorno se descartan antes de preparar cada etapa.

## Reconocimiento sin decisiones

```sh
python "$L/experiment.py" "$LAB/holdout" "$ASSETS" "$LAB/oraculo" \
  --mode oracle --engine parakeet --models "$MODELS"
python "$L/experiment.py" "$LAB/holdout" "$ASSETS" "$LAB/stream" \
  --engine nemotron --chunk 160 --models "$MODELS"
```

`oracle` usa límites de voz conocidos con 320 ms de margen en cada extremo.
Mide el reconocimiento de todos los casos sin atribuir detecciones ni acciones.
`nemotron`, `qwen3`, `whisper.cpp`, `vosk` y `vosk-grammar` también admiten
recortes nativos.
Sin puntuaciones comparables, el ensayo termina en reconocimiento. Para
`turbo` y `large`, una confianza ausente o inválida invalida el ensayo.

Whisper usa la GPU visible 0 y float16 por defecto. Con `--device cpu` usa
int8 por defecto. `--hints` utiliza el vocabulario fijo de `recognize.py`.
Los demás motores usan CPU. La WER nativa se calcula sobre primeras lecturas
de pedidos entregados. Comparala junto con la cobertura de entrega. Dos
detectores pueden entregar subconjuntos distintos del mismo banco.

## Comparar motores con los mismos recortes

Usá como referencia una corrida `native` de la CLI v2 y conservá su carpeta
completa. Elegí el mismo banco y una salida nueva por motor.

```sh
python "$L/experiment.py" "$LAB/tune" "$ASSETS" "$LAB/parakeet-fijo" \
  --mode frozen --compare "$LAB/base/report.json" --engine parakeet --models "$MODELS"
python "$L/experiment.py" "$LAB/tune" "$ASSETS" "$LAB/large-fijo" \
  --mode frozen --compare "$LAB/base/report.json" --engine large --device cpu
```

`frozen` admite todos los motores. Parakeet usa CPU y el mismo par de modelos
ONNX que el adaptador nativo. Admite `oracle` y `frozen`. El laboratorio
copia la captura verificada, omite la detección y hace una lectura por recorte.
Comprueba los límites y el SHA-256 del audio float32 LE contra el WAV original.
Los motores conservan sus propias métricas. El ensayo omite la simulación
de decisiones y acciones.

En `report.json`, `asr_comparison.delta` resta la referencia al candidato.
Incluye errores de palabras, WER en puntos porcentuales, aciertos de nombre
y diferencias de latencia en milisegundos. `changed_clips` identifica las
transcripciones que cambiaron tras normalizar las palabras. La WER evalúa el
primer recorte de cada pedido. Los adicionales cuentan en las latencias.
`wer_including_misses_pct` cuenta como omitidas las palabras de pedidos sin
recorte. Un valor ausente indica que no hubo observaciones suficientes.

Para comparar cuánto se puede adelantar el reconocimiento de una misma
frase sin adelantar su cierre, usá el [ensayo de pausas](SPEECH_WAIT.md).
Trabaja sobre votos sintéticos y duraciones ya medidas, y conserva también
los intentos que terminaron sin recorte final.

## Control negativo separado

```sh
python "$L/experiment.py" "$LAB/guard" "$ASSETS" "$LAB/negativos" \
  --engine turbo --models "$MODELS"
python "$L/experiment.py" "$LAB/guard" "$ASSETS" "$LAB/estres" \
  --mode challenge --engine turbo --force 0.95
```

El primer ensayo mide activaciones sobre el banco negativo. El segundo usa
`challenge.py` sobre lecturas de límites conocidos y fuerza solo la señal de
activación para comprobar las barreras posteriores. Exige `guard`, Whisper y
un puntaje explícito de 0,4 a 1. Conserva la confianza del ASR, utiliza una
lectura y registra relecturas faltantes. El informe de estrés se mantiene
separado de `oracle.json`. Sus resultados no estiman falsos positivos por hora.

Para ensayar una propuesta indebida del modelo simulado, agregá
`--suggestion turn_on` o `--suggestion turn_off` a una ejecución con cerebro
simulado. Sin esa opción, el doble del modelo responde con HTTP 503. Solo la
etapa de decisiones recibe la opción. El laboratorio verifica el marcador
`suggestion` de los recibos y anota `mock_llm_calls` en `run.json`. Si ese
contador es cero, el modelo simulado no fue consultado.

## Evidencia e interpretación

Cada carpeta contiene `run.json` con revisión Git, indicador de cambios locales,
huellas de los ejecutores y modelos, dependencias, opciones efectivas, tiempos,
hashes de archivos y conclusión. `report.json` contiene las métricas del ensayo.
En captura nativa con Whisper, `--compare` pasa la referencia a `measure.py` y
requiere el mismo manifiesto y el conjunto completo de voces, frases y perfiles.
Ejecutá el ensayo en un checkout limpio. El protocolo `nexa-experiment-v2`
exige que `run.json` acompañe a la referencia. Comprueba sus hashes, vuelve
a calcular las métricas con las capturas, lecturas y recibos originales y
registra los factores distintos en `changed_factors`. Mantiene iguales la
sugerencia del modelo simulado y la concurrencia. Para una referencia antigua,
repetí el ensayo con ese código y el mismo laboratorio. `measure.py` permite
analizar datos parciales por separado, sin validar su procedencia.

La simulación de decisiones usa una orden por vez. Para medir presión sobre
recursos usá `--concurrency 2` o `--concurrency 4`. La latencia de varias
simulaciones en paralelo incluye su competencia por CPU. Cada caso de decisión
tiene un límite de 30 s y cada proceso del ensayo un límite de tres horas.
Si la ejecución se interrumpe, conservá los archivos parciales sólo para
diagnóstico.

| Salida | Interpretación |
| --- | --- |
| 0 | Ensayo completo dentro del alcance declarado. |
| 2 | Parámetros inválidos, error de una etapa o evidencia inconsistente. Usá un directorio nuevo al repetir. |
| 3 | Ensayo completo con bloqueos. Revisá `review_blockers` y los casos de `report.json`. |

Una referencia con bloqueos sigue siendo útil para comparar regresiones.
Se señalan efectos inesperados, duplicados, doble publicación y lecturas
faltantes. La comparación pareada incluye pérdidas de órdenes o respuestas
antes correctas y exige ganancia neta. Solo en `guard`, que tiene cero
pedidos, se compara la cantidad de casos con efectos indebidos. Eliminar
esos efectos no suma pedidos acertados. Si ningún control llega a
transcripción, tampoco se admite una mejora. La prueba pareada de pedidos
no estima significancia para los controles. Los intervalos y la prueba pareada son
descriptivos e incluyen respuestas y acciones. Las voces sintéticas compartidas
limitan su independencia. La tasa `wer_pct` usa sólo pedidos transcritos.
`wer_including_misses_pct` cuenta cada palabra de un pedido sin lectura como
una eliminación. Informá ambas y `no_read` al comparar detectores. Los
tiempos del proceso incluyen preparación y compilación cuando corresponde.
Las latencias de reconocimiento y del simulador se informan por separado.
Ningún resultado habilita una publicación automática ni acredita desempeño
real en una casa.

Las pruebas rápidas usan solo pytest y la biblioteca estándar.

```sh
python -m pytest tests-v2/voice_lab -q
```

## Paridad de los detectores de revisión

Para comprobar `oww-p12-v1` en Linux se necesitan ambos clasificadores en
`$ASSETS/models/wakeword/`, el mismo `probe-12.onnx` en
`$ASSETS/review-models/`, los dos extractores de características y los
pesos exactos fijados en `nexa_ml.wake_replay`. Solo se usan entradas sintéticas
registradas en la grilla de `corpus.py`. Trabajá en un checkout limpio y con
una carpeta de resultados que todavía no exista.

```sh
python tests-v2/voice_lab/replay_parity.py "$LAB/tune" "$ASSETS" \
  "$LAB/parity-tune" --ort "$ORT_DYLIB_PATH"
```

El comando verifica el banco y los pesos, genera `native.jsonl` con un test
aislado de Rust y compara cada clip con el worker de CPU. Se procesa hasta
12 s en bloques de 80 ms con 30 bloques de silencio previo y 10 al final.
Cada detector arranca sin contexto del clip anterior. La prueba exige el mismo
primer máximo, error absoluto de hasta 0,00001 y coincidencia al cruzar
0,40 en el principal y 0,90 en el experimental. Siete señales sintéticas
aparte cubren los límites de una muestra a 12 segundos. El último bloque
incompleto se rellena con ceros una sola vez. El informe `run.json`
registra versiones, huellas, errores y duración. Un desacuerdo devuelve 2.
Los umbrales sirven para detectar diferencias numéricas. Esta prueba no
autoriza acciones ni estima la sensibilidad del sistema de sala.

## Reproducción de la referencia 2.5.20

Desde un checkout con el historial de esta rama, elegí una ruta absoluta
nueva para el worktree temporal. El script hace un commit local sin rama.
No publica nada. El árbol debe ser exactamente
`561842f41438c1abfe43582f497d36553eb9dd52`. El ID del commit dependerá
del autor y la fecha. No empaquetes ni instales ese checkout.

```sh
bash tests-v2/voice_lab/reference-2.5.20.sh "$LAB/reference"
(
  cd "$LAB/reference" || exit 1
  export CARGO_TARGET_DIR="$PWD/target"
  python tests-v2/voice_lab/experiment.py "$LAB/tune" "$ASSETS" \
    "$LAB/v520-native-tune" --engine turbo --device cuda --beam 5
)
```

Usá un banco ya congelado y la misma biblioteca `ORT_DYLIB_PATH` que en el
candidato. El adaptador de tests declara que no existe la señal de recorte en
el protocolo histórico. El script verifica por Git que las fuentes de ejecución
coincidan con `8b70abb78`. La referencia trae su propio CLI histórico, por eso
es indispensable fijar el directorio de Cargo para evitar mezclar artefactos.
Repetí con `guard` y `holdout` en carpetas separadas. Una referencia con salidas
indebidas termina con código 3 y conserva la evidencia para `--compare`.
