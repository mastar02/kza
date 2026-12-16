# AC4-D · Coste y paridad de la actividad opcional por gRPC

Prerregistro del 16 de diciembre de 2026 sobre `df7bdb7c`. Comprobar si la
extensión de `SIGNAL_TRIAL` conserva la respuesta original, aporta los cuatro
conteos correctos y modifica el coste observado. Sólo Linux, modelos
locales y los recortes sintéticos de [SIGNAL_RPC](SIGNAL_RPC.md). El cliente
crea su propio trabajador en un socket Unix temporal privado. Sin sockets
preexistentes, red, dispositivos, permisos domésticos ni audios reales.

## Insumos y único ajuste de representación

Aplicar `signal_rpc.inputs` y `weights` sin cambiar validadores. Conservar
las dos huellas originales de `run.json` y validar los tres perfiles
archivados, el banco tune, las capturas, los pesos de Turbo y Large, la
pareja de detectores y el modelo Silero fijado en AC4-S. Las tres huellas
de `recognize.py`, `whisper_slot.py` y `signal_views.py` coinciden con las
referencias. No se autoriza omitir ninguna. Seleccionar los índices 0, 4,
…, 108 de los 112 originales y las cuatro preparaciones completas en
orden `neutral`, `peak`, `hp100`, `half`. Sólo las primeras tres tienen
lecturas archivadas.

Caso reproducido antes del ensayo con −1 S16. El adaptador histórico de
`half` redondea −0,5 al par en coma flotante y deja −0,0. El consumidor
exige S16 y rechaza ese patrón. En **ambos** brazos y en las referencias
locales, sólo para `half`, reconvertir por S16 a f32 tras el mismo redondeo.
Verificar bit a bit que sólo cambia −0,0 a +0,0 y contar muestras y
ventanas afectadas. No cambiar la amplitud, cuantización, orden ni longitud.
Rechazar cualquier otra divergencia. No cambiar el ensayo previo.

## Ejecución cerrada

1. Calcular picos y posiciones de ambas cabezas por `WakeReplay` y actividad
   por `TrialVoice` directo, en CPU, sin límite de tiempo y con sesiones
   propias que reinician su historial por señal. La huella conjunta de los
   resultados excluye tiempos. Revalidar identidad de archivos e insumos
   al terminar.
2. Crear `MlRuntime` offline y cargar únicamente el turno compartido de
   Turbo FP16 en GPU 0. Separar el tiempo de carga. Precalentar el revisor
   Large INT8 CPU por una única petición `REVIEW` sobre el primer neutral
   (120 s). Después hacer un par adicional AB completo con el mismo neutral.
   Informar ambos primeros usos aparte, incluidos fallos. No reemplazarlos.
3. A solicita `SIGNAL_TRIAL` sin actividad. B cambia sólo
   `include_trial_voice=true`. Usar audio idéntico f32 LE 16 kHz, español,
   haz 5, sin prompt, vocabulario sugerido, ritmos ni filtro VAD en STT.
   Plazo 2 s, sin reintentos. Sin cambios en el presupuesto de replay de
   350 ms, el máximo de 80 ms de Silero o el margen de respuesta de 100 ms.
4. Emitir 112 pares calientes en serie (224 RPC). Para cada recorte, alternar
   el orden por perfil y también invertirlo con cada recorte. Usar AB si
   la suma de los dos ordinales desde cero es par, BA si es impar. Resultan
   56 pares por orden y 14 de cada orden en cada perfil. Sin paralelismo
   ni sondeos de GPU dentro de los pares calientes.
5. Tomar memoria GPU del propio proceso si está disponible antes de cargar,
   tras la carga, tras el precalentamiento y al final. Se informa el máximo
   de las muestras. Las lecturas no miden el pico continuo ni el uso de
   otros procesos y no garantizan exclusividad de GPU.

## Pruebas y lectura

Exigir una respuesta correcta de Turbo y ambos picos con posiciones para
cada rama. Usar las comparaciones de `signal_rpc.compare` contra archivo y
referencia CPU, incluyendo igualdad literal del texto archivado, índices
exactos y tolerancia absoluta de 0,0001 en puntuaciones y picos. Además,
exigir igualdad entre A y B de la respuesta protobuf determinista completa
al quitar sólo `latency_ms` y `trial_voice`. A no debe incluir actividad.
B debe tener receta `silero80-v1` y los cuatro campos presentes, incluso
si son cero. Exigir conteos coherentes e idénticos al cálculo CPU. Ninguna
rama puede incluir ritmos. Una falta de la referencia tampoco da crédito.

Conservar errores de RPC, plazos vencidos, ausencias, datos malformados y
discrepancias en los denominadores. Separar la pérdida de base al añadir
actividad y la falta del dato opcional. No acreditar paridad si falla el
precalentamiento o un par, o faltan observaciones de servidor. Recoger
sólo estados y duraciones del replay del servidor en conjunto, sin atribuir
un evento tardío a una rama. Esperar 226 observaciones incluyendo AB de
precalentamiento.

Registrar p50, p95, p99 y máximo por rango superior para cada orden, perfil
y total. Calcular también diferencias emparejadas B menos A. La ida y
vuelta incluye los errores. STT y diferencias de STT sólo existen si hubo
respuesta. Informar siempre el número de observaciones. Es descriptivo,
sin umbral nuevo de latencia. Los 112 pares reutilizan 28 señales y no son
independientes. La prueba no cubre competencia real entre usuarios,
disponibilidad bajo saturación ni seguridad de acciones.

## Reproducción

Usar `L` externo con `tune`, `assets`, `h90-native-tune` y
`rc25signal-tune`. Misma instalación que el laboratorio H90 más ONNX,
gRPC y las dependencias del trabajador. Preparar GPU 0 fuera del programa.
La salida debe ser un nombre nuevo directamente bajo `L`.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=("$PY" -B tests-v2/voice_lab/trial_voice_rpc.py "$L" "$L/ac4d-r1.json")
seal=$("${args[@]}")
"${args[@]}" --verify "$seal"
```

El informe conserva medidas y comparaciones reducidas por par, sin PCM,
texto, picos individuales ni logs crudos. Guardar el SHA256 impreso aparte.
`--verify` exige el mismo código, insumos y versiones. Recalcula la
huella de las referencias CPU y reconstruye los resúmenes a partir de la
evidencia sellada. No crea un trabajador, carga la GPU, repite tiempos o
reconstruye las respuestas originales. La huella externa autentica las
comparaciones hechas durante la ejecución. Código 2 indica evidencia
inválida. Código 0 indica informe válido. Comprobar `summary.parity`.
