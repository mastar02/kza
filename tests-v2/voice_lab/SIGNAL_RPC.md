# Paridad de señal por gRPC local

Ensayo optativo de integración en Linux. Solo admite el ajuste sintético
H90 y sus lecturas congeladas de [SIGNAL_VIEWS.md](SIGNAL_VIEWS.md).
No concede permisos ni evalúa órdenes, dispositivos, calidad de la casa
o detección en un flujo continuo.

## Ejecutar

Usá un checkout limpio y el entorno de las lecturas H90 con Python 3.13,
los paquetes de nexa-ml, ONNX Runtime para CPU y acceso exclusivo a la GPU 0
durante la prueba. Las dos rutas de referencia deben conservar los archivos
originales. La salida debe ser nueva y externa a Git y a los insumos.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 \
  python tests-v2/voice_lab/signal_rpc.py \
  "$L/tune" "$L/assets" "$L/rc29rpc-tune" \
  --native "$L/h90-native-tune/run.json" \
  01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c \
  --signal "$L/rc25signal-tune/run.json" \
  7a630d8bfd0cae9e08ab04bc0759f25f23a2a2fdd12f509da08ab89945cae24f
```

Bajo `assets/models` se requieren los paquetes locales de
`whisper-v3-turbo`, `whisper-large-v3` y `wakeword`. El archivo de la
segunda cabeza se lee de `assets/review-models/probe-12.onnx`. El revisor
rechaza enlaces simbólicos a lo largo de las rutas ONNX. Se verifican
las huellas de Turbo contra H90, las de Large contra los cinco archivos
y el `model.bin` del ensayo `rc24f-h90-large8-tune` y las cuatro de ONNX
contra el evaluador del worker.

## Protocolo

1. Validar el banco, WAV, capturas y lecturas con `rate_views.reference`.
   Comprobar el protocolo, las filas de `views.jsonl` y sus señales completas
   PCM16 y F32LE. Seleccionar los índices 0, 4, …, 108 de los 112 recortes
   en su orden original. La selección sistemática puede favorecer posiciones
   del banco. No representa una muestra aleatoria.
2. Para cada uno de los 28 recortes conservar todo el intervalo y el orden
   `neutral`, `peak`, `hp100`, `half`. La cuarta señal simula el transporte
   del canal alternativo con ganancia 0,5 en unidades S16, redondeo al par
   más cercano y división por 32768. No aporta evidencia sobre dos salidas
   físicas de un XVF ni dispone de transcripción archivada.
3. Usar un conjunto de sesiones de `WakeReplay` en CPU para la referencia
   directa sin límite de tiempo. Reutilizar los pesos entre señales y
   reiniciar el historial de cuadros en cada evaluación. Las sesiones
   del worker son independientes. Iniciarlo en un socket Unix
   privado temporal. Solo cargar el turno compartido Turbo FP16 en
   `cuda:0`. Precalentar con una única RPC `REVIEW` sobre el primer
   recorte neutral, Large INT8 en CPU, con plazo de 120 s. Ese resultado
   queda separado en `warmup`. No se carga TTS, hablante ni embeddings.
4. Emitir 112 RPC `SIGNAL_TRIAL` en serie con español, haz 5, sin pistas
   ni VAD y plazo de 2 s por intento. Ningún reintento. Se mantiene el
   presupuesto real del revisor caliente, hasta 350 ms con margen de
   respuesta de 100 ms. Revalidar las entradas y las identidades de los
   archivos al terminar.

## Leer los agregados

Las referencias directas y archivadas también pasan controles de validez
antes de comparar. `malformed_direct` y `malformed_archive` invalidan
la coincidencia correspondiente sin quitar su entrada del denominador.

Solo se escribe `run.json`. Salida 2 indica entrada o ejecución inválida.
Salida 0 indica medición terminada. Para afirmar paridad exigí
`state=complete`, `stage=done` y `parity=true`. El último campo requiere
precalentamiento válido, modelo Turbo correcto, los 112 pares de picos
y posiciones conformes y las 84 lecturas archivadas conformes. Las tres
puntuaciones STT y ambos picos usan tolerancia absoluta de 0,0001.
El texto se compara literalmente y los índices de cuadro por igualdad.

- `total` y `profiles` mantienen todos los intentos. `rpc.timeout` mide
  vencimientos de la RPC. `absent` cuenta respuestas que llegaron sin
  diagnóstico. `direct_missing` cuenta faltas en la referencia CPU.
  `malformed` incluye recetas, campos y posiciones inválidos. Los errores
  de puntuación y posición pueden coincidir en un mismo intento.
- `worker_status` agrega motivos del diagnóstico observado en el servidor
  sin asociarlos por orden a las respuestas. Su `deadline` mide el plazo
  opcional y puede coincidir con una RPC que entregó texto. Un vencimiento
  del cliente puede dejar menos observaciones en el servidor.
- Los percentiles en milisegundos separan la ida y vuelta `rpc_ms`,
  la inferencia STT informada `latency_ms`, la referencia CPU `direct_ms`
  y el replay medido dentro del worker `worker_replay_ms`. La primera
  referencia directa incluye carga. La primera lectura Turbo puede incluir
  inicialización diferida.
