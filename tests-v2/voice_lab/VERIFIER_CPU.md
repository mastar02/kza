# VT1 · Coste de la verificación adicional con Parakeet

## Protocolo del 17 de diciembre de 2026 UTC

En [SF-W2](DUAL_PHASE.md), al invertir el orden de las 640 ondas del
brazo original, hubo cuatro pérdidas entre selección y entrega. Las
cuatro afectaron a pedidos. No cambió el número de detecciones. La
segunda pasada también tuvo más demoras. Los eventos conservados no
permiten determinar si se agotó el plazo o si intervino otra causa.

Se mide por separado la inferencia de Parakeet TDT v3 en CPU. El recorte
del ensayo es el de la primera pasada. Se conserva el relleno de 320 ms
por extremo, la precisión FP32 y el decodificador de la instalación.
Usar toda la lista de 129 verificaciones de tipo 5, sin volver a detectar
ni a recortar. SHA-256 externo del archivo de eventos de entrada
`51e5dc0f60afd4d542e96c816ddf3566f45b826a25325a362c1d256683e9fb5f`.
Los cuatro casos de partida se miden aparte de las otras 125 entradas.
Ninguna parte de la muestra es una reserva ciega o una prueba del hogar.

* Mismo ejecutable de ensayo, release optimizada y biblioteca ORT para
  todos los procesos. Fijar y verificar el binario, el paquete de modelos,
  las seis huellas TD1, los 640 WAV y el manifiesto. El archivo de entrada
  debe conservar la forma, intervalos, sala simulada y orden de MA1.
* Orden directo con 1, 2 y 4 hilos y luego orden inverso con 4, 2 y 1.
  Cada celda usa un proceso nuevo, un calentamiento con el mismo primer
  recorte y una pasada de medición. Un hilo usa el código ordinario.
  Dos y cuatro cambian sólo el codificador. Se desactiva en él la espera
  activa entre operaciones y dentro de una operación. Es un contraste de
  configuraciones conjuntas. El resto sigue a un hilo. CPU sin fijar
  afinidad, prioridad reducida, sin modelos en GPU ni cambios de servicio.
* Guardar tiempo real, CPU de usuario y sistema y memoria residente
  máxima por proceso. Medir por recorte el tiempo entre entrar y salir de
  la transcripción. No incluye carga, relleno, cola de trabajo ni el
  tiempo de comprobación del silencio. Comparar texto exacto contra el
  registro original, entre órdenes y contra un hilo en su mismo orden.
* Bloquear una variante si difiere el texto en cualquiera de las 129
  entradas o tarda al menos 1800 ms en una de ellas. En las otras 125
  debe mejorar p50 y p95 al menos un 15 % en **cada** orden, y no empeorar
  p99. Usar rango más cercano, sin promediar percentiles. Cualquier mejora
  exige evaluar después el coste de CPU por casa, la contención con la
  captura simultánea y los tiempos de cola. No se amplía el plazo real
  ni se permite omitir la verificación.

## Repetición

Usar `cargo test --release --locked --offline -p nexa-audiod --features hardware,voice-lab --test voice_lab --no-run --message-format=json`.
Fijar la huella del ejecutable indicado por Cargo. Invocarlo con
`--ignored --exact synthetic_verifier_cpu --test-threads=1`. Las variables
privadas del lanzador conservan el prefijo de trabajo `NEXA_VP3_` por
compatibilidad. El ensayo de polaridad llamado [VP3](TEMPORAL_POLARITY.md)
es independiente.

| Variable | Valor |
| --- | --- |
| `NEXA_VP3_ROOT` | Directorio privado del banco sintético de SF-W2 |
| `NEXA_VP3_OUT` | Archivo nuevo `vp3-<identificador>.jsonl` en la raíz |
| `NEXA_VP3_THREADS` | `1`, `2` o `4` |
| `NEXA_VP3_REVERSE` | Ausente o `1` para el orden inverso |
| `ORT_DYLIB_PATH` | Biblioteca sellada del ensayo |
| `CUDA_VISIBLE_DEVICES` | Vacío |

Ausencia de cualquier variable `NEXA_LAB_*`. Analizar con
`verifier_cpu.summarize` a partir de los eventos verificados de
`dual_phase_reads.captures` y un diccionario de los seis JSONL sellados
por par de sentido e hilos. No pasar resúmenes ni transcripciones al
asistente. Conservar únicamente los resultados agregados en el informe.
