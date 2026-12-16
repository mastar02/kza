# AC4-S · Paridad y coste del resumen de voz en CPU

Prerregistro del 16 de diciembre de 2026 sobre `e6d39ecb`. Ensayo local de
la futura clase `nexa_ml.trial_voice.TrialVoice` del árbol de trabajo.
Sólo ondas sintéticas, sin sala, micrófono, solicitudes privadas, texto,
identificación de voz, transcripción ni despacho.

## Referencia independiente

Usar exclusivamente `$L/rc45qd10r1`, productor
`037a94744552de4c103e3bffe632099c71ab7356`. Comprobar los cuatro archivos
en orden de `quiet_reads.inventory` y sus huellas. SHA256 fijados antes
de ejecutar el trabajador.

| Archivo | SHA256 |
| --- | --- |
| `output.pins` | `e67001c891ccdaa9e7ea56aef5e9b9c8ebe360b902549905fc217e338754baea` |
| `waves/manifest.jsonl` | `74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f` |
| `activity.jsonl` | `d746bf4798288d00df1278614040abf0a3f567e6185ce03c0ed2866181ab9e70` |
| `$L/assets/models/vad/silero_vad.onnx` | `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3` |

Validar orden, identificación y SHA256 de cada WAV y de su PCM en el
manifiesto de [QD7](QUIET_FOLLOW.md). Exigir las 612 ondas completas
mono S16LE de 16 kHz, sin archivos adicionales en `waves`. Verificar
`capture.jsonl` por huella sin usar sus detecciones como verdad de referencia.
La serie de VAD y RMS procede de Rust, por cuadro de 1.280 muestras.
`crates/nexa-audiod/src/hw/onnx/mod.rs:80-162` conserva el sobrante de
los bloques de 512 muestras, un contexto de 64 y el estado de Silero.
Usar el máximo nativo de los bloques completos de cada cuadro. Recalcular
el RMS con energía en f64 y conversión final a f32 y exigir coincidencia.

Derivar por separado para cada prefijo el número de cuadros, los de VAD
≥ 0,50, los que además tienen RMS ≥ 0,006 y la racha máxima consecutiva de
estos últimos. Comparaciones inclusivas en f32. Comparar estos cuatro
conteos sin tolerancia. La igualdad no prueba igualdad de cada probabilidad
o de la posición individual de la voz.

## Recorridos congelados

Una sola instancia sobre CPU con un hilo intra e interop. Para cada onda
en el orden original, evaluar los prefijos de **1, 13, 26, 50 y 87**
cuadros completos y a continuación los 87 cuadros finales. Cada llamada
recibe una copia plana f32 del PCM S16 dividido por 32.768, con estado de
voz nuevo y `stop` siempre falso. Sin relleno, solapamiento artificial
ni modificación del PCM. Comprobar que la entrada permanece idéntica.
Repetir **toda** la secuencia en orden inverso con la misma instancia.
Los finales comprueban reinicio y repetibilidad. No les corresponde una
comparación con el VAD de Rust, que trae el estado del tramo anterior.

Total de 7.344 llamadas. Comparar 6.120 prefijos con Rust y 3.672 pares
entre pasadas. Informar sólo agregados por longitud y extremo, cantidad
de discrepancias por campo, máximos absolutos y huellas de los recorridos.
No emitir muestras, identificadores de casos, series VAD, etiquetas ni
resultados o tiempos individuales de cada onda.

## Coste y veto

Medir en nanosegundos de pared con reloj monotónico y CPU del proceso.
Separar construcción y primera llamada de cada categoría. La primera de
un cuadro puede incluir carga diferida del modelo. Las otras primeras ya
comparten el proceso. El resto de las dos pasadas de cada categoría forma
la serie caliente de 1.223 valores. Excluir del intervalo la lectura,
preparación, validación y conversión externa. Informar p50, p95, p99 y
máximo por rango superior (orden creciente, rango desde uno y techo de
n × percentil / 100). Registrar RSS y pico del proceso antes de construir,
después de la primera evaluación y al terminar. Incluyen el laboratorio
y sus insumos. No representan la memoria exclusiva del detector.

Vetar por cualquier discrepancia de conteos en prefijos, entre órdenes
o del número de cuadros, y por p99 caliente de pared **superior** a
80.000.000 ns en cualquiera de las seis categorías. Un resultado ausente,
imposible o no entero, insumo inválido, sesión no CPU o evidencia incompleta
invalida el ensayo. Un informe válido puede describir un veto. No implica
autorización para producción, precisión de reconocimiento de voz o
disponibilidad bajo carga concurrente.

## Reproducción

Ejecutar en Linux desde un árbol limpio con el módulo del trabajador ya
integrado, dependencias instaladas y sin descargar activos. El programa
importa la clase exclusivamente de `workers/nexa-ml/src`. `L` debe ser un
directorio absoluto externo y `PY` el intérprete de la corrida. Cada
combinación de versiones necesita un informe nuevo.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=("$PY" -B tests-v2/voice_lab/trial_voice_parity.py "$L" "$L/ac4s-run1.json")
seal=$("${run[@]}")
"${run[@]}" --verify "$seal"
```

Conservar fuera del informe el SHA256 impreso. Registrar versiones y
huellas de Python, NumPy, ONNX Runtime, el modelo y el código, plataforma,
configuración de CPU y número de hilos efectivos declarados por la sesión.
No exigir la misma versión menor entre experimentos distintos.
`--verify` exige la misma procedencia, autentica el informe, rehace ambas
pasadas y reconstruye las comparaciones y el dictamen con las estadísticas
temporales selladas. No compara nuevas latencias o memoria contra las de
otra corrida. Exit 0 significa evidencia válida. Consultar
`decision.passed` y `decision.vetoes`. Un fallo de validación da exit 2.
