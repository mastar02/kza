# QD4 · Paridad numérica del detector primario

## Prerregistro del 16 de diciembre de 2026

Base `cc901e90c7911a90eebb5b4b7f48acb9a749a7ab`. [QD3](QUIET_REPLAY.md)
reprodujo los conteos de cruces de [QD2](QUIET_MEMORY.md) en 20.160
posiciones de cola, aunque ninguna de las 18 secuencias de control dio la
misma huella de puntajes. Ya se conoce un primer cruce exclusivo que
incumplió VAD en la ventana de 15. Estudiar la magnitud del desacuerdo y
si cambia alguna decisión de **umbral**, sin ajustar nada. Una diferencia
de un bit basta para cambiar una huella.

Hipótesis. La distribución instalada de ONNX Runtime (ORT) explica parte
o todo el desacuerdo entre el recorrido Python 1.32.0 y el primario Rust
con ORT 1.24.3. Para contrastar, repetir exactamente el recorrido Python
con 1.24.3, si está disponible. Fijar modelo, Python, NumPy, máquina,
señales, preprocesamiento y sesión CPU de un hilo. Una versión coincidente
no garantiza la misma compilación ni los mismos kernels.

### Evidencia cerrada

- Sólo las 522 ondas sintéticas de QD3. Regenerar desde ajuste, reconstruir
  el manifiesto y comprobar todas las huellas, estructura, nivel y traza.
  Verificar QD2 y reproducir los agregados de QD3. Pines SHA-256 obligatorios
  en orden manifiesto, actividad, captura, QD2, QD3 y biblioteca nativa.

```text
c1c6b80ccff5915086bea9ab700f020b5e73f35815dc1e3dc77b7c02ce451ba6
fc58f8c88bea7a740f5c7e8be5bb08076c483726f837ced5f5a218562b35a14e
bae6950a0fe4c657624c3654e879f9bce5275adf5ef371f67e7e231183d81dd9
020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a
b38b4ecb55fa5004e91de46b14593b72f7ee3e5f3b322f9a572be5bc6f2a0ef5
12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b
```

- Leer S16 mono a 16 kHz como float32 dividido por 32768 y comprobar su
  huella. Usar `quiet_memory.scan` con `quiet_floor.load_models`. Mantener
  el orden, el reinicio y el caudal de QD2. Verificar que 1.32.0 reproduce
  las 18 huellas de control y la huella conjunta de los 504 tratamientos,
  incluidas ambas cabezas. El segundo modelo sólo certifica ese recorrido.
  Rust se contrasta exclusivamente con el primario.
- Instrumentar en Python los límites ONNX de la entrada de mel, salida
  de mel, entrada del modelo de representación y salida de ese modelo.
  Calcular huellas por onda, sin almacenar señales, espectros ni vectores.
  El recorrido Rust no expone estos intermedios. La primera divergencia
  entre dos recorridos **Python** acota la etapa donde cambia su salida.
  Verificar integridad, versiones y repetibilidad mediante huellas.

### Reglas de comparación

1. Usar todos los cuadros en su posición original. Los primeros 15 por
   onda son espera sin puntaje en Python y deben ser ceros en Rust. De
   40.368 cuadros físicos, comparar los 32.538 puntuados, incluidos
   prefijo y cola, sin relleno, redondeo decimal ni renormalización.
   Separar los 18 controles físicos y los 504 tratamientos. Desglosar por
   tipo de prefijo, por fondo y por las posiciones de cola +15 a +25.
2. Comparar bits float32 y diferencias absolutas calculadas en float64.
   Medir media, p50, p95, p99 y máximo sobre **todos** los puntuados,
   con percentiles por rango superior `ceil(p*n)`, desde 1. Identificar el
   máximo y la distancia mínima al umbral por cada lado. Medir también
   ondas con al menos un bit distinto y cuadros que difieren.
3. Umbral único `>= float32(0.40)`. Contar cuadros altos y transiciones
   de bajo a alto, incluidas las primeras. Medir para cada par los cuadros
   altos exclusivos de un lado, las ondas con cruce y las diferencias de
   primer cruce, incluso si falta de un lado. Conservar IDs sintéticos
   afectados e índices desde 1. No equiparar un cruce a una apertura.
4. Informar Python 1.32.0 contra Rust, si es posible 1.24.3 contra Rust
   y 1.32.0 contra 1.24.3. Sólo declarar paridad exacta cuando coincidan
   todos los bits. Una divergencia en cualquier alto o primer cruce veta
   equivalencia de umbral. Si sólo 1.24.3 iguala todos los bits de Rust
   y 1.32.0 reproduce QD2, cambiar la distribución de ORT basta para
   reproducir el resultado en este ensayo. Si queda cualquier diferencia
   con 1.24.3 hay un residuo sin explicar. Si falta el segundo motor, la
   causa queda abierta. Ninguna conclusión de autorización, exactitud de
   ASR, comportamiento en hogares ni despliegue se desprende del ensayo.

## Receta de reproducción

Usar Bash desde el mismo árbol limpio de laboratorio. `L` es el directorio
externo de activos. `D` contiene las ondas y los tres ficheros sellados de
QD3. Ajustar sólo las rutas si se guardaron con otro nombre. Usar la misma
máquina y el mismo intérprete, con dos entornos aislados que difieran sólo
en la distribución ORT. `PY132` y `PY124` designan los ejecutables de esos
entornos. No cambiar la biblioteca de Rust ni los servicios. Se comprueba
la huella de `$L/assets/lib/libonnxruntime.so` incluso al verificar.

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=tests-v2/voice_lab/quiet_parity.py
inputs=(--assets "$L/assets" --bank "$L/tune" --dir "$D/waves"
        --activity "$D/activity.jsonl" --capture "$D/capture.jsonl"
        --qd2 "$L/rc37qd2r1-first.json" --qd3 "$D/qd3.json")
O=$(mktemp -d "$L/qd4.XXXXXXXX")
new="$O/ort-132.json"
nice -n 10 "$PY132" -B "$runner" run "${inputs[@]}" --report "$new"
SN=$(sha256sum "$new" | cut -d' ' -f1)
"$PY132" -B "$runner" run "${inputs[@]}" --report "$new" --verify "$SN"
```

Si se dispone de ORT 1.24.3 para el mismo Python y NumPy, ejecutar también
este bloque conservando las variables anteriores.

```bash
old="$O/ort-124.json"
nice -n 10 "$PY124" -B "$runner" run "${inputs[@]}" --report "$old"
SO=$(sha256sum "$old" | cut -d' ' -f1)
"$PY132" -B "$runner" run "${inputs[@]}" --report "$old" --verify "$SO"
pair=(compare "${inputs[@]}" --new "$new" "$SN" --old "$old" "$SO" --report "$O/pair.json")
"$PY132" -B "$runner" "${pair[@]}"
SP=$(sha256sum "$O/pair.json" | cut -d' ' -f1)
"$PY132" -B "$runner" "${pair[@]}" --verify "$SP"
```

Comparar las huellas de los ficheros con las emitidas y guardarlas aparte.
Para repetir una auditoría, usar las huellas originales. `--verify` y
`compare` verifican las entradas y reconstruyen toda la puntuación desde
las trazas sin ejecutar ONNX. Una repetición del motor requiere otra
ejecución de `run` con un destino nuevo. Comparar `measurements_sha256`.
El resultado contiene puntajes sintéticos exactos en hexadecimal float32
LE por ID. De P12, mel y representaciones intermedias sólo quedan huellas.
Los puntajes de Rust se vuelven a leer de la captura sellada.

### Lectura

- `python_vs_rust` usa Python a la izquierda y Rust a la derecha.
  En el contraste entre versiones `new_vs_old` la izquierda es 1.32.0.
  `frames.left_only` cuenta cuadros altos exclusivos. `waves.left_only`
  cuenta ondas con uno o más altos de ese lado y ninguno del otro.
  `changed` identifica diferencias de umbral con índices físicos desde 1,
  incluido el calentamiento. En `late`, el primero es el primer alto de
  la banda. Los flancos tienen en cuenta el cuadro anterior a la banda.
- `python_stages.first_difference` localiza la primera frontera distinta
  por onda entre las dos corridas Python. Una diferencia en la entrada
  de mel invalida el contraste. La salida de la representación alimenta
  al clasificador mediante ventanas fijas. Las huellas se toman durante
  la misma inferencia. El cotejo con QD2 comprueba el resultado de ese
  recorrido instrumentado en 1.32.0.
- La versión, arquitectura y huella del módulo binario de Python quedan
  documentadas. La identidad del equipo y el uso de la biblioteca al
  generar la traza Rust corresponden al registro de lanzamiento. El
  ensayo no aísla una instrucción de CPU concreta ni compara activaciones
  físicas de micrófonos.
