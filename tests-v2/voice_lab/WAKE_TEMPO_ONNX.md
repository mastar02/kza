# RW2-ONNX · Paridad acústica de máximos y tiempos de revisión

## Prerregistro del 16 de diciembre de 2026 UTC

Propuesto sobre `13ec816ae520b77573e1bd4b9658b290f58cf9d3` para detectar
diferencias entre la cadena ONNX nativa y el candidato de revisión.
Sólo EA3 sintético, sin red, reconocedor de texto, dispositivos ni servicios.
Este contraste no autoriza promoción, despacho, permisos ni cambios en
los umbrales. La muestra comprueba paridad numérica y coste. Sus etiquetas
no convierten una detección acústica en acierto semántico.

## Selección cerrada

Usar únicamente `ROOT/ea3-bank-a`, manifiesto SHA-256
`7584e56358d37552ebdb1ffc8212f70cf1c4f8d0e87bd4ae3c553edb6c314d3b`.
Cada línea fija par, índice de voz, condición EA3 y ventana. Emitir primero
el pedido y luego su control (ítem igual al par más 12). ID de transporte
`holdout-{80+voz}-{item:03d}-{condición}`. Son 64 WAV diferentes, 16 por
voz y ocho por condición, incluyendo distancias cercana y lejana y las
cuatro pausas de EA3. Conservar todas las filas aunque dos prefijos
resulten idénticos. No seleccionar con VAD, palabras o puntajes.

```text
RW2 0 0 0 0
RW2 1 1 0 1
RW2 2 2 0 2
RW2 3 3 2 3
RW2 4 0 2 1
RW2 5 1 2 2
RW2 6 2 4 3
RW2 7 3 4 0
RW2 8 0 4 2
RW2 9 1 6 3
RW2 10 2 6 0
RW2 11 3 6 1
RW2 0 2 3 1
RW2 1 3 3 2
RW2 2 0 3 3
RW2 3 1 5 0
RW2 4 2 5 2
RW2 5 3 5 3
RW2 6 0 7 0
RW2 7 1 7 1
RW2 8 2 7 3
RW2 9 3 1 0
RW2 10 0 1 1
RW2 11 1 1 2
RW2 0 1 2 4
RW2 9 2 3 4
RW2 4 3 4 5
RW2 10 0 5 5
RW2 7 1 6 6
RW2 6 2 7 6
RW2 5 3 0 6
RW2 11 0 1 6
```

Extraer en muestras desde el inicio indicado, con ceros a la derecha sólo
si se agota el WAV. Convertir S16 mono a f32 dividiendo por 32.768 y
aplicar la ganancia una sola vez, sin volver a cuantizar.

| Ventana | Inicio | Muestras | Ganancia | Casos |
| --- | --- | ---: | ---: | ---: |
| 0 | 0 | 111360 | 1 | 12 |
| 1 | onset − 6400 | 63999 | 1 | 12 |
| 2 | onset + 4800 | 48017 | 1 | 12 |
| 3 | onset − 2560 | 63999 | 0,25 | 12 |
| 4 | onset | 1279 | 1 | 4 |
| 5 | onset | 1281 | 1 | 4 |
| 6 | 0 | 192000 | 1 | 8 |

Antes de inferir, ambos lectores exigen el SHA de este protocolo y de cada
WAV. Construir el sello común como SHA-256 de líneas ASCII terminadas en LF.
Primeras dos líneas, huella de este protocolo y huella del manifiesto.
Luego, para cada fila, ordinal desde cero, ID, inicio, número de muestras,
divisor de ganancia, SHA-256 del WAV y SHA-256 del recorte f32 LE,
separados por un espacio. No transportar las muestras entre procesos.

## Contraste y presupuesto

- Fijar las cuatro huellas de modelos de `wake_replay._PINS` y ejecutar
  en CPU de un hilo. Rust usa ORT 1.24.3. Comparar por separado Python
  1.24.3 y 1.32.0, registrando versión y SHA-256 de biblioteca en cada
  informe. Verificar el código del ensayo en checkout limpio.
- Reiniciar el historial por recorte. En la fuente, anteponer 30 bloques
  nulos, completar el audio por exceso a 1.280 muestras y añadir 10 bloques
  nulos. El banco Rust real emite bloques completos a tasas 10, 11 y 12
  décimos. La cabeza P12 se adjunta sólo al flujo original. Conservar
  por vista el máximo f32 y el primer índice desde uno tras excluir
  respectivamente 30, 33 y 36 bloques, y 30 para P12.
- Separar diferencias de bits, error absoluto máximo, diferencias mayores
  a 1e−6 y cambios en el índice, distinguiendo adelanto o atraso de un
  cuadro. Comparar cruces inclusivos en 0,40 y 0,55 redondeados a f32,
  además de 0,90 en P12. Ningún margen numérico excusa un cruce distinto
  o un desplazamiento. Comparar también la base de ambas API Python.
- Medir aparte la primera llamada en frío. Con la sesión caliente, una
  llamada a `evaluate` y una a `evaluate_with_rates` por recorte. Alternar
  cuál va primero por pareja. Aplicar un único plazo cooperativo de dos
  segundos por llamada completa, incluidas las dos vistas opcionales.
  Registrar duración real aunque se exceda, llamadas incompletas y
  percentiles de rango más próximo, también para los ocho máximos de 12 s.
  Conservar las bases completadas. Si falta una vista, hacer una sola
  repetición diagnóstica sin plazo fuera de las mediciones para comparar
  su valor. Informar recuperaciones y faltantes sin alterar los resultados
  de las llamadas cronometradas. El tiempo de Rust se reporta por separado.

## Receta Linux

```sh
set -eu
P=tests-v2/voice_lab/wake_tempo_onnx.py
PIN=$(python -B "$P" "$L" --seal)
printf '%s\n' "$PIN"
NEXA_LAB_ROOT="$L" NEXA_RW2_SHA="$PIN" ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so" \
  cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test wake_tempo_onnx synthetic_wake_tempo_onnx -- --ignored --exact --nocapture \
  > "$L/rw2-onnx-native.log"
PYTHONPATH="$L/rc38-ort124/site" python -B "$P" "$L" --pin "$PIN" < "$L/rw2-onnx-native.log"
python -B "$P" "$L" --pin "$PIN" < "$L/rw2-onnx-native.log"
```

Usar ruta absoluta privada fuera de Git y una salida nueva con umask 077.
Las salidas contienen huellas, posiciones, métricas y conteos de laboratorio.
Sin texto de las frases, WAV ni series de puntajes por cuadro.
