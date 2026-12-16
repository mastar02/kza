# Sensibilidad de la comparación de canales a la máscara de voz

## Protocolo MM1 previo a la medición, 16 de diciembre de 2026 UTC

**Estado** `proposed`. Base `1bc9a19f4406f663f1354cb2e24a83d8f03aa2b4`.
En cada par de PCM fijos, ¿cambia la diferencia entre canales al elegir
el que aporta las etiquetas de voz y fondo? La comparación archivada
usa una sola máscara para ambos lados. Si Silero omite un inicio o lo
clasifica como fondo, el cociente puede penalizar al lado que mejor lo
conserva. El experimento mide sensibilidad a la máscara. Por sí solo
no identifica el mejor micrófono, la intención ni una pérdida en casa.

### Control algebraico de doce bloques

Construir doce bloques de 1280 muestras S16 de magnitud constante.
En el primer canal usar 4096 en los primeros tres y 256 en el resto.
En el segundo usar 8192 en los primeros seis y 256 en el resto.
Etiquetar seis como voz y seis como fondo da 21,1 y 30,1 dB,
diferencia −9,0 dB. Etiquetar tres como voz y nueve como fondo sobre
los mismos enteros da 24,1 y 4,8 dB, diferencia +19,3 dB.
Ambas máscaras cumplen el mínimo. Son etiquetas impuestas a mano.
Comprobar el signo, la inversión y los valores exactos como control
antes de evaluar predicciones.

### Diseño cerrado

1. Solo síntesis. Fijar manifiestos y verificar todos los WAV mediante
   `bridge_proof_inputs.bank`. Conservar las 388 filas `near` en orden
   de manifiesto de [MIC_LEVELS](MIC_LEVELS.md), 174 de `tune`, 144 de
   `guard` y 70 de `holdout`. Las tres ya se usaron en otros ensayos.
   Excluir la reserva ciega. Sin acceso a audio de casa, transcripciones,
   servicios, acciones ni material para identificar personas.
2. Misma ventana de 87 bloques de 80 ms desde el origen, 16 kHz mono.
   Reutilizar `mic_levels_signal.mixtures`, ruido y escalas de fuente y
   fondo de A (−24, −48 dBFS), B (−25, −40) y C (−27, −35). Fijar la
   ganancia digital en 0 dB. Convertir cada vista F32 una vez a S16
   de captura con factor 32768, entero más próximo con empate al par
   y saturación en [−32768, 32767]. Registrar muestras recortadas y
   fondos que ya superaban su objetivo. El detector de nombre tiene
   otra cuantificación y queda fuera del experimento.
3. Par principal A/B. Pares secundarios A/C y B/C. En otro brazo
   de tensión, A160/B, restar de A en F64 solo la contribución de
   la fuente durante las primeras 2560 muestras desde `onset` hasta
   el menor entre ese límite, `end` y la ventana. Mantener el ruido
   añadido, la escala y todos los índices. Aplicar el mismo redondeo.
   Medir por separado el efecto de cambiar A por A160 y el de cambiar
   la máscara a PCM fijo. Informar cuántas intervenciones alteran
   muestras. Esta ablación es artificial y no simula una falla de USB.
4. Control de ventana fijo para todos los brazos. Bloques enteros
   dentro de [`onset`, `end`) son voz, enteramente fuera son fondo.
   Descartar los bloques que cruzan un borde. Contar finales fuera de
   ventana. Es una referencia temporal sintética aproximada que puede
   contener silencio, pausas y en A160 la supresión inducida. No hay
   etiquetas acústicas de voz real.
5. Ejecutar Silero por separado en original, A, B, C y A160 con el
   modelo KZA `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`.
   Python 3.13, ONNX Runtime 1.32.0 CPU, un hilo intra e inter.
   Replicar `nexa-audiod/src/hw/onnx/mod.rs`. Entrar con S16/32768 F32.
   Estado [2,1,128] y contexto de 64 a cero al empezar cada onda.
   Consumir trozos completos de 512, conservando el resto y el último
   contexto entre bloques. Máximo de dos o tres probabilidades por
   bloque. Son 217 trozos y 256 muestras finales pendientes por onda.
   Sin relleno, eco, arbitraje, recorte adaptativo ni umbrales aprendidos.
6. Antes de aceptar el informe, contrastar los 33 756 bloques originales
   con los archivos `inference.json` de [GP1](GUARD_PRESSURE.md), SHA-256
   anclados en `guard_pressure.CACHES`. Exigir misma onda, PCM F32 y
   orden, registrar discrepancias de bits, error absoluto máximo y
   diferencias de clase. Invalidar si falta un bloque, cambia una
   clase o el error absoluto supera 0,00001. La coincidencia de clases
   por sí sola sería insuficiente para comprobar la réplica.
7. Como `channel_comparison.rs`, por bloque con máscara del primer
   canal o del segundo, voz si VAD ≥ 0,5 y fondo si VAD < 0,2 en F32.
   El resto no suma a ninguna clase. Aplicar cada máscara a los dos
   canales. Como `review/archive/channels.rs`, por canal sumar cuadrados
   enteros S16 y calcular 10 log10 de la potencia media por bloque de
   voz dividida por la de fondo. Redondear una sola vez cada cociente
   a décimas de dB con empate alejándose de cero. Restar las décimas
   ya redondeadas del segundo a las del primero. Exigir al menos tres
   bloques de cada clase y ambas energías positivas en los dos canales.
   Registrar ausencia si falla. Diferencia ≥ +3 dB favorece al primero,
   ≤ −3 dB al segundo y el resto es empate. Los cortes solo describen
   resultados. Verificar en cada onda que permutar canales y conservar
   máscara cambia solo el signo, y que duplicar un canal bajo la misma
   máscara da empate o ausencia. Incluir controles exactos en los bordes.

### Lectura del resultado

- Por banco y par, tabular las clases de cada máscara, la cobertura
  sobre todas las filas y las transiciones entre máscaras de ambos
  lados, así como de cada una frente a la ventana. Conservar una fila
  y columna de ausencia. Medir por separado pérdidas y ganancias de
  cobertura y desacuerdos por bloque.
- Resultado principal por banco para A/B, proporción de cambios de
  categoría al intercambiar la máscara en los casos con ambos cocientes
  disponibles. Mostrar también inversiones estrictas, diferencia en
  décimas de dB entre las dos estimaciones y percentiles 10, 50 y 90.
  Repetir en los tres brazos secundarios. Comparar A/B con A160/B a
  máscara propia del primer canal, del segundo y de ventana por separado.
  Nunca sumar los pares como ensayos independientes. Informar faltantes
  y dejar tasas sin denominador como nulas.
- Dar intervalos Wilson del 95 % como referencia descriptiva y el rango
  al excluir una voz sintética por vez para el cambio y la inversión.
  Los casos comparten textos, voces y ruido. La incertidumbre fuera de
  estos bancos es desconocida. Un cambio reproducible demuestra
  sensibilidad en esta muestra. Si solo aparece bajo ablación, limitar
  esa conclusión al brazo artificial. Incluso ausencia de cambios
  aquí dejaría abiertas las condiciones domésticas y la selección
  previa de los recortes.
- Conservar solo resultados sintéticos derivados, huellas de entradas,
  parámetros, versiones y código en destino nuevo externo a Git. Sin WAV
  adicionales ni textos. Verificación posterior con huella externa y
  sin inferencia. Este estudio no habilita cambios en producción.

## Reproducción

Protocolo registrado en `779db07b8a955dcfea052e547114e93cd90c4f25`.
Usar el checkout limpio en la raíz de KZA. `L` contiene los directorios
`tune`, `guard`, `holdout`, sus respectivos
`rc24b-cache-<banco>/inference.json` y `assets/models/vad/silero_vad.onnx`.
Todo fuera de Git. Elegir un destino nuevo `OUT` fuera de los insumos.
Se procesan 1940 ventanas consecutivas con una sesión CPU y 420 980
llamadas al modelo. Cada ventana parte de estado vacío.

```bash
set -euo pipefail
umask 077
RUNNER=tests-v2/voice_lab/mic_masks.py
CUDA_VISIBLE_DEVICES='' python -B "$RUNNER" "$OUT" --lab "$L"
```

Guardar en `PIN` el valor `sha256` que se imprime al completar la corrida.
Mantener el mismo checkout, Python y NumPy. En otro proceso verificar
el informe contra esa huella y sus archivos de origen. El lector revisa
también los bytes de los pesos sin cargar ONNX Runtime. Regenera las
mezclas y rótulos a partir de las probabilidades F32 archivadas. Volver
a medir esas probabilidades requiere otra ejecución y un destino nuevo.

```bash
python -B "$RUNNER" "$OUT" --lab "$L" --verify "$PIN"
```

El informe `run.json` enlaza un archivo JSONL por banco. Cada fila de
síntesis contiene la huella de la onda y de los enteros S16 por vista,
los bits de probabilidades, las etiquetas de bloques y las comparaciones.
El resumen de cada banco está en `banks.<banco>`.

- `parity` compara el prefijo original con los bloques de GP1. Se validan
  tanto la huella del WAV completo como los bytes F32LE de cada bloque
  usado. `bits_changed` cuenta probabilidades cuya representación difiere.
- En `pairs["A/B"]`, `views` detalla cada máscara por separado y `role`
  compara la máscara A con la B en los mismos PCM. Las columnas de
  `ranks` y `frames` son el resultado después del cambio, las filas
  corresponden al anterior. `first` y `second` identifican siempre las
  posiciones físicas fijas del par. `V`, `B` y `U` indican voz, fondo
  y bloque omitido.
- `changes` incluye cruces hacia o desde empate. `flips` exige saltar
  de un lado al otro. Ambos comparten el denominador `total` con datos
  suficientes en las dos máscaras. `coverage_lost` y `coverage_gained`
  cuentan transiciones desde y hacia una clasificación disponible.
  `shift_tenths` usa la diferencia posterior menos la anterior y
  percentiles de rango superior más próximo, en décimas de dB.
- `first_to_window` y `second_to_window` comparan cada máscara contra
  la referencia sintética. `suppress_first_160_ms` compara A/B con
  A160/B, donde cambia el PCM de la primera posición. La vista
  `first` puede cambiar también de máscara. Las vistas `second` y
  `window` mantienen sus etiquetas fijas.
