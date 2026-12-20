# VD86-S · Interferencias sintéticas en cuatro condiciones

Simulación de laboratorio sobre la misma síntesis principal Qwen3-TTS de
[VD54-C](VOICE_DESIGN_MIX.md). Los niveles, las reflexiones y las voces de
fondo son condiciones de ensayo. Se desconoce cómo representan una vivienda
o dos salas físicas. Estos resultados carecen de autoridad para admitir
órdenes o atribuir una voz a alguien.

## Entradas y separación de la evaluación

`fresh_mix.mix(seed, raw, profile, background=None)` devuelve `(pcm, marks)`.
La semilla es un `int` de Python entre 0 y 2³¹−1. Las ondas de entrada son
vectores NumPy mono f32LE finitos, a 24 kHz, de 1 a 119 cuadros enteros de
1.920 muestras. Se admiten vectores de sólo lectura y picos nativos mayores
que uno. La ganancia conserva las proporciones de la señal principal.

La selección de la segunda síntesis y la verificación de su procedencia
corresponden al productor antes del ensayo. Sólo `overlap` acepta y exige
esa segunda onda. El mezclador rechaza dos ondas iguales muestra a muestra.
No puede distinguir locutores ni comprobar el origen a partir de los valores
numéricos. No recibe nombres, textos, etiquetas, predicciones ni identificadores.

El PCM es mono a 16 kHz, en cuadros de 1.280 muestras, con un máximo de 187.
Es float32 con valores exactos S16/32.768. Para el WAV se extraen los bytes
con `(pcm * 32768).astype("<i2").tobytes()`. Comprobar su SHA-256 contra
`pcm_sha256` y conservar aparte la huella del WAV. Para lectura ciega usar
sólo los cinco campos de [VD54-E](VOICE_DESIGN_ADAPTER.md) en el manifiesto.
Las marcas se reservan para evaluación. VD54-D y VD54-E mantienen su
inventario histórico de dos perfiles.

## Receta

El orden es `near`, `far`, `overlap`, `music`. Las dos primeras condiciones
llaman a `voice_design_mix.mix` sin cambios. Las otras dos usan las marcas,
la ganancia directa y la geometría de `far`. Se reconstruye en float64 su
mezcla anterior al redondeo con el mismo filtro, ecos y ruido de VD54-C.
Las interferencias se suman en float64. Se redondea la suma una sola vez
al entero más cercano con empate al par. La referencia `far` ya redondeada
sólo sirve para comprobar que el PCM compartido cambia.

- **Habla superpuesta**. Reproducir una vez la segunda síntesis con retardo
  de `20 * (1 + (seed // 4) % 3)` ms desde el inicio de la principal. Tras el
  remuestreo de VD54-C, aplicar el FIR simétrico `[1, 4, 6, 4, 1] / 16`
  centrado, con extensión por ceros. Recortar el fondo únicamente al final del
  archivo. Al menos un bloque nativo de 20 ms con RMS ≥ 0,002 debe caer en el
  intervalo de la síntesis principal. Ese intervalo incluye pausas internas.
  El criterio no demuestra dos voces activas al mismo tiempo.
- **Música**. Durante todo el archivo, sumar cuatro senos de 196, 247, 294 y
  392 Hz. Para `p = 2π * (seed % 997) / 997`, las fases son `p, 2p, 3p, 4p`.
  Aplicar la envolvente `0,65 + 0,25 cos(4πt+p) + 0,10 cos(πt+p)` con
  `t` en segundos desde el inicio del archivo.
- **Nivel**. Calcular el RMS de la interferencia en toda su reproducción y
  en la intersección con `[onset, end)`. Escalar con una sola ganancia para
  que el mayor sea 0,50 veces `direct_rms` en habla o 0,25 en música.
  El nivel de referencia incorpora la limitación de pico de la principal.
  Son relaciones de RMS antes de cuantizar. Los picos instantáneos pueden
  superar los de la voz.

## Coordenadas y evidencia

Las marcas de VD54-C siguen refiriéndose a la principal. Las coordenadas
a 16 kHz son intervalos semiabiertos. `phase = 320 * (seed % 4)`,
`onset = 38400 + phase` y `end = onset + raw_samples * 2 / 3`.
`active_onset`, `active_end` y `active_blocks` se calculan sobre bloques
nativos de la principal. `room_end` incluye sus reflexiones. La cola se
mide desde el cuadro que cubre `end` y puede contener interferencia incluso
después de `room_end`. No se infiere silencio ni un veredicto de cola.

En los perfiles nuevos, `noise_rms` sigue midiendo el ruido de VD54 y
`mixed_rms`, `mixed_peak`, `clipped` y `pcm_sha256` describen el resultado.
Se añade sólo el objeto `interference` con las siguientes marcas.

| Campos | Significado |
| --- | --- |
| `onset`, `end` | Intervalo reproducido de la interferencia, en muestras a 16 kHz |
| `raw_samples`, `raw_sha256`, `delay` | Longitud y SHA-256 de la segunda onda f32LE completa y retardo en muestras a 16 kHz. En música son nulos |
| `truncated` | Se perdió parte del fondo al alcanzar el fin del archivo |
| `gain`, `target_rms` | Multiplicador aplicado y nivel objetivo |
| `peak`, `rms`, `overlap_rms` | Pico absoluto, RMS reproducido y RMS en la intersección después de aplicar la ganancia y antes de cuantizar |

## Descartes y repetición

Sólo un `ValueError` con un único código incluido en `MIX_FAILURES` permite
registrar una ausencia acústica. Conservar el intento y su motivo en el
denominador, sin volver a sintetizar, buscar otro fondo ni elegir por lectura.

| Código | Condición |
| --- | --- |
| `vd54_no_activity`, `vd54_no_baseband` | Principal sin bloque activo o sin señal tras el filtro |
| `vd54_saturation` | Código extremo S16, fuera de rango o no finito al cuantizar |
| `vd86_background_no_activity` | Fondo hablado sin bloques activos |
| `vd86_no_overlap` | Toda su actividad cae fuera de la ventana principal |
| `vd86_background_no_baseband` | Interferencia filtrada sin energía en la intersección |
| `vd86_no_interference` | Ningún código S16 de la intersección cambia respecto de `far` |

Los errores `vd54_seed`, `vd54_native`, `vd86_profile`, `vd86_background`,
`vd86_same_background` y cualquier error imprevisto invalidan la entrada.
Registrar versiones de Python y NumPy y huellas de ambas recetas. La prueba
`test_pinned_artificial_bank_readonly_pure_in_both_orders` fija las cuatro
huellas S16 de rampas artificiales con semilla `2026122003`, compara las
marcas en ambos órdenes y verifica las entradas y el estado aleatorio global.
