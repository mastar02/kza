# VD54-C · Dos condiciones por síntesis

Protocolo previo del 20 de diciembre de 2026 UTC. Parte de la
[matriz VD54-A](VOICE_DESIGN_MATRIX.md) en `2b112835`. Cada intento conserva
su resultado, incluidos los fallos. Una misma síntesis válida da una mezcla
`near` y una `far`. Son dos observaciones emparejadas del mismo guion y
síntesis. No se generan voces de fondo, muestras nuevas ni mejores tomas.

## Entrada y salida

`voice_design_mix.mix(case, raw, profile)` sólo consulta `case["seed"]`.
Acepta un entero entre 0 y 2³¹−1 y una señal mono NumPy f32LE finita a
24 kHz, de 1 a 119 cuadros completos de 1.920 muestras. Admite entradas de
sólo lectura y amplitudes mayores que uno. No recorta silencios ni picos.
Una entrada inválida o sin actividad produce `ValueError`. Conservar el fallo
en el registro nativo, sin sustituir la onda ni elegir por transcripción.

Devuelve el par `samples, marks`. La señal a 16 kHz es float32 y cada muestra
representa exactamente un código S16 dividido por 32.768. Para extraer el
PCM del WAV usar `(samples * 32768).astype("<i2").tobytes()`. No aplicar otra
normalización. `raw_sha256` identifica los bytes f32LE de entrada y
`pcm_sha256` los S16LE de salida, ambos sin cabecera. Registrar aparte la
huella del WAV y las versiones de ejecución, incluida NumPy.

## Geometría para puntuar

Todos los intervalos son semiabiertos y sus coordenadas absolutas están en
muestras a 16 kHz. Las marcas se reservan para la evaluación posterior. Los
lectores y el detector reciben la señal sin indicios de actividad ni texto.

- `phase` vale `320 * (seed % 4)`. El contenido nativo completo ocupa
  `[onset, end)` desde `38400 + phase` (2,4 s más 0, 20, 40 o 60 ms)
  y dura `raw_samples * 2 / 3`. `samples` en las marcas es la longitud total.
- `[active_onset, active_end)` abarca desde el primer bloque activo hasta
  el final del último, incluidas las pausas. Se usan bloques nativos de 20 ms
  consecutivos sin solapar, RMS ≥ 0,002 antes de filtrar, escalar o mezclar.
  Cada bloque de 480 muestras ocupa 320 en el WAV. `active_blocks` cuenta
  sólo los activos. Esta referencia energética no identifica palabras.
- Tras redondear `end` hacia arriba a un cuadro de 1.280 muestras, sumar 66
  cuadros hasta un máximo total de 187 (14,96 s). `tail_frames` mide la
  cola efectiva. `tail_shortened` y `tail_missing_frames` indican el recorte
  de cola. `room_end` incluye el retardo de la última reflexión. Después
  quedan al menos 35 cuadros completos. Cubren 9 de cierre ordinario y
  los 24 siguientes de `command_tail.rs`. Una activación muy tardía con
  espera de 1,2 s sólo por voz previa puede agotar el margen. Medir el
  resultado del árbitro sin asignar silencio por construcción.

## Señal congelada

1. Calcular en float64. Interpolar por dos con ceros, filtrar a 48 kHz y
   diezmar por tres. FIR simétrico de 385 coeficientes, sinc a 7.500 Hz,
   ventana Kaiser β=10 y suma 2. Extender ambos bordes con ceros y compensar
   las 192 muestras de retardo antes de diezmar. En la grilla de 1 Hz se
   exige variación menor a 0,0001 dB hasta 7 kHz y rechazo mayor a 100 dB
   desde 8 kHz. Se comprueban además tonos y alias sobre el PCM final.
2. Mantener la misma realización de ruido en ambas condiciones. Usar
   `Generator(PCG64(seed)).standard_normal(n)` y los 64 coeficientes causales
   `0.82 ** k` desde k=0. Restar la media y escalar al RMS de fondo.
   Los ceros digitales de un cuadro completo impiden acreditar cola quieta.
3. Siguiendo los niveles de `corpus.mix`, en `near` usar RMS directo 0,055
   y fondo 0,00055 sin ecos. En `far` usar 0,016 y 0,0017 y sumar copias
   directas a 27, 58 y 110 ms con factores 0,31, −0,18 y 0,10.
4. Dividir el objetivo por el RMS directo íntegro con piso 0,0001. Limitar
   la ganancia común de la señal y sus copias para que su pico no supere
   0,82 ni 0,94 menos el pico del fondo. Mezclar y redondear **una sola vez**
   al entero más cercano, con empate al par. Se rechazan los extremos S16.
5. `raw_over` cuenta muestras nativas con valor absoluto mayor que uno.
   Se registran `raw_peak`, `raw_rms`, `direct_gain`, `peak_limited`,
   `direct_rms` tras la ganancia, `noise_rms`, `mixed_rms`, `mixed_peak`
   y `clipped` en el PCM final. Los ensayos sintéticos no miden el entorno
   real ni otorgan autorización de actuación.
