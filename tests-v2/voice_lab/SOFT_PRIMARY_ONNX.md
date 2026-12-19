# HF30-V2 · Fin de captura con voz sintética y Silero

HF30 se descartó para uso en vivo. El criterio experimental está aislado
en `endpoint/soft_onnx/candidate.rs`, compilado únicamente en pruebas
con `hardware` y `voice-lab`. La referencia usa `PostWakeEndpoint`.
El candidato evalúa su cierre adicional sólo mientras la referencia
sigue escuchando. Ambos reciben el mismo RMS y el mismo VAD de Silero
en cuadros de 80 ms. La marca primaria cae al final del cuadro que cubre
400 ms desde `onset`. Una segunda marca a 640 ms mide sensibilidad.
Son marcas impuestas incluso en citas y omisiones. BA15 no anota el final
del nombre. El ensayo aísla el cierre y no mide detección natural,
transcripción, admisión, acciones ni latencia de servicio.

## Universo y señal

Se verifica [BA15](ADDRESSED_CONTROLS.md) completo en `ba15-bank-a`
(1.152 WAV y 143.349 cuadros). El banco es conocido. Se separan voces
y guiones antes de medir. Se excluye `overlap` para evitar una segunda
voz y se conservan `near`, `far` y `pause` en las seis categorías.

| Parte | Índices de voz | Claves | Pedidos | Controles |
| --- | --- | --- | ---: | ---: |
| Diseño | 0 | 1, 5, 9 | 9 | 45 |
| Validación | 1, 2, 3 | Las otras nueve | 81 | 405 |

La condición principal es `400-SoftRaised`. Desde la muestra que sigue
a la marca se atenúa la onda completa con ganancias fijas de 0,125,
0,375 y 0,16 respectivamente. Se suma ruido cíclico de los primeros
20 cuadros de la propia onda, con una sola escala a RMS 0,0029
(0,0032 en `far`). Las dos transiciones duran 5 ms. `Soft` conserva
la atenuación con fondo adicional a 0,00055 (0,0017 en `far`).
`Raised` eleva el fondo sin atenuar. Se conserva la voz de origen,
su duración y la variación de nivel entre cuadros. Silero reinicia su
estado antes de cada estímulo. Las seis condiciones por onda son
contrastes emparejados y no aumentan el número de pedidos.

## Repetición en Linux

Como `yo` desde el checkout de desarrollo, usar la raíz privada del
laboratorio `$L` fuera de Git. Debe contener el banco y los dos activos.
Cada archivo de salida debe ser nuevo.

| Archivo relativo a la raíz | SHA-256 |
| --- | --- |
| `ba15-bank-a/manifest.jsonl` | `44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf` |
| `assets/models/vad/silero_vad.onnx` | `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3` |
| `assets/lib/libonnxruntime.so` | `12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b` |

```bash
set -eu
for part in design validation
do
  for order in forward reverse
  do
    test ! -e "$L/hf30-v2-$part-$order.json"
    ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so" NEXA_HF30_ROOT="$L" \
    NEXA_HF30_PART="$part" NEXA_HF30_ORDER="$order" \
    cargo test --offline --locked -p nexa-audiod --features hardware,voice-lab \
      --lib endpoint::soft_onnx::synthetic_ba15 -- --ignored --exact --nocapture
    test -s "$L/hf30-v2-$part-$order.json"
  done
  cmp "$L/hf30-v2-$part-forward.json" "$L/hf30-v2-$part-reverse.json"
done
```

## Qué identifican los sellos

En el informe `hf30-v2`, `ba15_manifest_sha256` cubre los bytes del
manifiesto. Cada WAV se verifica contra su entrada antes de procesarlo y
de nuevo antes de publicar. `silero_vad_onnx_sha256` y
`onnxruntime_so_sha256` fijan el modelo y la biblioteca cargada.

`source_sha256` identifica por ruta los bytes de fuente al compilar.
Incluye el cierre de referencia, candidato, ensayo, lector y pruebas,
`CommandTails` y su instrumentación, `PrefixGuard`, DSP, contratos de
audio y adaptador ONNX. También identifica los manifiestos de Cargo y
el archivo de bloqueo. `runtime.rs` y la prueba `primary_peak.rs` son
referencias del recorrido normal. No se ejecutan al medir BA15.
Estos sellos no identifican el binario ni la versión del compilador.

`trace_sha256` cubre los pares de RMS y probabilidad VAD por cuadro,
en ese orden, como dos `f32` little-endian. El sello del informe impreso
en consola corresponde al JSON publicado completo. Exigir informes
idénticos en ambos sentidos. Para comparar con `hf30-v1` de `87baa516`,
comparar los campos `rows` y `stats` de la misma parte y sentido.

## Interpretación

`edge` es la primera muestra tras el cuadro de disparo. `end` y
`stop` son los finales exclusivos de la anotación y de la captura.
`intact` comprueba cobertura sin veto, incluso en los intentos que
no se entregan. `quiet` requiere cierre y veredicto de cola quieta
tras `post_close_frames` cuadros (actualmente 24). `armed`
indica un inicio apto. `six_vad` y `six_joint` cuentan entre éstos las
rachas de seis cuadros con VAD ≥ 0,8 y, en la segunda cuenta, también
RMS de 0,006 a menos de 0,008. Son cotas superiores al cierre.

`gains` exige un pedido antes incompleto que ahora cierra, cubre
`[onset, end)`, conserva el prefijo sin veto y supera la comprobación
real de cola. Los demás cambios, incluidos todos los de
controles, suman `vetoes`. Descartar la variante si hay algún veto,
si las pasadas difieren o si la condición principal de validación no
recupera pedidos. Un resultado favorable sólo justifica medir la cadena
completa. Los informes deben permanecer en la raíz privada.
