# SF-W1 · Fase de las dos vistas de activación

## Protocolo del 17 de diciembre de 2026 antes de las lecturas

Se comprueba si desplazar el instante de llegada respecto al remuestreo
puede cambiar un cruce acústico con exactamente el mismo audio.
Ensayo exploratorio. En [MA1](MA1_BRIDGE.md) ya se conoce el resultado
de la pareja 0. Tomar sus 32 señales sintéticas completas, las cuatro voces
en los cuatro perfiles, por separado para el apagado literal y el control
fonético. Se controla el sello del inventario y de las 640 ondas originales.
No hay captura física, diálogo, STT, admisión ni acciones.

Con [el ensayo nativo](../../crates/nexa-audiod/tests/wake_phase.rs) en
`4fd3adb7b37bf96e9ab377dc7e1a7300c01a407a`, fijar cada vez el estado
inicial del banco. Ensayar una pasada sin silencio agregado y otras
once tras 30 a 40 cuadros nulos de 1.280 muestras (80 ms). Un cuadro
desplaza 128 muestras la frontera en la vista 11/10 y 256 en 12/10.
Las diez fases calientes son los prefijos de 30 a 39. El de 40 es una
réplica de control. La condición fría tampoco se suma a las diez fases.
Repetir con la secuencia entera invertida, sin invertir las ondas.

* 384 filas por dirección, orden y cantidad exactos. Todas las series
  se guardan en la representación binaria de los valores f32 como u32.
  Reconstruir el máximo cuadro por cuadro en el reloj del original a
  partir de las dos vistas. Rechazar lo que no se pueda reproducir.
* Verificar identidad completa entre órdenes, primario caliente común,
  ausencia de activaciones en el prefijo, serie caliente común cada
  diez fases en 11/10 y cada cinco en 12/10. Contar discordancias
  sin esconder la peor fase. Si fallan controles de repetibilidad o
  de calentamiento, suspender la atribución a fase.
* Medir si hay cruce de 0,40 en el primario y de 0,55 en las vistas
  y su máximo dentro del WAV, y si hay al menos un cruce en cualquiera.
  Separar presencia, variación del primer cuadro y de su instante entre
  fases. Registrar cuántas ondas siempre, a veces o nunca cruzan, y
  el número de fases por onda. No seleccionar fases por resultado.
* Contrastar aparte el VAD frío y el de 30, 31 y 40. Para medir edad
  de voz en el primer cruce extra, fijar el VAD frío e inspeccionar
  los 24 cuadros anteriores, sin incluir el del cruce. Umbral 0,35.
  Registrar si falta voz, si su edad es de 1 a 17 cuadros o si ya es
  de 18 a 24. Es sólo una condición temporal previa a los demás filtros.
  No equivale a reproducir la máquina de estados ni a saber si se entregó
  una orden. La réplica de VAD no se supone periódica.

Cada corrida usa una ruta privada y nueva para su JSONL. En la segunda
establecer `NEXA_SFW_REVERSE=1` y elegir otro nombre de archivo.

```sh
export NEXA_SFW_ROOT="$L" ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
export NEXA_SFW_OUT="$L/sfw1-forward.jsonl"
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test wake_phase synthetic_wake_phase -- --ignored --exact --nocapture
```

Sin modificar el detector o sus límites a partir de este análisis.
Una dependencia de fase sería motivo para una prueba posterior con
contrastes independientes, controles negativos y la captura completa.
