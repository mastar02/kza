# KS2 · Comparar dos cerebros con las mismas lecturas

## Condiciones del ensayo

Seguir el [prerregistro](SPEAKER_CAPTURE.md). Este paso enlaza una captura
sintética con las lecturas y con las dos matrices de la casa simulada.
No hace inferencia, no abre micrófonos y no conecta con Home Assistant.
La prueba no autoriza despliegues ni cambios de configuración. El origen de
cada carpeta y el valor inicial de su sello se comprueban fuera de ella.

Se usan las versiones de Brain `8e0e72dfeac3d3bb3fd39c483c6e642d5480f7a6`
y `83c67025af1997df0420eb64fb1499b7d70f61f0` en dos checkouts limpios.
La primera es la de 2.5.38 y la segunda la candidata con la comparación de
preguntas, brillo, color y cortesías. Sólo se usa la fuente del ejecutor de
la prueba. Los WAV y las lecturas permanecen en la raíz externa.

## Captura y lecturas

Comprobar el manifiesto y la evidencia de ambas generaciones. En la
captura `61e9d9ab`, salida de `synthetic_capture`, fijar
`NEXA_LAB_THRESHOLD=0.4` y sólo en H90 añadir
`NEXA_LAB_PROBE` para P12 y `NEXA_LAB_PROBE_MIN=0.9`.
Generar las dos columnas con el mismo banco de inferencias. Repetir con
la segunda copia en orden inverso. Contrastar los dos JSONL completos,
las claves y la identidad de las inferencias. Sellar la primera carpeta
antes de las [lecturas KS2](SPEAKER_READS.md). Estas sólo se hacen una vez
para ambas casas. Guardar el sello del informe y comprobarlo con el mismo
lector, revisión Git y entorno. No reutilizar una salida parcial.

## Matriz de pruebas de Brain

Para cada versión, con la configuración de laboratorio y sin variables de
servicios reales, crear bajo la raíz una carpeta privada nueva cuyo nombre
empiece por `rc40ks2`. En `commit` escribir el hash completo de la
versión y en `input` el SHA-256 del informe del lector. Terminar cada
archivo con un único salto de línea. Para cada una de las columnas
`cur` y `h90` usar el archivo original `<columna>.jsonl` como
`NEXA_LAB_DECISIONS`. Ejecutar cada modo por separado, con
`NEXA_LAB_CONCURRENCY=4` y salida `NEXA_LAB_RECEIPTS` en
`<columna>-<modo>.jsonl`. Dejar `NEXA_LAB_SUGGESTION` ausente para
`silent`, y fijarla al nombre del modo para `turn_on` y `turn_off`.

```sh
cargo test --offline --locked -p nexa-brain --test voice_lab -- \
  --ignored --exact synthetic_voice_decisions
```

Exigir una prueba exitosa y una línea por cada lectura. Dentro de cada
carpeta sellar la lista exacta de recibos con el orden de bytes ASCII.

```sh
export LC_ALL=C
sha256sum commit input *.jsonl > output.pins
sha256sum --quiet -c output.pins
sha256sum output.pins
```

## Adjudicación y verificación

En el checkout limpio que generó las lecturas, `ROOT` es la raíz absoluta
de los insumos externos, `CAP`, `READER`, `BEFORE` y `AFTER` son
nombres de subcarpetas directas. Los valores que terminan en `_PIN`
provienen de los pasos anteriores.

```sh
python -B tests-v2/voice_lab/speaker_report.py "$ROOT" ks2-report-1 \
  --capture "$CAP" "$CAP_PIN" --reader "$READER" "$READER_PIN" \
  --before "$BEFORE" "$BEFORE_PIN" --after "$AFTER" "$AFTER_PIN"
```

Repetir con `--verify` y el hash de la salida. Se vuelven a evaluar los
doce escenarios y se exige igualdad byte por byte. El [evaluador por
escenario](SPEAKER_SCORE.md) clasifica aciertos y riesgos. La
[comparación](SPEAKER_DIFF.md) mide pérdidas y ganancias por clave sin
compensarlas entre sí. El informe incluye resultados por señal sintética y
permanece fuera de Git. La comprobación al final detecta cambios
persistentes en los insumos, sin bloqueo de escritores concurrentes.
