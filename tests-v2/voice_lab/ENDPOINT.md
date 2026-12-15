# Espera al final de la frase

Ensayo propuesto para [la captura nativa del laboratorio](README.md).
La pregunta es cuántas correcciones tardías logra incluir el recorte y qué
demora o pérdidas añade la espera. Se trabaja sólo con bancos sintéticos
validados y el simulador doméstico. El ensayo no habilita despliegues.

## Alcance

`experiment.py` admite `--settle-ms 0|720|800|880` en modo `native`.
Omitir la opción y pasar cero conservan la captura original. Para los otros
tres valores se compila el test `synthetic_capture` con las características
`hardware,voice-lab`. La opción se fija por tubería en ese test y afecta a
la terminación post-wake principal y a la provisional cuando existe. La
lectura del parámetro pertenece al test. El servicio desplegado carece de
una opción de entorno para activarlo.

Cuando se acumulan al menos 240 ms con probabilidad de voz de 0,5 o más,
el cierre habitual exige además que hayan pasado los milisegundos indicados
desde el último bloque con voz o con nivel fuerte, el que haya ocurrido más
tarde. Un nivel fuerte alcanza al menos el 45 % del pico de voz. Los bloques
con voz pueden ser intermitentes. La duración se mide en audio capturado.

El límite post-wake sigue siendo de cinco segundos. Agotar el tiempo sin
cumplir las condiciones de cierre puede dejar la captura incompleta. No se
despacha una frase marcada como incompleta. Siguen vigentes los requisitos de
evidencia y el cierre rápido de una frase ya pronunciada en el búfer anterior
a la detección. Una corrección que empiece después de cerrar el recorte sigue
fuera de él. La espera por sí sola no prueba la intención de una persona.

## Comparación reproducible

Usá el checkout limpio de desarrollo en Linux y las variables de
[preparación](README.md#preparación). En este ejemplo, `$P12` es el archivo
local del clasificador que se desea comparar y `$BANK` apunta al banco
congelado de ajuste. Se usa el clasificador principal solo. Mantené la
selección de detectores, los modelos, la carga del simulador y la
configuración de ASR idénticos en ambos lados.

```sh
python "$L/experiment.py" "$BANK" "$ASSETS" "$LAB/base" \
  --engine turbo --models "$MODELS" --ort "$ORT_DYLIB_PATH" \
  --wake "$P12" --primary-only --threshold 0.90 --settle-ms 0

python "$L/experiment.py" "$BANK" "$ASSETS" "$LAB/espera-800" \
  --engine turbo --models "$MODELS" --ort "$ORT_DYLIB_PATH" \
  --wake "$P12" --primary-only --threshold 0.90 --settle-ms 800 \
  --compare "$LAB/base/report.json"
```

Repetí con 720 y 880 en directorios nuevos. Para los negativos usá `guard`
con su propia referencia y salidas independientes. El código de salida 3
conserva la evidencia y señala bloqueos de revisión. El 2 indica una prueba
incompleta. No compares resultados de bancos distintos. Separá siempre los
datos de ajuste de la validación reservada.

## Evidencia

- `run.json` registra `capture.settle_ms`. Los valores positivos se comprueban
  contra cada fila de `capture.jsonl` antes de simular decisiones. En las
  referencias históricas sin este campo se usa el valor predeterminado para
  comparar metadatos. Verificá el commit y el código de los pilotos manuales.
- `result.endpoint` separa el total, los pedidos y los controles.
  `incomplete` y `no_speech` cuentan terminaciones del detector y pueden
  superar la cantidad de frases. Un contador ausente en datos anteriores
  figura como `null`. `not_published` cuenta las entradas sin recorte publicado.
- `first_end_ms` usa el final del primer recorte publicado menos el final
  marcado en el WAV. El valor negativo indica un corte temprano. `early`
  cuenta estos casos. Son tiempos de audio. La latencia de cómputo, de red,
  del parlante y del dispositivo queda fuera de esta medida.
- `result.paired.endpoint.first_end_shift_ms` calcula la diferencia de la
  candidata respecto de la referencia por entrada, sólo cuando ambas
  publicaron. Informa el denominador y los percentiles p50, p95 y p99.
  `lost_publications` y `new_publications` cuentan por separado los casos
  ausentes en uno de los dos lados. El cálculo se puede reconstruir con
  `endpoint.first_end_offset_ms` de cada `report.json`.
- `--compare` identifica un cambio de espera como `segmentation`. La misma
  entrada al ASR puede coexistir con metadatos de captura distintos.
  Revisá también las acciones indebidas, los duplicados, las consultas y los
  pedidos que funcionaban y dejaron de funcionar. Una reducción de efectos
  indebidos en negativos no compensa pérdidas de pedidos en otra grilla.

Las pruebas de límites se pueden ejecutar sin modelos mediante
`cargo test --locked --offline -j1 -p nexa-audiod --features voice-lab --lib endpoint::`.
