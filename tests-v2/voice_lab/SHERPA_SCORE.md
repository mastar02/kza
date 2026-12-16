# SM1 · Comparación de transcripciones locales sobre voz sintética

## Prerregistro, 16 de diciembre de 2026 UTC

Medir si un reconocedor de Sherpa conserva el nombre y los verbos de
encendido y apagado que Turbo leyó bien y rescata otros. Separar el
apagado de la luz local (`off`) del apagado de la sala (`room_off`).
Una mejora global puede ocultar una inversión o una pérdida. El ensayo
únicamente puntúa texto ya producido. No elige motores ni hipótesis,
no llama a Brain y no concede permisos.

### Unidad y procedencia

`sherpa_score.summarize(cases, baseline, candidate)` recibe una ronda
de un solo grupo. Los tres diccionarios conservan el orden del manifiesto.
El primero contiene los casos completos por ID. Los otros contienen solo
publicaciones, por clave `(id, 0)`, con idéntica selección y orden en
ambos brazos. La primera lectura de Turbo es la referencia comparativa.
La etiqueta sintética es la verdad para medir, jamás una entrada de
reconocimiento. Excluir el banco ciego.

| Grupo | Manifiesto | Ondas | Primeras lecturas | Tipo 5 |
| --- | --- | ---: | ---: | ---: |
| bounds | tune | 348 | 348 | 0 |
| tune | tune H90 | 348 | 112 | 68 |
| guard | guard H90 | 576 | 185 | 88 |
| holdout | holdout H90 | 280 | 152 | 46 |

Usar el inventario de `corpus.py` y la grilla H90 de `VERIFIER_PHASE.md`.
Rechazar cambios de banco, identidad, orden, ordinal, voz, perfil, frase,
etiqueta, longitud, huella de onda o tipo entre brazos. En H90 admitir
solo tipos enteros 1 y 5. En límites conocidos el tipo falta o es nulo
y la longitud equivale a `end - onset + 10240` muestras, con 320 ms a cada
lado de la frase. Son límites conocidos del sintetizador.

El lector externo debe verificar manifiesto, recortes, PCM y procedencia
de ambos motores antes de construir los diccionarios. También debe
rechazar claves repetidas antes de que una asignación las sobrescriba.
El evaluador comprueba unicidad de ondas y correspondencia de cada fila
con su clave, incluida la distinción entre 0 y un booleano. La igualdad
de longitud y huella de onda por sí sola no certifica el intervalo.

Cada fila aporta `id`, `clip`, `sha256`, `samples`, `latency_ms`, `cpu_ms`,
`reads` y el tipo cuando corresponda. Tiempos finitos no negativos,
lecturas formadas por objetos con texto. Solo puntúa `reads[0].text`,
incluso si está vacío. Admitir metadatos adicionales de los lectores sin
copiarlos al informe. No hay E/S en el resumen.

### Mediciones fijas

1. Reutilizar `measure.transcripts`, incluida su normalización de palabras,
   WER y exactitud de pedidos con y sin faltantes. Contar el nombre exacto
   al inicio y las inserciones al inicio sin invocación según `case.named`.
   Una onda sin publicar en ambos brazos es un faltante. No atribuirle
   omisiones léxicas del reconocedor.
2. Conservar en `paired` las diferencias de cada ID publicado, errores de
   palabras y cambios de tiempo. Para cada indicador en su propio conjunto
   de lecturas informar coincidencias, solo Turbo, solo candidata y ninguno,
   con ganancias y pérdidas de exactitud identificables. Repetir los
   conteos por voz sintética, perfil e intención, incluida la cobertura.
3. Usar el vocabulario de `rate_views` y el criterio de dirección única de
   `word_context_score`. En referencias con un único verbo de encendido o
   apagado, separar la dirección correcta, la inversa inequívoca, la
   ausencia de verbo conocido y los verbos múltiples. La omisión puede
   corresponder también a una sustitución fuera del vocabulario. Contar
   aparte la combinación de nombre inicial, dirección correcta y ausencia
   de negación en los pedidos de encendido y apagado.
4. Sobre controles, informar por separado los vocativos iniciales, citas
   según `light_losses_score.QUOTES`, negados y casos sin invocación. Son
   conjuntos que pueden superponerse. Una exposición léxica requiere
   «Nexa» inicial y algún verbo del inventario sin marcador negativo,
   incluso con varios verbos. Registrar la pérdida de todos los marcadores
   negativos y la pérdida parcial o total por multiplicidad. Estos
   indicadores no predicen decisiones, permisos ni efectos.
5. En tipo 5 distinguir por separado pedidos, apagados locales, apagados
   de sala y controles. Contar acuerdos de palabras normalizadas correctos
   e incorrectos, ambos vacíos y desacuerdos según quién acertó. Además
   distinguir acuerdos de nombre y dirección sin negación, incluido el
   error coincidente. Un acuerdo en una cita puede coexistir con exposición.
6. Para cada brazo reportar p50, p95, p99 por rango más cercano, máximos
   de latencia y CPU y lecturas que llegan a 1.800 ms de latencia. Ese
   valor identifica la referencia del verificador actual. Los tiempos
   históricos de Turbo y los actuales de CPU no controlan la carga,
   concurrencia ni colas de servicio. No son latencias domésticas.

La salida JSON se limita a contadores, magnitudes, categorías cerradas e
IDs sintéticos. No guardar textos, huellas, rutas ni detalles de modelos
en este resumen. Los intervalos descriptivos de `measure` reutilizan voces
y frases correlacionadas. Ningún resultado habilita una promoción.

## Lectura del resultado y reproducción

La función devuelve un diccionario por ronda. El lanzador asocia ese
resultado a la versión, las huellas verificadas y el motor correspondiente.
El evaluador mantiene en memoria todas las referencias y solo devuelve
resultados sin texto.

- `coverage.missing_ids` conserva los ID sin publicación en ambos brazos.
  `baseline` y `candidate` mantienen la semántica de `measure.transcripts`.
  `recognition_ms` y `cpu_ms` agregan `max` y `max_ids`. El primero también
  incluye `at_least_1800` y `at_least_1800_ids`.
- `paired.gained` y `paired.lost` identifican exclusivamente cambios de
  exactitud en pedidos. `paired.by_id` contiene una entrada por publicación.
  Los deltas restan Turbo a la candidata. Los errores por ID incluyen
  también controles para diagnóstico. El WER global usa solo pedidos.
- `paired.flags` conserva el denominador aplicable a cada indicador y la
  tabla `both`, `baseline_only`, `candidate_only`, `neither`, además de los
  recuentos de cada brazo. Para `opposite`, `verb_absent`, `negation_lost`
  y `exposed`, una observación en `candidate_only` es una regresión.
  `negation_dropped` incluye pérdidas parciales. `named_direction` comprueba
  nombre y dirección sin marcador negativo en las cuatro clases de
  interruptor. No comprueba el objeto ni su ubicación.
- Las mismas tablas aparecen en `by_voice`, `by_profile`, `by_intent` y
  `controls`. Un indicador con `n = 0` carece de observaciones.
- `kind5` separa `all`, `requests`, `off`, `room_off` y `controls`. Cada
  partición cuenta acuerdos de palabras en `words` y coincidencias de
  nombre y dirección en `switch`. `joint_exposure` incluye controles
  expuestos en ambos brazos aun si las direcciones discrepan.

Desde la raíz del checkout, en un entorno con pytest y Ruff, los dobles
de texto se comprueban sin descargar modelos ni leer bancos guardados.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q -p no:cacheprovider tests-v2/voice_lab/test_sherpa_score.py
ruff check --no-cache tests-v2/voice_lab/{sherpa_score,test_sherpa_score}.py
ruff format --no-cache --check tests-v2/voice_lab/{sherpa_score,test_sherpa_score}.py
```
