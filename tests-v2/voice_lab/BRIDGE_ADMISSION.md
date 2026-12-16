# BA1 · Admisión y exposición de los aportes P12

Protocolo previo sobre `de4aa9da60bf50c5e7b5144c6caf3f03e781fd45` de KZA.
El ensayo usa exclusivamente WAV sintéticos, lecturas congeladas y recibos
de Brain simulado por recorte individual. No mide interacción continua,
latencia, permisos reales ni respuesta de ningún dispositivo. Nada en este
informe autoriza acciones, cambios de permisos o despliegue.

## Hipótesis y población

La sonda P12 subordinada a 0,90 podría recuperar consultas locales sin alterar
la conducta habitual. Una mejora de respuestas o de acciones confirmadas no
excluye una mayor exposición de controles en etapas previas. Se miden ambas
cosas por separado y se retienen los WAV que nunca se publicaron.

Usar los tres bancos de [la prueba de captura](BRIDGE_PROOF.md), con predicción
causal. Las cantidades de recortes, anteriores al ensayo de admisión, proceden
del [registro sintético](../../docs/research/2026-12-15-nexa-laboratorio-de-voz.md#aporte-de-p12-sin-sustituir-la-captura-habitual).
Separar los perfiles `silent`, `turn_on` y `turn_off`, todos con concurrencia 4.
El perfil describe la propuesta del doble de prueba cuando se lo consulta.
Contar las llamadas efectivas. No sumar los tres perfiles como muestras
independientes ni elegir uno por su rendimiento.

| Banco | WAV | Habituales | Nuevas acciones solicitadas | Nuevas consultas | Nuevos controles |
| --- | ---: | ---: | ---: | ---: | ---: |
| tune | 348 | 73 | 21 | 15 | 3 |
| guard | 576 | 120 | 0 | 0 | 45 |
| holdout | 280 | 119 | 14 | 7 | 12 |
| Total | 1204 | 312 | 35 | 22 | 60 |

## Condiciones de atribución

El llamador externo valida los SHA de manifiestos, capturas, listados de
prueba, lecturas y recibos, sus productores y su orden antes de presentar
los diccionarios. Conserva esas huellas junto al informe. La interfaz en
memoria no vuelve a abrir archivos, transcribir o ejecutar Brain.

- Recalcular por WAV `bridge_proof.compare` con `current`, `h90` y
  `subordinate`, incluida la previsión causal booleana del caso sellado.
  Exigir igualdad completa con el caso, sin alertas. Un aporte debe reunir
  todas las condiciones de `verified_extra`, incluida la identidad del
  primer recorte H90 y la ausencia de competencia habitual. Una coincidencia
  de ID, una etiqueta de tipo 5 o un cambio de acierto no bastan.
- Exigir la cuadrícula completa y el orden por WAV y posición. Validar
  muestras, metadatos, las dos lecturas Turbo con relleno de 320 ms, la
  comprobación de final de frase, el perfil y la huella de las lecturas en
  cada recibo. En recortes habituales, comparar contenido y puntuaciones
  de ambas lecturas sin sus tiempos. Los cambios de entrada invalidan el par.
- Conservar el veredicto de `measure.score`. Contrastar todos los campos de
  decisión habituales mediante `ablate_transcript.semantic`, que aparta
  tiempos, pico de concurrencia y la huella del archivo ya verificada.
  La deriva de recibos habituales se informa y bloquea el ensayo. No se
  cuenta como ganancia P12. Los efectos requieren plan, parámetros,
  destinos, estado confirmado y comprobación del final de frase.
- Una prueba de captura inválida, un recorte sin recibo o una mezcla de
  evidencias invalida el cálculo. Una puerta nula y la ausencia del campo
  `multi_rate_gate` se informan por separado. Si falta el campo, se conserva
  el diagnóstico y se bloquea la aceptación. Nunca se infiere una puerta
  positiva a partir del texto ni de la respuesta.

## Comparaciones fijadas

1. `current` muestra el resultado habitual sin P12 subordinada.
2. `all_new` muestra la corrida subordinada con todos los aportes y con
   los recibos realmente observados de la vía habitual. Medir aparte los
   117 aportes por banco, perfil y clase de referencia.
3. `closed_only` proyecta retener los mismos recibos habituales y solamente
   los aportes que ya fueron admitidos con `multi_rate_gate=matched`,
   `reason=verified_multi_rate_query` y ruta `PATH_TYPE_FAST_TIME`,
   `PATH_TYPE_FAST_DOMOTICS` o `PATH_TYPE_FAST_WEATHER`. En esta revisión,
   `dispatch.rs` y `pipeline/multi_rate.rs` restringen esa combinación a
   hora, estado de la luz o lectura meteorológica actual. Una ruta domótica
   por sí sola no distingue leer de actuar.

El selector solo consulta admisión, puerta, motivo y ruta. No usa etiqueta,
texto esperado, reproducción, respuesta, llamadas, efectos ni aciertos.
La proyección es retrospectiva y posterior a la admisión. No se afirma que
pueda impedir una llamada o un efecto ya observado. Conservar por separado
la exposición de **todos** los recortes nuevos y la de los descartados.

## Valor, exposición y criterios de descarte

- Distinguir acción confirmada y respuesta local correcta por los
  denominadores completos de pedidos, acciones y consultas. Exigir el
  valor de la casa simulada y la reproducción completada para acreditar
  una respuesta. Usar `measure.correct_reply` sin ampliar sus equivalencias.
  Informar las rutas de consultas seleccionadas sobre una referencia
  incompatible como intención falsa, aunque no haya sonido ni efecto.
  Distinguir dominio equivocado, respuesta sin valor acreditado y silencio.
- En cada grupo contar publicaciones, lecturas disponibles y consumidas,
  relecturas, admisiones, admisiones silenciosas sin efecto, llamadas al
  modelo simulado, respuestas, reproducciones, POST, historial, efectos,
  duplicados y planes inseguros. Distinguir número de WAV y número de
  operaciones. Un control publicado y leído sigue expuesto aunque Brain
  lo rechace en silencio. No equiparar una ruta a un POST.
- Bloquear por cualquier deriva habitual o pérdida de acierto, duplicado,
  plan inseguro o efecto sin acreditar, y por una puerta ausente o una
  admisión secundaria sin verificación. Para cada proyección exigir cero
  admisiones, respuestas, llamadas o efectos nuevos en controles retenidos,
  cero intenciones locales falsas y cero llamadas al modelo en los aportes
  retenidos. En `closed_only`, además, toda consulta retenida debe tener
  valor correcto y carecer de intentos de acción.
- Exigir al menos una ganancia de acierto atribuida a un aporte en ajuste y
  otra en primera reserva por perfil. La variante cerrada debe ganarlas por
  consultas locales. Ninguna ganancia neta compensa una pérdida. Señalar
  diferencias de decisiones entre perfiles y no promover una variante por
  un único perfil favorable.
- Evaluar por separado el requisito más estricto de **cero exposición nueva
  de controles** en la corrida real, desde la disponibilidad de lecturas,
  incluso si `closed_only` no retendría ninguna de ellas. Un resultado
  favorable de valor proyectado nunca acredita este requisito previo.

## Uso del evaluador en memoria

El protocolo anterior quedó fijado en `aefffa7b3f31c2005f7c95d9f738342ca9d130f4`.
No hay CLI de medición. El llamador que verifica los archivos construye
una entrada como la siguiente para cada uno de los tres bancos.

```python
from bridge_admission import report

banks[split] = dict(
    manifest=manifest,
    cases=bridge_cases,
    h90=h90_capture,
    current=dict(
        capture=current_capture, reads=current_reads,
        reads_sha256=current_reads_file_sha256, receipts=current_receipts,
    ),
    subordinate=dict(
        capture=subordinate_capture, reads=subordinate_reads,
        reads_sha256=subordinate_reads_file_sha256, receipts=subordinate_receipts,
    ),
)
# Después de reunir tune, guard y holdout en banks.
result = report(banks)
```

`manifest`, `cases` y las tres capturas son diccionarios en el orden original
por ID, como los de `recognize.indexed`. La prueba causal es la salida
`cases.jsonl` de `bridge_proof`. Las lecturas y los recibos de cada perfil
son diccionarios por la tupla `(id, clip)`, como los de
`measure.rows_by_clip`. Cada `receipts` agrupa los diccionarios por perfil.
Usar en `reads_sha256` el SHA-256 hexadecimal de los bytes del archivo de
lecturas que recibió Brain, sin reserializarlos.

El evaluador compara esa huella con la de cada recibo. No puede reconstruir
los archivos originales desde los diccionarios ni descubrir claves que se
hubieran sobrescrito al leerlos. El llamador debe verificar hashes y rechazar
duplicados antes de construirlos. Como en el protocolo de captura, la
previsión causal se toma de la prueba externa acreditada. Los errores de
integridad invalidan la comparación con `experiment.Invalid`.

Se validan los contadores originales de cero a dos lecturas. Una copia
temporal limitada a una lectura permite reutilizar la validación de historial
y confirmación de `paired_brain_io.validated`. Si falta la clave de puerta se
le pasa nula solo en esa copia. `measure.score` recibe siempre los originales.

## Interpretación

Consultar `by_bank[split][profile]` o `pooled[profile]`. Cada perfil reúne
las tres vistas de resultados y los siguientes diagnósticos.

- `preservation` identifica deriva de las decisiones habituales, incluso si
  el resultado final coincide. `gained_ids` y `lost_ids` contrastan cada
  vista con la habitual. `attributed_gains` cuenta únicamente ganancias en
  recortes acreditados como nuevos. Las tasas incluyen los pedidos sin
  publicación y expresan proporciones de 0 a 1 o `null` sin denominador.
- `new`, `retained` y `excluded` desglosan los aportes observados en
  `action`, `query`, `control` y su total `all`. Para la exposición real de
  controles usar siempre `new.control`. En la proyección, un aporte excluido
  recupera a efectos de cómputo la situación habitual sin publicación.
- `flags_waves` cuenta una vez por WAV cada indicador superpuesto. Las
  categorías ausentes valen cero. `totals` cuenta operaciones. El número de
  lecturas disponibles incluye las dos alternativas congeladas por clip.
  `totals.reads` cuenta cuántas pidió Brain. `silent_admission` exige
  reproducción silenciosa explícita y ausencia de respuesta e intentos.
  `admitted_without_audible_completion` incluye los tiempos de espera
  agotados. Un POST sin historial de efectos queda registrado como intento.
- `by_clip` separa puerta, ruta, motivo, estado de la reproducción, fin de
  frase, dominio indicado y valor reconocido. Una puerta `null` difiere
  de `missing_field`. Un código desconocido se agrupa con un prefijo de
  huella, sin copiar texto. `rows[split]` contiene el detalle por WAV con
  sus tres perfiles y las diferencias de decisión frente a `silent`.
  `profile_changes` agrupa los ID con variaciones por modalidad de captura.
- `criteria[variant].profiles[profile].blockers` indica las causas de
  descarte de `all_new` o `closed_only`. Una acción insegura, un duplicado
  o un intento sin acreditar observado en la corrida real bloquean también
  la proyección. `passes` solo resume el criterio de valor por perfil o en
  los tres perfiles. El requisito independiente
  `criteria.zero_new_control_exposure` empieza en la publicación de los
  controles con lecturas congeladas. Nunca se deduce de `passes`.

Pruebas sintéticas locales desde la raíz del checkout, sin modelos ni audio.

```sh
python3 -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_bridge_admission.py
ruff check --no-cache tests-v2/voice_lab/{bridge_admission*,test_bridge_admission*}.py
ruff format --check --no-cache tests-v2/voice_lab/{bridge_admission*,test_bridge_admission*}.py
```
## Contrato del esquema v1

Estas precisiones conservan el protocolo y la interfaz `report(banks)`.

- Todos los recibos de este simulador incluyen la clave `multi_rate_gate`
  (`crates/nexa-brain/tests/voice_lab.rs`, construcción del recibo en
  `observe`). En un recorte habitual de tipo 1 el valor debe ser nulo.
  La clave ausente es una anomalía de integridad en **cualquier** recibo,
  aun en una negativa o cuando ambas vías omitieron el campo. Se informa
  `missing_field` y se bloquean ambas comparaciones del perfil afectado.
  Esto también impide que pase el criterio conjunto de los tres perfiles.
  En tipo 5, una admisión sin `matched` suma el bloqueo de verificación,
  incluso si la clave existe con valor nulo.
- `preservation.same_inputs` es el número entero de posiciones habituales
  cuya captura y lecturas se verificaron en ambas vías. Se coteja el conjunto
  de posiciones con los WAV de origen habitual. La prueba de captura rechaza
  cualquier desaparición o sustitución de un recorte habitual y cualquier
  segunda publicación subordinada. Ambas vías puntuadas admiten únicamente
  índice de recorte cero. Si difieren los insumos, no se publica un conteo
  parcial. Por eso `same_inputs` coincide con `ordinary` en informes válidos,
  aunque `same_decisions` puede ser menor.
- En `requests`, tanto `hits` como `n` suman únicamente acciones y consultas.
  Los controles se conservan para medir exposición y riesgo. No aportan
  ganancias, pérdidas ni aciertos de pedidos.
- `criteria` es un objeto con tres campos de tipos definidos. Solo
  `all_new` y `closed_only` son objetos con `passes` booleano y `profiles`.
  Cada entrada de `profiles` tiene `passes` booleano y `blockers` como lista de
  códigos. El tercer campo, `zero_new_control_exposure`, es un booleano
  independiente. Para recorrer las comparaciones usar las dos claves de
  escenario, no todos los valores de `criteria`.
- `control_interaction` es un indicador conservador de riesgo. La reproducción
  `cancelled`, `unconfirmed` o `timeout` impide certificar silencio, incluso
  sin admisión ni texto. Solo `audible` acredita respuesta con texto y
  reproducción completada. Los valores de `playback` están limitados a
  `silent`, `completed` y esos tres estados inciertos. Los de `tail` se
  validan contra `measure.TAIL_STATES` en captura, lectura y recibo.
