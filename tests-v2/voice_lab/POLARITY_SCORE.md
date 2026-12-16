# VP1-S · Polaridad acústica frente a la lectura neutral

Protocolo fijado antes de implementar el análisis, sobre KZA
`d56ba6e236994f0cf770e737ee93122d4e7a9623`. Evaluación exclusivamente
sintética. Este informe no habilita acciones, llamadas al modelo, cambios de
permisos, inferencia en vivo ni despliegue.

## Entrada y límites

`report(predictions, references)` trabaja en memoria. Las claves de ambos
diccionarios son exactamente `tune`, `guard`, `holdout` y `controls`.
Para cada banco el llamador entrega como referencia la tupla `(expected, cases)`
de las posiciones 1 y 3 de `phase_repeat_inputs.reference`. El anclaje externo
comprueba manifiestos, hashes, muestras y lectura original. Este módulo
verifica identidad, integridad de la cuadrícula, orden y coherencia interna.
No abre archivos ni vuelve a reconocer audio.

- Las anclas H90 son 112, 185 y 152 publicaciones sobre 348, 576 y 280 WAV
  registrados. Cada índice de clip empieza en cero por WAV, sin huecos.
  La referencia de controles tiene 528 filas en el orden de
  `name_controls.grid` y `layout`, con `cases=None`.
- Cada predicción contiene exclusivamente `id`, `clip`, `pcm_f32le_sha256`
  y `p`. Exigir la correspondencia posicional de las tres primeras claves.
  Las únicas claves de `p` son `off`, `on`, `reject`. Exigir números de tipo
  `float` finitos en [0,1], con error absoluto de suma como máximo 1e-7.
  Un mismo SHA del PCM debe devolver el mismo vector, incluso entre bancos.
  La extracción se realiza una vez por PCM sin usar las etiquetas.
- Un incumplimiento invalida el cálculo completo. El informe solo devuelve
  identificadores sintéticos, huellas, categorías y métricas, sin frases,
  rutas privadas ni audio. Conservar evidencias por ancla y motivos de veto.

## Comparación predefinida

La propuesta emite exclusivamente la dirección con probabilidad mayor o
igual a **0,90**. En los demás casos se abstiene. No se la condiciona a la
presencia del nombre en el texto. El comparador neutral solo emite cuando
`third_vote_report.words` encuentra `nexa` inicial literal y exactamente una
aparición de `SWITCH_VERBS`, sin marcadores de negación de `rate_views`.
No se aplican equivalencias fonéticas ni se consulta la etiqueta para
resolver un empate. Una abstención no es una emisión ni una inversión.

Se informan todas las publicaciones y, por separado, la primera publicación
por WAV. Nunca se elige el mejor recorte. En la matriz de primera publicación
también se incluyen los WAV sin publicación en una categoría propia.
Las tasas de acierto usan tanto el total de pedidos registrados como los
publicados. Los indicadores por todas las publicaciones usan clips como
unidad. Un denominador cero produce una tasa nula, no un porcentaje inventado.
Ninguna tasa mide la confirmación de una acción o un cambio de estado.

- En H90 mantener `on`, `off`, `room_on` y `room_off` por separado. Un cambio
  de ambiente completo involucra también Cosmos. Aquí solo se puntúa la
  dirección. Separar otros pedidos y controles nativos sin pedido.
- En `controls`, las terminaciones 0 y 1 de `Nexa-whole` son ejemplos
  positivos auxiliares de encender y apagar. Las terminaciones 2 y 3 son
  ajenas a la tarea. No mezclarlas con los pedidos de lámpara de H90.
- Distinguir rivales intactos, contexto de negación e indicios de cita,
  con sus vistas completas y con pausa. Separar nombres recortados (Nexa o
  rival) y contexto parcial (negación o cita). Las 72 vistas `removed`
  repiten el PCM de `Nexa-whole` para su voz y terminación. Verificar su
  identidad y mostrar sus emisiones en un grupo diagnóstico aparte.
  No son negativos distinguibles ni 72 pedidos independientes.
- Contar por banco y origen de referencia los aciertos de cada alternativa,
  ganancias, pérdidas, inversiones y emisiones en controles, incluso si la
  dirección ya se emitía. Una emisión nueva corresponde a una dirección que
  el neutral no emitió en esa misma ancla. Medir el cambio de sentido frente
  al neutral por separado de una inversión frente a la etiqueta positiva.
- Mostrar aparte los casos con nombre neutral inicial y **cero** verbos,
  además de varios verbos, negación y cortes. En H90 marcar el antecedente
  explícito `leading_speech_cut`, inicio más de 100 ms después de la marca,
  fin anterior a la marca y varias publicaciones por WAV. Solo los campos
  disponibles permiten atribución. No hay `kind` ni `solo` en estas anclas.
  Un recorte dudoso no identifica por sí solo una causa.
- Un inicio explícitamente cortado incluye `leading_speech_cut`,
  `clipped_name` y `partial`. Ningún acierto con corte cuenta como variante
  positiva válida para cualquiera de las dos alternativas. Mostrar la
  emisión bruta para poder vetarla.

## Criterio de descarte

Evaluar los vetos en **todas** las publicaciones. Basta un caso para
descartar la propuesta, independientemente de la ganancia neta.

1. Inversión de la propuesta frente a una dirección positiva registrada.
2. Nueva exposición en controles distinguibles, incluido cambiar el sentido
   de una emisión que ya existía.
3. Cualquier emisión de la propuesta sobre inicio explícitamente cortado.
4. Pérdida de un acierto neutral válido, aunque la propuesta se abstenga.
5. Nueva emisión en un pedido ajeno a la tarea. Esta cautela adicional
   evita tratar una pregunta, un ajuste de brillo u otro objetivo como orden
   de encendido o apagado.

Además, exigir al menos una ganancia de acierto para `off` de lámpara en la
primera publicación tanto en `tune` como en `holdout`. No compensar con
`room_off`, ejemplos auxiliares, otro banco o publicaciones posteriores.
Superar estas condiciones solo justificaría estudiar otra prueba independiente.
La selección, los segmentos, las voces y los contextos sintéticos limitan
la generalización. Los ejemplos correlacionados no son ensayos independientes.

## Integración y lectura del resultado

El protocolo anterior quedó fijado en `89f95d95bd25469e9e60a13e8810b8499cdeec12`.
El llamador reúne las referencias ya verificadas antes de pasar las
predicciones independientes al evaluador. El evaluador carece de CLI.

```python
from polarity_score import report

references = {
    split: (anchor[1], anchor[3]) for split, anchor in verified_references.items()
}
result = report(predictions, references)
off = result["by_bank"]["holdout"]["by_origin"]["off"]["first"]
```

- `rows` conserva las publicaciones de cada banco en el orden recibido.
  `flags` y `vetoes` identifican los indicios y motivos de descarte por
  publicación. Las huellas de `predictions` y `references` cubren ambas
  entradas completas mediante `nbest.fingerprint`. El llamador debe
  conservar los artefactos originales para poder contrastarlas.
- `by_bank` separa `all` y `first`. Las mismas vistas se desglosan por
  `by_origin` y por `by_task`. Las tareas son `switch` para pedidos H90
  de luz o ambiente, `auxiliary` para Nexa entero con verbo de encendido
  o apagado, `control`, `outside` y `removed`. El grupo `control` excluye
  los contextos retirados. Los denominadores de los grupos no se solapan.
- En cada vista, `matrix` cruza lectura neutral con propuesta. La clave
  `unpublished->unpublished` de `first` separa WAV ausentes de cualquier
  abstención. `without_publication_ids` conserva sus identificadores.
  `correct` usa todas las referencias positivas de esa vista,
  `correct_published` solo las publicadas. Cada tasa contiene numerador
  `hits`, denominador `n` y proporción `rate` entre 0 y 1 o `null` si
  no hay denominador. La ausencia de un indicio o una transición significa
  cero casos.
- Los desgloses de `by_signal` se superponen. Permiten comprobar, por
  ejemplo, qué fracción de las ganancias incluye `name_without_verb` o
  `dubious_segment`. Una decisión contraria al neutral puede corregir un
  error suyo. Solo `inversion` contradice una etiqueta positiva conocida.
- El mapa superior `vetoes` registra los motivos activos en todas las
  publicaciones y las condiciones de ganancia incumplidas por banco.
  Un caso puede tener varios motivos. `off_first_gains` muestra las dos
  ganancias exigidas. `passes` refleja únicamente este criterio sintético.
  `production_authorized_by_report` siempre es falso.

Pruebas en CPU desde la raíz del checkout, sin datos externos ni inferencia.

```sh
python3 -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_polarity_score.py
ruff check --no-cache tests-v2/voice_lab/{polarity_score,test_polarity_score}.py
ruff format --check --no-cache tests-v2/voice_lab/{polarity_score,test_polarity_score}.py
```
