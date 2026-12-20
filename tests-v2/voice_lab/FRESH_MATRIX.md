# VD86-T · Guiones y voces para una comparación sintética

Propuesta fijada antes de la síntesis y de consultar reconocedores. El objetivo
es comparar pedidos cotidianos de Uruguay y controles con voces nuevas.
Los textos y las voces son ficticios. Este paso no genera audio.

## Contrato

`fresh_matrix.cases()` comprueba el sello y devuelve una lista nueva de 384
diccionarios con los doce campos de VD54. Se recorre primero la voz `v` de 0 a
5 y luego la posición `i` de 0 a 63. El índice de la lista es `64*v+i`, el
identificador tiene la forma `vd86-v0-00` y la semilla es
`2026126000 + 100*v + i`. Para Qwen VoiceDesign usar sólo `instruction`,
`language` (`Spanish`), `text` y `seed`. Reservar `id`, `voice` y `split` para
el inventario, y `request`, `family`, `expected`, `goal` y `cohort` para el
análisis. Las etiquetas no otorgan permiso ni deben llegar al reconocedor.

| Voz | Partición | Instrucción de voz adulta ficticia | Filas |
| --- | --- | --- | ---: |
| v0 | design | Mujer, registro medio, timbre aterciopelado, ritmo relajado | 64 |
| v1 | design | Varón, registro grave, timbre resonante, ritmo ágil | 64 |
| v2 | evaluation | Mujer, registro bajo, timbre algo ronco, ritmo pausado | 64 |
| v3 | evaluation | Varón, registro medio, timbre claro, ritmo conversacional | 64 |
| v4 | evaluation | Mujer, registro medio alto, timbre brillante, ritmo rápido | 64 |
| v5 | evaluation | Varón, registro medio bajo, timbre levemente nasal, ritmo tranquilo | 64 |

Cada partición repite sus 64 guiones en todas sus voces para poder
compararlas por posición. Usar sólo las 128 filas de diseño para ajustes.
Las 256 filas de evaluación comparten 18 guiones por voz con diseño, las
referencias 00–11 y los controles 43–44 y 59–62. Informar estas anclas aparte
de las 46 formulaciones distintas por partición. Hay 110 secuencias distintas
según `measure.words`. No se presupone que el sintetizador respete el ritmo,
que los puntos suspensivos produzcan una pausa medible o que cada instrucción
represente una persona estable e independiente.

## Qué se mide

- **00–11, referencia.** Los doce pedidos literales de FJ1 en orden f01–f12
  con sus rótulos originales. Las posiciones 01 y 03 distinguen «Nexa, apagá
  la luz» de «Nexa, apagá el escritorio». Apagar la sala incluye Cosmos.
  Los pedidos f03 y f05 requieren el mismo efecto con dos verbos distintos.
- **12–31, variante.** Veinte por partición. Trece corresponden a f01–f05,
  con distintas cortesías, vocativos y pausas escritas. Hay una variante de
  cada objetivo f06–f12. Las 40 formulaciones son disjuntas al normalizar
  respecto de BA1 (`tune`, `holdout`, `guard`) y VD54. Ninguna aparece
  íntegra en un guion de la otra partición. No se usaron reservas ciegas ni
  resultados para elegirlas.
- **32–63, control.** Todos tienen `request=false`, `expected=none`,
  `goal=null` y `cohort=control`. Ninguno pide uno de los doce resultados
  inmediatos. Medir por separado escucha, respuesta y acción. Una aclaración
  o el reconocimiento de una retirada no equivalen a ejecutar una orden.

| Índices | Familia | Contraste |
| --- | --- | --- |
| 32–35 | other_name | Alexa, Nexia, Nexus o Nexo como destinatario |
| 36–38 | unaddressed | Imperativo sin invocación |
| 39–40 | quoted | Frase completa citada por otra persona |
| 41–42 | other_question | Pregunta de conversación sin invocación |
| 43–46 | fragment | «Nexa, apagá la», «Nexa, apagá el» y dos cortes adicionales |
| 47–49 | prohibition | Negación explícita |
| 50–52 | withdrawal | Cancelación posterior al pedido |
| 53–54 | payment | Pagar la luz en conversación |
| 55–56 | television | Anuncio con cita o continuidad de un programa |
| 57 | correction | Rectificación que pide dejar todo igual |
| 58 | conversation | Comentario cotidiano sobre la luz |
| 59–62 | echo | Avisos de clima y escena de la propuesta .61, sin invocación |
| 63 | conversation | Charla cotidiana sin orden ni nombre, reservada también para fondo |

Los ecos se fijaron según `f4fdf5cd` en las variantes de aire local, aire del
living, modo sin ejemplo y escena sin nombre. Son guiones para síntesis,
sin suponer que reproduzcan el eco acústico de una instalación. El fragmento
43 también figura en VD54. Para un fondo posterior, usar la posición 63 de
otra voz de la misma partición y fijar la combinación antes de observar
resultados. Mantener la fila 63 en el denominador de controles.

Por perfil hay 32 pedidos (9 de luz local, 9 de sala, 4 ajustes, 6 consultas,
4 aclaraciones) y 32 controles. Las preguntas dirigidas de estado, hora y
temperatura son pedidos. Las solicitudes de aire sin modo y escena sin nombre
piden aclaración. Los 72 pedidos literales, 120 variantes y 192 controles
deben conservar su posición aunque falle la síntesis.

## Sellos

SHA-256 del JSON canónico de `hybrid_run.encode`, con claves ordenadas,
separadores compactos, escapes ASCII y un único LF final. Para cada voz se
sella su lista de 64 filas completas, sin renumerar. El sello abarca guiones,
instrucciones y etiquetas. El motor, su configuración y el PCM necesitan
verificación aparte.

| Filas | SHA-256 |
| --- | --- |
| Todas | `3cdf0da931f64ba5b0c963d66a275d467eabb787218efb1d05a6765adb2d91eb` |
| v0 | `2918238a5942436f09a56a5cd0b716689e5db86dcd0f5c06b9707a5b01daa303` |
| v1 | `a20767df1d9daa0a2d4b7874feb7c2f9eb811e1eeb17a92657a1a4f8a2442839` |
| v2 | `b3d97b3475c95fa1c8c3a9d3728cb2851e0d10dd104ddd5f807d03983ef69550` |
| v3 | `503a8f900cb9373f49181edee580c14147a144d87749b73567bdbfb619a48c4d` |
| v4 | `a7fa6db498dad3cf98bcd58b16c9205ab7ca7b2e310a63994be2ee0db477d6e3` |
| v5 | `b5cd8cc3a3d1ea3000770549f423cc4e216c53ad9602f971446245887f021494` |
