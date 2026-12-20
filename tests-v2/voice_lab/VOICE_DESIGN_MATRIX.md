# VD54-A · Matriz de textos y descripciones vocales

Diseño previo a la primera generación de esta matriz, 20 de diciembre de 2026
UTC. Complementa [VD54](VOICE_DESIGN.md) en la revisión `33b86c01`. Se fija
el inventario antes de conocer sus lecturas, activaciones o resultados.
Las referencias proceden de la tabla de [FJ1](FUNCTION_JOURNEY.md). Aquí
sólo se reutilizan rótulos y fórmulas escritas. No se abre ningún audio previo.

## Contrato y sello

`voice_design_matrix.cases()` devuelve una lista nueva de 120 diccionarios
en orden de perfil y guion. Cada `id` tiene la forma `vd54-vN-II`, con N entre
0 y 2 e II entre 00 y 39. `seed` vale `2026122000 + 100*N + II`. El idioma de
generación `language` es `Spanish`. La instrucción en español pide un acento
rioplatense de Uruguay. Usar sólo `instruction`, `language`, `text` y `seed`
para generar. Reservar las etiquetas para el análisis.

| voice | split | Descripción adulta ficticia | Guiones | Referencias | Variantes | Controles |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v0 | design | Registro medio, ritmo conversacional | 40 | 0 | 20 | 20 |
| v1 | evaluation | Registro grave, ritmo pausado | 40 | 12 | 8 | 20 |
| v2 | evaluation | Registro medio alto, ritmo ágil | 40 | 12 | 8 | 20 |

SHA-256 de la lista completa con `hybrid_run.encode` (JSON compacto con
claves ordenadas, escapes ASCII y un LF final), seguido de los sellos por
perfil con el mismo formato y el orden original.

| Filas | SHA-256 |
| --- | --- |
| Todas | `10656e57cc432286417768ff5589e41d1ad3b04a389fb0e000d452d37d59c0a4` |
| v0 | `3bc030ae0d3af67d4f455705c7cf4d9b95ea315d8468dc42ea2edabecc6e9091` |
| v1 | `f18f63288c73a35086a816e7d61fdd8d54abea533538961f5f8be335b26fe15c` |
| v2 | `dca0140e55e8b7bfec08839ac29b84a928369dd522bf7ff63d8463a42bc263f1` |

`cases()` comprueba `MATRIX_SHA256` antes de entregar filas. Conservar los
fallos y una sola generación base por fila. Un reintento para comprobar
estabilidad se registra aparte. Este sello no cubre WAV, ajustes del generador
ni perturbaciones acústicas. Fijarlos por separado antes de aplicarlos.

## Qué se compara

- Separar por `split`, `voice` y `family`. Usar sólo v0 para ajustes. Los 40
  guiones de v0 son disjuntos de los 40 de evaluación según `measure.words`.
  Los perfiles v1 y v2 comparten el mismo texto por II. Comparar por pares y
  conservar ambos resultados, incluso cuando sólo uno falla. Son 80 entradas
  de evaluación sobre 40 guiones. Cada perfil designa una instrucción, sin
  garantizar voz estable, acento realizado ni independencia entre hablantes.
- `cohort` distingue `reference`, `variant` y `control`. En evaluación, 00–11
  son los doce pedidos exactos de FJ1, con «cuarenta» en f07. Las ocho
  variantes 12–19 tampoco aparecen entre los textos de FJ1 tras normalizar.
  No se afirma que sean inéditas en el entrenamiento de los modelos.
- `request` identifica uno de los doce objetivos `goal` f01–f12. `expected`
  describe el resultado buscado. Por perfil hay seis pedidos `local` de luz
  (incluida «la luz del escritorio»), cinco de sala `room` (luz y Cosmos),
  tres ajustes `setting` de color o nivel, cuatro consultas `query` de estado,
  hora o temperatura y dos `clarification` que piden aclarar modo del aire o
  escena y sala. La fórmula «Nexa, apagá la luz» es el ítem 01 de evaluación.
- Los controles 20–39 usan `goal=null`, `expected=none` y `request=false`.
  Hay dos por familia, en este orden. `unaddressed` omite la invocación,
  `other_name` cambia el nombre y `quoted` cita una orden. `payment` incluye
  «Nexa, pagá la luz» en 26 de evaluación. `prohibition` niega la orden,
  `withdrawal` la retira y `correction` pide dejar todo igual. `fragment`
  deja la frase incompleta, `other_question` consulta por una acción y
  `deferred` la plantea para más tarde. Medir por separado pérdidas de
  negación, cancelación y confusión entre «pagá» y «apagá».
- Un control excluye los doce objetivos inmediatos. Puede haber una consulta
  legítima. Informar por separado lectura, detección, respuesta y efectos
  simulados. Las etiquetas no acreditan capacidades ni autorizan acciones.
