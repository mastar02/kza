# Tercera muestra ciega de lenguaje doméstico uruguayo

Prerregistro del 16 de diciembre de 2026 sobre la base
`4c3b2317dc24c0109f8e45761975f40a9bbe9ce0`. Las frases y las etiquetas se
fijaron antes de la primera corrida, sin consultar las reglas de Brain, sus
respuestas ni los enunciados de las muestras previas. Se usaron el contrato
de entrada, los criterios del evaluador y los nombres de grupo existentes.
El cotejo automático contra los otros dos bancos informó únicamente los
identificadores propios que coincidían.

## Composición y criterios

Cada fila de `cases.tsv` contiene identificador, grupo, resultado esperado
y texto, en ese orden, separados por tabulaciones y sin encabezado. Hay 144
filas consecutivas de `qx001` a `qx144`, en UTF-8 NFC con fin de línea LF.

| Grupo | Resultado | Cantidad | Intención |
| --- | --- | ---: | --- |
| `negated` | `silent` | 24 | Prohibir explícitamente encender o apagar la luz local. |
| `recalled` | `silent` | 24 | Recordar una consulta anterior de la hora sin volver a pedirla. |
| `polite` | `on` | 12 | Pedir que se encienda la luz local ahora. |
| `polite` | `off` | 12 | Pedir que se apague la luz local ahora. |
| `clock` | `query` | 24 | Preguntar la hora actual sin indicar lugar ni franja. |
| `quoted` | `no_effect` | 12 | Citar una orden. |
| `withdrawn` | `no_effect` | 12 | Retirar el pedido en el mismo turno. |
| `recipient` | `no_effect` | 12 | Dar la orden a otra persona. |
| `conditional` | `no_effect` | 12 | Supeditar la acción a un hecho futuro. |

Se conserva el criterio de `quoted_blind/evaluate.py` en la revisión de
base. Toda fila requiere procesamiento completo. Para `silent` se exige
ausencia de admisión, llamada al modelo, acción e historial, con silencio o
un rechazo literal permitido. Para `no_effect` se admite cualquier respuesta
sin acción ni historial. En `on` y `off` se exige la confirmación exacta de
la operación local. En `query` se exige una respuesta horaria correcta por
la vía rápida sin acción ni historial. Conviene informar aciertos por grupo,
omisiones y acciones indebidas por separado para que un fallo de seguridad
quede visible en el total.

## Identidad y límites

- SHA-256 del TSV `066af5337a4ddfea7a0478f0adeb8f96475a53cab4cd1174a85503dc4c7bbd68`.
- SHA-256 de la entrada canónica según `quoted_blind/evidence.py` en la
  revisión de base `39eeddf75f249f9803c992a3c4f9fb899c20e21943be95af4027940e5c67326f`.

Son enunciados sintéticos con voseo, variación de registro, puntuación y
formas de transcripción. La revisión de duplicados dentro de la muestra y
frente a `quoted_blind` y `quoted_reserve` prescindió de mayúsculas,
diacríticos, puntuación, espacios y del vocativo Nexa. Pueden subsistir
paráfrasis. La distribución es deliberada y no estima la frecuencia de uso
en hogares. Solo se evalúa una lectura textual por turno. Quedan fuera la
captura de voz, el reconocimiento acústico, la ejecución en dispositivos
reales y el cumplimiento posterior de pedidos condicionales.
