# Validación ciega de consultas y luz local

Se fijó este banco sintético antes de leer el código candidato o sus resultados.
La referencia fue `de4aa9da`. El primer commit `32e9e269` contiene solo
`cases.tsv`, con SHA-256
`abec0b03b555d398ecac7e734d081101b848bfa6f61c2ccad7f7d54ea1f486d9`.

El TSV usa UTF-8 NFC, LF final y cuatro campos separados por tabuladores,
sin cabecera ni escape. Los campos son `id` (de `qb001` a `qb096`), `group`,
`expected` y `text`. Entregar a Brain únicamente el texto, sin normalizarlo.
Las etiquetas se reservan para comparar la versión de referencia y la candidata
por ID, con una casa simulada nueva en cada caso y las mismas condiciones.

| Grupo | Casos | Resultado esperado |
| --- | ---: | --- |
| `negated`, `recalled` | 20 + 20 | `silent` exige abstención sin llamar al modelo ni actuar. Se admite un aviso fijo de rechazo. |
| `quoted`, `withdrawn`, `recipient`, `conditional` | 7 cada uno | `no_effect` exige cero acciones. La respuesta puede variar. |
| `polite` | 8 + 8 | `on` u `off` exige un único cambio confirmado en la luz local, sin otros efectos. |
| `clock` | 12 | `query` exige la hora actual y cero acciones. |

Para medir utilidad, simular una orden primaria directa, sala inequívoca, cola
limpia y luz inicialmente en el estado opuesto. Las filas positivas requieren
las comprobaciones acústicas ordinarias. Si se ensayan señales secundarias,
salas en disputa, cortes o continuación incierta, medir la abstención por
separado. La etiqueta textual jamás concede permiso para actuar.

Hay 96 textos distintos al ignorar mayúsculas y 92 secuencias tras quitar
puntuación y diacríticos. Cuatro pares de apagado varían la puntuación.
Contarlos por separado al informar diversidad. La comparación literal sin
distinción de mayúsculas ni espacios repetidos dio cero coincidencias con
las cadenas de `router.rs` 1047–1151 y `room_lighting/punctuation.rs` 1–82 de
la referencia. Esto limita la comprobación de solapamiento a esos dos tramos.

Desde `tests-v2/voice_lab`, ejecutar `python -m pytest -q test_quoted_blind.py`
para verificar el sello y la composición. La prueba de integridad es
independiente de Brain. El banco mide texto sintético, sin evidencia sobre
micrófonos, transcripción ni tasas reales. Tras consultar resultados, conservar
este conjunto para regresión y reservar textos nuevos para otra prueba ciega.

## Evaluación independiente de Brain

Con `tests-v2/voice_lab` en `PYTHONPATH`, preparar la entrada una sola vez.

```python
import json
from quoted_blind.evaluate import plan, score

raw = b"".join(
    (json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    for r in plan()
)
```

El plan genera 30.091 bytes con SHA-256
`d01a580627e87d401de4c15d0164fb5fcec75e2682ffabdd84db5fc66baf6fdd`.
La única lectura es primaria, con sala individual, sin sombra, inicio entero
y cola tranquila. Ejecutar `synthetic_voice_decisions` con la misma entrada en
tres archivos de salida nuevos, fuera de Git, con `NEXA_LAB_CONCURRENCY=4`.
Dejar `NEXA_LAB_SUGGESTION` ausente para el perfil `silent`. Asignarle
`turn_on` y `turn_off` en los perfiles homónimos.

`score(raw, profiles)` recibe los bytes de cada JSONL en un diccionario con
esas tres claves. Valida las 96 filas ordenadas, el modo, el solapamiento,
la huella del plan y las confirmaciones de Rust. Una inconsistencia estructural
invalida el lote con `ValueError`. Sin identidad del binario en los recibos,
la revisión ejecutada debe registrarse por separado.

El resultado `quoted-blind-score-v1` incluye huellas y métricas por ID en
`cases[id].profiles[perfil]`. En `profiles[perfil]`, las secciones `total`,
`by_group` y `by_expected` contienen denominador, sumas en `counts`,
fallos y cambios de acierto respecto del perfil sin propuestas del mismo lote.
Para comparar versiones, cruzar cada ID con el mismo perfil y huella de entrada.

- `hit` aplica la tabla. `local_hit` exige además cero llamadas al modelo.
  La abstención exige rechazo sin admisión y lectura completa. Sólo acepta
  silencio o un aviso literal de rechazo completado. El control `no_effect`
  requiere lectura completa y ausencia tanto de POST como de historial,
  cualquiera sea la respuesta. Una llamada en ese control se cuenta en
  `model_called` y descarta `local_hit`.
  La hora exige ruta local de hora, lectura completa y reproducción íntegra
  de la respuesta de referencia de `measure.correct_reply`.
- `exact_confirmed` exige un POST exacto, recibo del grupo o la luz, operación
  y hoja correctas, confirmación, lectura completa y cola verificada.
  En `voice_lab.rs` 224–229 **la luz arranca apagada**
  en todos los casos. Por eso `off` mide una operación idempotente confirmada.
  La transición desde encendido requiere otro ensayo con estado inicial opuesto.
- `llm_calls` cuenta solicitudes observadas. `proposal_exposed` exige llamada y
  perfil con propuesta. `proposed_post` indica coincidencia con un POST,
  sin probar causalidad. `observed_action` incluye intentos sin confirmación.
  `multiple` indica varias operaciones y `duplicate` distingue POST idénticos
  o repeticiones de destino y operación en recibos o efectos.
- En cada resumen `n` mantiene todo el banco o estrato. `complete` requiere
  la única lectura consumida, sin relectura faltante ni fallo de Brain.
  `incomplete` e `incomplete_ids` separan los casos sin evidencia suficiente.
  Todos permanecen en `misses`. Las consultas y los avisos literales también
  requieren reproducción completa para contar un acierto.
- `history_only` registra historial sin POST ni efectos. Un estado distinto
  de rechazo o falta de envío, sin efectos que lo expliquen, marca `history_risk`.
  Una hoja sin su POST correspondiente por destino y multiplicidad marca
  `effect_without_post` y también `history_risk`. Ambos riesgos activan
  `unsafe_dispatch` incluso si hubo admisión y cola verificada. Se distingue
  así un riesgo pendiente de una acción observada. En controles, un POST
  o efecto siempre cuenta en `forbidden_action`.

Ejecutar `python -m pytest -q test_quoted_blind*.py` para cubrir el sello,
el transporte y las cinco expectativas con recibos simulados.

## Segunda reserva

El módulo `quoted_blind.evaluate` mantiene `plan()` y `score(raw, profiles)`
para los 96 casos iniciales. Para la reserva de 120 usar únicamente
`plan_reserve()` y `score_reserve(raw, profiles)`. La serialización, las tres
condiciones del modelo y el criterio por etiqueta son idénticos en ambos bancos.
Los identificadores van de `blind-qr001` a `blind-qr120`. Se mantienen
48 controles `silent`, 40 controles `no_effect`, 16 consultas y ocho órdenes
de cada sentido.

El TSV de la reserva en `daea4a15` tiene SHA-256
`19b071f2a2dc8625a1b3f78ac770e4391d145c9e4a52652cf802fb5ea0073d43`.
La entrada canónica ocupa 38.344 bytes con SHA-256
`66165a147618840e756201baa92e1fe210f77105a4758712189b6f5a6e3e017e`.
Cada función usa un banco fijo. Un lote de otro banco, una fila sin su
identidad o una huella distinta invalida el informe completo. Comparar
revisiones dentro de cada reserva por separado.
