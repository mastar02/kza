# SI2-L · Puntuación de las propuestas literales

## Protocolo propuesto el 16 de diciembre de 2026

Fijado antes de examinar las clasificaciones. Aplicar la [gramática
literal](SOLO_LITERAL.md) de `07759af32e11d8359c3287aff2d8f9ef1eacd9fc`
a la primera lectura ASR de cada recorte de [SI1](SOLO_ISLAND.md). La
hipótesis es que segmentar antes del nombre permite recuperar más pedidos
completos de apagado de luz con sala implícita, sin sacrificar otras ondas.
Se evalúan solo los tres bancos sintéticos previamente abiertos, por separado.

### Correspondencia

`summarize(cases, runs, decisions, reads, labels)` recibe la misma grilla
completa de SI1 y tres diccionarios en `labels`, uno por `cur`, `h90` y
`speech`. Cada uno asocia en orden `(id, índice original)` a la tupla
`(intent, target)`. La grilla, las coordenadas y los metadatos se validan
antes de seleccionar `named`, que hereda exactamente las islas de `speech`
con motivo `initial`, sin renumerarlas. Rechazar claves ausentes, ajenas,
desordenadas o de tipo incorrecto y parejas fuera de la gramática.

El ejecutor externo verifica hashes, ordinales únicos y vínculo entre
texto y etiqueta antes de armar los diccionarios. El evaluador en memoria
no puede reconstruir claves ya sobrescritas ni descubrir una permutación
de valores válidos que preserve todas las claves. No vuelve a interpretar
transcripciones ni recibe audio. El resultado contiene categorías cerradas,
conteos e identificadores sintéticos, sin texto, rutas ni huellas de audio.

### Unidad de acierto

- Usar el primer recorte cronológico del método, conservando el ordinal de
  publicación en empates. Contar todas las ondas de pedido. Ausencia de
  recorte, abstención `(none, none)`, propuesta incorrecta y pareja exacta
  son cuatro resultados excluyentes. Un acierto posterior queda registrado
  sin reparar el primero. Contar también los pedidos de intención fuera
  del vocabulario, incluidos `forty`, `temperature`, `ask_climate` y
  `ask_scene`, incluso cuando el clasificador se abstenga.
- El acierto principal exige la intención original y el destino literal.
  Para lámpara, color, intensidad y estado, `escritorio` exige esa palabra en
  la referencia registrada y `here` conserva la sala implícita. El grupo
  siempre exige `escritorio`. La hora lleva `none`. Separar intención
  exacta, destino exacto cuando corresponde y coincidencia del plan completo
  ordenado de `measure.expected_posts` solo para pedidos con efecto. Dos
  planes vacíos nunca puntúan. Informar la coincidencia del plan con
  destino cambiado, que sigue siendo error aunque ambas salas resuelvan
  a la misma lámpara simulada.
- Desglosar por intención, apagado implícito, apagado de lámpara con sala
  explícita, apagado de grupo, consultas (estado, hora y temperatura),
  acciones, destinos y cobertura del vocabulario. Los subconjuntos pueden
  superponerse. Mantener el total de cada uno, incluidas las filas vacías.

### Exposición y comparación

Contar por onda y por recorte todas las propuestas, incluso tras una
abstención o fuera del intervalo anotado. Distinguir contacto entero,
parcial o exterior, contactos múltiples, propuestas múltiples, repetición
de la misma pareja, efectos reiterados y direcciones contradictorias.
Señalar inversiones de encendido y apagado según las operaciones de los
planes, cambios de lámpara a grupo o viceversa, pérdida o adición de sala,
acciones sobre consultas y cualquier propuesta errónea. Una propuesta de
acción es riesgosa si es incorrecta, proviene de un control o de un corte
incompleto, o hay otra acción en la misma onda. Una propuesta acertada en
texto puede coincidir con uno de estos riesgos.

En controles cualquier propuesta es exposición, incluida una consulta.
Conservar los grupos superpuestos de SI1, incluidas citas, negaciones y
ausencia de invocación. Separar las alarmas léxicas de SI1 de las propuestas
literales. Comparar por ID los seis pares de métodos en el orden `cur`,
`h90`, `speech`, `named`. Registrar aciertos ganados y perdidos y riesgos
añadidos y retirados. La voz se identifica por su índice sintético.

Mantener las objeciones de SI1. Una señal favorable exige mejorar el
apagado implícito en ajuste y primera reserva frente a las referencias
nativas sin perder aciertos, sumar exposiciones o errores peligrosos,
borrar negaciones ni añadir contactos dobles en ningún banco. Los perfiles
y voces repetidos están correlacionados. Se mide una clasificación aislada.
No se autoriza actuación, respuesta, llamada, cambio de permiso ni despliegue.

## Lectura del resultado

`methods` contiene `cur`, `h90`, `speech` y `named`. En cada método se puede
consultar `requests`, `by_intent`, `by_group`, `by_voice` y `controls`. Los
tres desgloses de pedidos de apagado en `by_group` son `off_here`,
`off_escritorio` y `room_off`. El grupo `out_of_vocabulary` se define por
la intención registrada, sin deducir qué redacción aceptaría la gramática.

- `waves` es el denominador. En pedidos equivale a `no_read` más los
  conteos `abstained`, `wrong` y `exact` de `first`. `any` cuenta ondas
  con al menos un caso y `clip_counts` cuenta recortes. `first_indices`
  conserva los índices originales de las primeras lecturas seleccionadas.
- `target_exact` compara únicamente la sala literal. `scope_changed` detecta
  el cambio entre lámpara y grupo aun cuando ambos digan «escritorio».
  `target_applicable` y `effect_applicable` indican cuántos pedidos llevan
  destino o plan, respectivamente. `same_effect_changed_target` distingue
  un plan coincidente que cambió el destino literal.
- En `controls.all`, `any.proposed` incluye toda propuesta literal. Las
  señales de `lexical` proceden del diagnóstico de SI1 sobre las primeras
  lecturas. Se calculan independientemente de las etiquetas. La misma
  cadena de entrada exige una única pareja en los tres métodos fuente.
- `risk_ids` reúne los ID afectados por cada riesgo. En `comparisons`,
  por ejemplo `speech_vs_cur`, los campos de acierto contienen `gained`
  y `lost`. Los riesgos de `request_risks` y `controls` contienen `added`
  y `removed`. Una misma onda puede presentar varios riesgos.

Las pruebas se ejecutan sin modelos desde `tests-v2/voice_lab`.

```sh
python -B -m pytest -p no:cacheprovider -q test_solo_literal_score.py test_solo_island_score.py
```
