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
