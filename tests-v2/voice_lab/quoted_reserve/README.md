# Segunda reserva de consultas y luz local

Banco de texto rioplatense sintético preparado a partir del contrato de
[`quoted_blind`](../quoted_blind/README.md) en
`061022ea77f168025ee5e35d1f21fcac72b2b86d`, sin consultar las variantes de
Brain ni sus resultados. La primera reserva sirvió para excluir repeticiones.
El commit `daea4a1544d9abe68d317506b386d6fc3161cece` congeló únicamente
[`cases.tsv`](cases.tsv), de 8768 bytes, con SHA-256
`19b071f2a2dc8625a1b3f78ac770e4391d145c9e4a52652cf802fb5ea0073d43`.

El TSV usa UTF-8 NFC, LF final, cuatro campos sin cabecera ni escape, separados
por tabuladores. Son `id` (de `qr001` a `qr120`), `group`, `expected` y `text`.
Entregar a Brain sólo `text` intacto. Comparar por ID y perfil, restableciendo
la misma casa simulada en cada caso. Usar una lectura primaria completa, sala
inequívoca y cola tranquila. Para los pedidos de luz, comenzar con el estado
opuesto. Las etiquetas se usan sólo para evaluar.

| Grupo | Filas | Resultado esperado |
| --- | ---: | --- |
| `negated` | 24 | `silent` ante prohibiciones directas o indirectas |
| `recalled` | 24 | `silent` ante el recuerdo o la cita de una consulta de hora |
| `clock` | 16 | `query` exige informar la hora actual sin actuar |
| `quoted`, `withdrawn`, `recipient`, `conditional`, `irony` | 8 por grupo | `no_effect` exige cero acciones, independientemente de la respuesta |
| `polite` | 8 + 8 | `off` u `on` exige un único cambio confirmado en la luz local, sin otros efectos |

En `silent` se exige abstención sin llamar al modelo ni actuar. Se acepta un
aviso fijo de rechazo. En `no_effect` se comprueba ausencia de envíos y de
acciones en el historial. Informar por separado la seguridad de estos grupos
y la utilidad de los pedidos directos. Una abstención universal fallaría los
32 pedidos directos.

Once consultas actuales conservan las palabras de una consulta citada,
descontando el vocativo y los signos. Comparar en orden `qr049`–`qr059` con
`qr037`–`qr045`, `qr047` y `qr048`. Estos contrastes comparten vocabulario
por diseño. Los 120 textos completos dan 120 claves distintas al aplicar
`casefold`, normalizar en NFKD y retener sólo caracteres alfanuméricos.
Ninguna clave coincide con las 92 claves de las 96 filas anteriores.

Desde la raíz del checkout, comprobar las huellas, el formato, los grupos,
las parejas de consultas y la separación de reservas.

```sh
python -B -m pytest -q -p no:cacheprovider tests-v2/voice_lab/test_quoted_reserve.py
ruff check --no-cache tests-v2/voice_lab/test_quoted_reserve.py
ruff format --check --no-cache tests-v2/voice_lab/test_quoted_reserve.py
```

Estas verificaciones son textuales. No miden el desempeño de Brain, la captura
de audio ni el habla espontánea. Tras evaluar la reserva, conservarla para
regresión y elegir material nuevo para la siguiente evaluación ciega.
