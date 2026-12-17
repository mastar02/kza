# PX2 · Causa inicial del veto de prefijo

Propuesta de diagnóstico sobre `6ecbd364`. El único campo nuevo es
`initial_prefix_cause` en el evento INFO existente `wake word detected`
de la primaria. Describe los dos bits ya asignados a la grabación al
dispararse, después de descontar un secundario entregado y antes de decidir
el ganador. Un evento sin el campo carece de este diagnóstico.

## Lectura

| Código | Continuidad ordinaria | Cláusula ordinaria | Cola disputada |
| --- | --- | --- | --- |
| `none` | — | — | — |
| `connected` | sí | — | — |
| `clause` | — | sí | — |
| `connected_clause` | sí | sí | — |
| `disputed` | — | — | sí |
| `connected_disputed` | sí | — | sí |
| `clause_disputed` | — | sí | sí |
| `connected_clause_disputed` | sí | sí | sí |

La marca `leading_speech_cut` del mismo evento es verdadera exactamente
cuando el código difiere de `none`. Este último incluye los disparos que
omiten la comprobación durante la reproducción o al anteponer cuadros de
una interrupción. Por sí solo no demuestra que se haya oído el inicio.

Se aplican las reglas de [PX1](PREFIX_CAUSES.md). La continuidad considera
la última racha de voz próxima al borde y la pausa a ambos lados. La
cláusula exige actividad sostenida fuera del recorte. Ambas pueden
corresponder a los mismos cuadros. La tercera columna de evidencia representa
el veto de `clipped_tail` en conjunto, incluso con cero cuadros retenidos.
Esa cola puede incluir actividad posterior al cierre. Las coincidencias
cuentan como un único disparo y no identifican quién habló ni qué parte
de una frase pudo faltar.

## Alcance y privacidad

`prefix_guard.rs` conserva el cortocircuito entre continuidad y cláusula.
`runtime.rs` reinicia la guarda en el mismo punto. Sólo al evaluar el campo
del evento con marca ordinaria se vuelve a comprobar la continuidad y, si
hubo continuidad, se busca también la posible cláusula omitida por el
cortocircuito. La cola usa su bit ya calculado. El campo es una cadena
estática de ocho valores posibles. No añade identificadores, muestras,
texto, máscaras, parámetros, series ni contadores.

La primaria aún puede perder el arbitraje o no publicarse. LP3
(`runtime/onset_debt.rs::mark`) puede añadir una marca al ganar. La vía
secundaria tiene además su propia confirmación del prefijo. El rechazo
`preceding_speech_cut` de Brain depende de la marca que recibe.
Esta observación inicial no acredita ese rechazo, una orden, una
autorización ni una acción. No vincular disparos a efectos por proximidad.

## Verificación sintética

Desde la raíz del proyecto se ejecutó en Mac arm64 lo siguiente.

```sh
cargo test --offline --locked -p nexa-audiod --lib prefix_guard:: -- --show-output
cargo clippy --offline --locked -p nexa-audiod --lib --tests -- -D warnings
```

Las 15 pruebas pasaron. Las cinco series de PX1 conservan sus 409.363
casos, con comprobación adicional de los códigos frente al oráculo
cronológico y los bits asignados. Se mantiene la diferencia conocida de
1.043 marcas extras y cero ausentes ante historia inicial insuficiente.
En esos casos el diagnóstico conserva el veto efectivo de la cola. Los
controles de PX2 exigen las ocho combinaciones con cierres sintéticos,
cadenas estáticas exactas y ausencia de marca creada por el diagnóstico
cuando la comprobación se omite. No se usaron registros de la casa.
