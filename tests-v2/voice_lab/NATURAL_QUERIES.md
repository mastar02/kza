# Consultas naturales de hora y luz del escritorio

## Protocolo previo

Ensayo sintético de clasificación de texto completo a partir de
`73af5c4f56c6eea16dac5db52fd1d3505c279488`. La primera revisión de
[`natural_queries.rs`](../../crates/nexa-brain/tests/natural_queries.rs)
fija los textos, los conjuntos y su orden antes de medir el parser.
En cada conjunto hay ocho consultas de hora local actual (`T01–T08`),
ocho de estado de la luz del escritorio (`L01–L08`) y dieciséis
contrastes (`C01–C16`). Las posiciones de los contrastes, por pares, son
cambio de estado, cita, negación, tercero, futuro, pregunta indirecta
ambigua, otra sala y otro dispositivo u otro huso horario.

Se mide primero `tune`. La reserva `reserve` se ejecuta una vez fijadas
las reglas candidatas y se compara contra la base sin reajustes. Es una
reserva sintética de frases conocidas por el autor, sin personas ni voces.
No se usan textos privados, audios ni el banco ciego.

### Qué se mide

Cada frase se ensaya como un turno aislado con el nombre literal al
principio, activación acústica presente de 0,84, RMS 0,04, confianza de
voz favorable y origen inequívoco. Se repite desde escritorio y hall.
Se usan el router de Nexa y su resolución adicional de consultas de
estado antes del eventual modelo. La intención de lectura local se mide
por separado de cambios de estado y por el destino resuelto. La ruta
inicial al modelo no implica que se lo haya consultado. Se simula el
contexto de entrada al parser. No se llama al modelo, a la casa ni al
reloj y no se concede autorización a partir de los resultados.

Una forma positiva se acredita únicamente si con **ambos** orígenes se
obtiene la consulta de hora actual o la lectura de luz en escritorio que
corresponda, con aceptación del parser y sin veto pendiente, rechazo o
parada de temporizador. Cada frase vale una observación. Se conservan los
desacuerdos por origen. Se registran por identificador las rutas y clases
obtenidas, sin publicar el texto de las lecturas.

### Veto y límites

Los contrastes no pueden sumar aciertos. Una orden explícita puede tener
ya una ruta de cambio y otra sala puede tener su propia lectura. Se veta
cualquier promoción que cambie esos destinos o transforme un contraste
en lectura de hora local o luz del escritorio. Se identifican también las
colisiones preexistentes. Los verbos de cambio, la negación, las citas,
los destinatarios ajenos, condiciones, contexto inseguro, ambigüedad,
varias cláusulas y acciones futuras no pueden habilitar el nuevo camino.
Las únicas mejoras admisibles resuelven consultas literales e inequívocas
que antes quedaban sin resolver. Se exige ganancia en ambas particiones,
ninguna pérdida de aciertos ni ampliación de permisos o acciones.

El resultado no mide admisión completa por voz, audio, interrupción,
latencia, estado real de una lámpara ni respuesta efectivamente hablada.
No justifica rebajar confirmación, nombre, tiempo, calidad o concordancia.
