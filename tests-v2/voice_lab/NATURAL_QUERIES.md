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

## Ejecución

En Linux, en los árboles limpios de base y candidata, primero el control
de unicidad y luego el ajuste.

```sh
cargo test --offline --locked -p nexa-brain --test natural_queries -- --exact distinct_named_cases
cargo test --offline --locked -p nexa-brain --test natural_queries -- --ignored --exact tune --nocapture
```

Con la candidata congelada, repetir en ambos árboles el segundo comando
sustituyendo `tune` por `reserve`. No combinar las puntuaciones.
Cada fila `NQ` muestra el par de ruta inicial y clase resuelta primero en
escritorio y luego en hall. `blocked` excluye la lectura aunque se haya
asignado una ruta. En `collision` se cuentan los contrastes que arrojan
alguna de las dos lecturas ensayadas en al menos un origen. Comparar
también las filas individuales y los destinos. Una prueba verde sólo
confirma la ejecución, no la mejora.

El contexto usa las salas escritorio, hall, living y cocina, el nombre
explícito Nexa, probabilidad de silencio 0,01, logprob media −0,2 y
compresión 1. Los demás parámetros son los predeterminados de
`RouterSettings`. El ensayo llama a `RouterEngine::route` y
`RouterEngine::home_state_query` para las consultas que pasaron el filtro.
No ejecuta los filtros acústicos adicionales de Brain.

## Ampliación antes de modificar Brain

Se conserva el corte de ajuste del parser en `fc712a9c`. En las ocho
consultas de hora resolvió seis. T05 y T08 quedaron sin resolver. En luz
resolvió cuatro de ocho. L04 y L08 se rechazaron, L06 pidió aclaración
y L07 quedó sin resolver. Ninguno de los dieciséis contrastes se clasificó
como la hora local o la luz del escritorio.

Se agrega una comprobación separada de respuesta completa. Sólo las
dieciséis consultas positivas pasan por una instancia nueva de Brain
por frase y origen. Se simulan dos lecturas iguales disponibles, audio
inerte de dos segundos, activación sin competencia, revisión privada en
el entorno desechable, reloj fijo a las 05:01 locales y dos lámparas.
La del escritorio figura encendida al 40 % y la del hall apagada.
Home Assistant y el modelo son servidores locales de prueba sin salida
externa. El modelo responde HTTP 503. Las órdenes se excluyen de esta
medición y cualquier envío de servicio o recibo de acción invalida el ensayo.

```sh
cargo test --offline --locked -p nexa-brain --test natural_queries -- --ignored --exact brain::tune --nocapture
```

Se exige la ruta rápida correcta, la respuesta literal «Son las 5:01.» o
«La luz está encendida al 40 por ciento.», una sola síntesis con cierre
de reproducción simulado y ningún envío al modelo. Se puntúan los dos
orígenes en conjunto. Un rechazo, una aclaración o una respuesta del
modelo no se acreditan. La comparación de `brain::reserve` queda para
después de congelar la variante. No es una prueba acústica.

### Criterio fijado tras el ajuste de base

En `1a1094c2`, Brain repitió 6/8 de hora y 4/8 de luz. T05, T08 y L07
usaron el modelo simulado en ambos orígenes. L04 y L08 se rechazaron y
L06 no produjo la respuesta de estado. Estos tres últimos casos no se
recuperarán pasando por encima del rechazo o de la aclaración.

Se amplía el ensayo integrado con `brain::tune_controls` y
`brain::reserve_controls` para C03–C16 desde ambos orígenes. No se permite
obtener la respuesta esperada de hora o de luz del escritorio en ninguno.
C01 y C02 siguen limitados al parser puro por ser peticiones de cambio.
`brain::evidence_controls` usa L07 sin exclusividad, con origen ambiguo,
inicio cortado, segmento continuado o lectura secundaria incompatible.
Se exige que no aparezca la respuesta nueva en esos casos.

Sólo se considerará una ruta de lectura local para turnos directos ya
admitidos sin destino dudoso ni conflicto de lectura y aún en la vía del
modelo. Los cambios se limitan a peticiones literales actuales de hora
con tener, dar y pasar y a formas de poder más decir o indicar con
pregunta explícita sobre luz o luces de una sala configurada. Se preservan
las respuestas existentes y se exige signo final de pregunta en la
variante potencialmente declarativa con tener. Se deja intacta la decisión
inicial del parser y se verifica la resolución adicional por separado.

### Aislamiento de la variante

El auxiliar `requested_local_read` recibe el texto principal normalizado
por `RouterEngine::route` y una segunda superficie independiente. En
`dispatch.rs` se calcula `shadow = words(...)` para los controles habituales,
pero el parámetro `secondary` es una referencia directa a
`utterance.parakeet_shadow_text`. Llega desde el mensaje **sin aplicar
esa reducción**. Se verifica la forma completa de ambas lecturas antes de
aceptar signos, tildes o espacios distintos como equivalentes. La ruta
nueva descarta cualquier permiso pendiente del modelo y conserva los
controles generales de la respuesta de estado.

El primer candidato corresponde a `1ee7ed71`. En la segunda revisión
sólo el campo secundario de longitud cero se considera ausente. Un valor
no vacío compuesto de espacios impide la ampliación. Se comprueba además
la vía del modelo antes de consultar la generación vigente para dejar
intactos los demás caminos. Dos pruebas con la misma casa guardan el
límite de activación de 0,60 y la lectura de espacios. No cambian las
formas aceptadas en la gramática ni los dos bancos.

La entrada de espacios es una contraprueba de contrato. En la implementación
actual `nexa-audiod/src/hw/onnx/parakeet.rs` recorta los extremos con
`trim` y `runtime.rs` puede entregar una cadena vacía también tras un
error del modelo. El texto vacío por sí solo no prueba que se haya
ejecutado correctamente una segunda lectura. El ensayo de turno ordinario
sin texto secundario no acredita concordancia entre dos reconocedores.
La ruta multivelocidad conserva por separado sus requisitos anteriores.

## HC1229 · «Me decís si» como consulta de un solo turno

Este ensayo posterior amplía el alcance de la gramática. Mantiene los
bancos, las etiquetas y los resultados históricos del protocolo anterior.
Compara con `1fb303231` y pregunta por el estado actual de la luz en una
sala nombrada. Por ejemplo, «Nexa, ¿me decís si quedó prendida la luz del
escritorio?». Aquí se exige el signo final de interrogación en cada
lectura aportada. Una lectura vacía conserva el significado descrito
arriba. Una lectura de espacios, una cita o un destino en conflicto
impiden la respuesta.

La admisión inicial no basta para leer. La pregunta debe pasar por la
misma comprobación tardía de evidencia que las consultas indirectas.
No se permite resolverla por la vía ordinaria ni hacer que el modelo
invente el estado. La forma nueva cierra el seguimiento del turno.
Las formas anteriores y los permisos de dispositivo conservan su regla.

En `natural_queries`, la luz del escritorio pasó de 5/8 a 6/8 en ajuste
y quedó en 6/8 en reserva. La hora se mantuvo en 8/8 y 7/8 respectivamente.
Los dos micrófonos simulados dieron los mismos conteos. Ninguna de las
16 frases de contraste de cada banco se leyó como hora o luz del escritorio.
Se exige que C14 de ajuste apunte a la cocina que nombra.

En `blind_queries` se mantuvieron las 88 entradas originales. Ya se
conocía L22, por lo que esta comparación sólo mide regresión. El parser
por sí solo sigue sin dar una lectura en L22. Brain resolvió esa consulta
en la etapa tardía, sin otros cambios de resultado. La luz pasó de 11/24
a 12/24 y la hora conservó 18/24. Hubo cero acciones y cero colisiones en
los dos brazos. Las 40 negativas se mantuvieron sin lecturas de hora o
luz. Los resultados se obtuvieron con texto inyectado y una casa simulada.
No miden cuántas veces el reconocedor conserva el signo ni la tasa de
detección del nombre. Para repetirlos se ejecutan las pruebas anteriores
y las instrucciones de `crates/nexa-brain/tests/blind_queries.rs` en ambas
revisiones, con salidas distintas.
