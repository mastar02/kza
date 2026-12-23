# Publicación secundaria y espera de una primaria en otra sala

Estado propuesto. Ensayo sintético de caracterización sobre
`21c7601ce7474be2c5df556713d05f93b3b54c97`. Sin permisos de actuación.
No se usa audio de la casa, reconocimiento real, Brain, TTS ni Home Assistant.

## Hipótesis y límite de la evidencia

En `crates/nexa-audiod/src/runtime.rs:1148–1192,2835–2862` la segunda vía
espera a la primaria, comprueba el prefijo y puede seleccionar una captura
sin inscribirse en la elección ordinaria. El verificador tiene presupuesto
de 1800 ms y espera el fin de la ventana de prioridad de 1500 ms
(`runtime.rs:466–500`). El testigo de tranquilidad detecta altas de primarias
hasta su comprobación (`arbiter.rs:615–624,641–659,699–724`). Al publicar
la secundaria se registra el último cuadro en esa sala (`runtime.rs:3219–3267`).
Una primaria tardía busca un ganador registrado (`arbiter.rs:935–958`).

Si otra sala ya recibió la misma señal pero su inferencia de activación
sigue pendiente, podría publicar una segunda vez tras la publicación
secundaria. La demora se inducirá explícitamente dentro del motor de
prueba, con cuadros aceptados por el anillo real. La prueba no simula
deriva USB ni estima la frecuencia de esta intercalación. Una publicación
es una entrega por la suscripción de audiod. Dos entregas con UUID
distintos no demuestran dos acciones ni que Brain las admitiría.

## Diseño fijado antes de ejecutar

Dos `RoomPipeline` con árbitro ordinario compartido, captura y verificador
sintéticos, umbral primario 0,4. Cuadros mono de 1280 muestras, índices
desde cero. En el episodio común se envían cuatro cuadros de silencio
medible, 25 de voz y 34 de silencio medible. El cruce adicional de la
primera sala en 21 debe abrir en 24. La otra recibe un cruce primario en
24. En el ensayo de demora, el detector remoto toma ese cuadro y espera
una señal explícita antes de devolver el resultado. Debe constar la
aceptación de los 19 cuadros siguientes antes de completar el primer
recorte. No se acortan las esperas internas ni se altera la política de
ninguna ruta. Se sincroniza por acuses, cuadros consumidos, verificación,
publicaciones y contadores terminales. Los plazos externos sólo previenen
un cuelgue. El tiempo entre cuadros de la fuente se acelera.

Se comprueban los siguientes casos por separado.

- Primaria registrada antes de abrir la secundaria. Debe publicar sólo la primaria.
- Primaria registrada después de seleccionar la secundaria y antes de
  completar su verificación. Debe quedar un descarte y sólo la primaria.
- Dos primarias con el mismo solapamiento y una retenida hasta recibir
  la primera publicación. Se espera un único ganador.
- Verificación vacía seguida de la primaria. La secundaria debe descartarse.
- Primer episodio exclusivo de la secundaria y luego un episodio de voz
  nuevo en la otra sala tras la cola de silencio. Se esperan dos entregas
  diferentes. Este control impide confundir toda llegada posterior con eco.
- Mismo episodio y primaria retenida hasta recibir la secundaria. Se
  exige una sola publicación. Si hay dos se exige comprobar primero
  que representan el mismo PCM, con identidades distintas, orígenes,
  clase y cola reales. La aserción de unicidad debe quedar roja en ese
  caso. Se ejecutará explícitamente por separado.

Se cotejan los contadores con la suscripción, el contenido y longitud
exactos de cada recorte y el estado Quiet de la cola. Fallos de forma,
tiempo agotado, pérdidas de cuadros o falta de contabilidad invalidan la
prueba. No se publicarán muestras ni identificadores. Si se confirma la
brecha, se deberá ensayar por separado una exclusión entre salas que
considere capturas pendientes sin alterar la admisión, el veto primario
ni los pedidos posteriores.

## Cruce sin voz de una segunda sala

La prueba `secondary_commit::silent_peer` mantiene fijas las dos señales
sintéticas en cada repetición. La sala A llega hasta el verificador
secundario. La sala B sólo tiene silencio medible en este episodio. Se
inyecta en B una puntuación primaria alta en un cuadro elegido. El ensayo
se ejecuta con y sin contexto de silencio. Se varían el orden de avance
y, en el último control, la respuesta del verificador.

| Estado de B al resolver la verificación de A | Entregas A, B | Descarte de A |
| --- | --- | --- |
| Sin cruce | 1, 0 | Ninguno |
| Primaria aún abierta | 0, 0 | `secondary_publication/quiet_proof_invalid` |
| Primaria ya cerrada sin voz | 0, 0 | `secondary_publication/quiet_proof_invalid` |
| Cruce posterior a la entrega de A | 1, 0 | Ninguno |
| Primaria abierta y lectura vacía en A | 0, 0 | `secondary_verification/empty_text` |

La prueba caracteriza el comportamiento actual. Comprueba los contadores,
la causa exacta, el recorte cuando existe y el cierre de la suscripción.
Un cruce de B basta para invalidar la prueba de silencio, incluso si B ya
cerró sin voz. El descarte por sí solo admite otras causas. Con cuadros
acelerados y puntuaciones inyectadas no se puede estimar la frecuencia
en una vivienda ni atribuir una intención a una captura.

```sh
cargo test -p nexa-audiod --test room_pipeline -- secondary_commit::silent_peer
cargo test -p nexa-audiod --features voice-lab --test room_pipeline -- secondary_commit::silent_peer
```
