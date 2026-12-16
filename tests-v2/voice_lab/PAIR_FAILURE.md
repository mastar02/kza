# Pérdidas y efectos en dos pedidos

## Diseño del desglose

Estudio descriptivo del 15 de diciembre de 2026 sobre dos ensayos anteriores.
Se conocen los cero pares acreditados y los cuatro recortes con efectos sin
atribución por método del ensayo con reloj. El diseño precede a la lectura
del nuevo contraste de cierre. No modifica reglas, captura ni permisos.

El generador [flow_pairs_bank.py](flow_pairs_bank.py#L49) elige 24 pares
de pedidos y 48 combinaciones de pedido y control. Repite cada una en 4, 8,
24, 40 y 96 cuadros de 80 ms. Conserva los cuerpos completos al unir las ondas
y registra los intervalos exactos en muestras. Los cuatro contrastes de
[corpus.py](corpus.py#L14) dejan 90 primeras acciones, 30 primeras preguntas
de hora y 120 segundas acciones dentro de los 120 pares de pedidos. Los otros
240 WAV sirven para evaluar controles y pedidos individuales. No sumarlos
como fracasos de dos pedidos.

### Mecanismos que se pueden distinguir

- El capturador de `a8716aee` exige `current.is_none()` al evaluar el disparo
  primario en `crates/nexa-audiod/src/runtime.rs` alrededor de la línea 2297.
  Su prerrollo normal es de 15 cuadros y el cierre en
  `crates/nexa-audiod/src/endpoint.rs` exige silencios de 600 o 650 ms en
  varios caminos. Es plausible que una sola publicación toque dos cuerpos,
  que otro recorte vuelva a tocar una posición o que falte una publicación.
  Los recibos no indican por posición cuántos disparos hubo bajo el umbral,
  dentro de otra captura, bloqueados, incompletos o perdidos en cola.
- En `crates/nexa-audiod/src/command_tail.rs` el observador considera hasta
  24 cuadros y conserva la decisión ocho segundos. El cierre puede ser
  `continued` al aparecer voz o `unknown` al perder evidencia. En
  `crates/nexa-brain/src/pipeline/dispatch.rs` de `c90f63b7`, alrededor de
  las líneas 906 y 1000, el veto de contexto recortado y la consulta de
  continuación son operaciones distintas. [SESSION_TAIL](SESSION_TAIL.md)
  contrasta `late` y `250` sobre la misma adquisición. La etiqueta de cierre
  suministrada puede no ser consultada. Usar la evidencia del recibo.
- Una zona y un recorte se intersectan como intervalos semiabiertos.
  Registrar las muestras compartidas, pérdidas de inicio y fin, ordinales
  competidores y POST de cada publicación. Un POST idéntico al esperado y
  confirmado en el doble puede proceder de una fracción, un recorte mixto
  o de una posición tocada más de una vez. Conservar el efecto y su vínculo
  exacto al recorte. Nunca reasignarlo ni dar crédito por proximidad, texto,
  mejor coincidencia o porque solo uno de los competidores produjo efectos.

### Comparaciones

La unidad primaria es el WAV dentro del método, perfil y tratamiento.
Recalcular la vista con [session_score.py](session_score.py#L139) y sus
reglas de estado posterior. Para cada posición describir el primer obstáculo
observable según el orden explícito del lector. Registrar la coincidencia
léxica del guion independientemente. Una diferencia de palabras no demuestra
el motivo de un rechazo. Los cortes geométricos y los marcados por el sistema
no son intercambiables.

Para pares de pedidos cruzar ambos obstáculos, contar las parejas que aún
satisfacen cada condición necesaria y distinguir si el obstáculo aparece en
la primera posición, la segunda o ambas. Contrastar `late` y `250` únicamente
en los mismos WAV de esa política, separando el estado previo de la segunda
entrega. Las exclusiones conservan su identidad pero no un resultado imputado.
No sumar perfiles, métodos ni márgenes como ensayos independientes.

Las fuentes son el informe fijo
`42de9000d7226b76097ccf8d4ddc6bc1fd0236809a69ccbdbd87e0d9350de04a`
de [PACED_BRAIN](PACED_BRAIN.md), el banco de pares fijado por ese ensayo
y, opcionalmente, el informe de [SESSION_TAIL](SESSION_TAIL.md) en
`ebce4c76a28d1dc3b360cee439f4d94e1ab867d2` con huella externa. Son datos
sintéticos. No se invocan servicios, ASR ni acciones. El análisis no
establece causalidad, ni latencia real, ni una decisión de despliegue.
