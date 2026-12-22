# WK266-A · Primer cruce en las ondas completas de BA1

Protocolo fijado antes de medir. Ensayo sintético en sombra, sin selección de
umbrales ni correcciones por frase. Una onda es una observación pareada. Las
dos pasadas sólo comprueban reproducibilidad. Ninguna cifra mide la admisión
de Brain, la entrega de FJ2, el reconocimiento de una intención o una acción.
El informe nunca autoriza producción ni constituye validación independiente.

## Entradas y reloj

Usar las 1204 posiciones de FJ1 en el orden de `wake_journey_run._bank`,
matriz SHA-256 `51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d`.
Son 80 referencias, 142 variantes y 982 controles. Revalidar inventario y
activos al final. Recorrer en orden directo y luego inverso desde el conductor,
sin invertir los cuadros dentro de una señal ni omitir silencios.

Cada detector recibe por separado la misma onda íntegra mono S16 a 16 kHz,
convertida a float32 dividiendo por 32768. El observador recibe sólo el vector
inmutable una vez por onda y devuelve el primer cierre positivo o `None`.
El conductor responde por la causalidad del observador y su reinicio entre
ondas. Se rechazan booleanos, fracciones e índices fuera de la señal. No se
reconstruye un ancla de SC2. La referencia `p12` usa los activos fijos de
`wake_contrast.fixed_inputs` de evaluación, el frente causal `Stream` y
`scan` sobre ventanas de 12 cuadros con umbral inclusivo 0,9 en float32.
P12 es una referencia acústica aislada.

Cada posición es el final de un cuadro de 1280 muestras, numerado desde uno.
`union` conserva el primero de los dos cruces disponibles. Se usa la regla
`adapt_grid._states` sobre el primer cruce de cada brazo. Hasta el inicio
anotado inclusive es prematuro, después del inicio y hasta el final más
12 800 muestras inclusive es oportuno y luego es tardío. Ningún cruce
posterior corrige uno anterior. Las anotaciones sólo intervienen al puntuar.

## Desgloses y criterio de descarte

Publicar sólo agregados de `p12`, `segmental` y `union`, globales, por
partición (`tune`, `holdout`, `guard`) y perfil (`near`, `far`, `pause`,
`overlap`). Conservar los grupos de `adapt_grid._tags`, además de
`reference`, `variant`, `f02` y `off_literal` (seis referencias F02).
`off` incluye lámpara y plan de sala. `off_here` y `off_escritorio`
separan las lámparas locales sin y con sala explícita. `room_off` es el
plan de sala. Informar también las siete clases de control de FJ1. Los
grupos pueden solaparse. En controles el reloj sólo describe exposición.

Para cada alternativa frente a P12, vetar por separado cualquier pérdida
de un pedido oportuno, un pedido prematuro o tardío nuevo, cualquier control
nuevo con o sin nombre, o un cruce adelantado que sea prematuro o pertenezca
a un control ya detectado. Las diferencias se calculan por posición. Una
ganancia en otra posición nunca anula un veto. Aplicar además la exigencia
de `adapt_grid._blockers` de ganancia neta oportuna en `off` por cada
partición con apagados y en el conjunto de pedidos de `holdout`.

`results_sha256` es el SHA-256 de `hybrid_run.encode` de la lista de
`[id, sha256(PCM S16LE sin cabecera), primer P12, primer segmental]` en
orden FJ1, con `null` para ausencias. Exigir igualdad del informe completo
entre recorridos aunque coincidan los totales. Un error invalida la pasada.
