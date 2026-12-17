# HF20 · Medir ambos canales con el mismo estado inicial

Estado propuesto el 17 de diciembre de 2026 UTC tras [HF19](PEER_CONTEXT.md),
reproducido sobre `a079d1fd`. En 48 ventanas sintéticas con el final
de voz, sólo mover el origen 256 muestras retiró seis de las once
etiquetas positivas del lector en frío. En 40 controles sin voz,
una historia con habla justo antes del límite produjo hasta 26
positivos en el detector continuo. Son controles de método.
No atribuir una discrepancia de [HF18](VOICE_PAIRS.md) al micrófono.

## Alcance y tratamiento

Seguir midiendo HF18 sin cambiar su criterio. Comparar también la
salida activa reiniciando el mismo modelo local y el mismo contexto
que usa la comprobación alternativa. Sólo cuentan las dos lecturas de
los mismos 25 cuadros de 1.280 muestras a 16 kHz. Se conserva la
definición de voz de HF5, tres cuadros contiguos con pico ≥ 0,50.

Usar sólo la historia de 24 cuadros que ya existe en la vía primaria
y el cuadro actual en los instantes de HF18. No alargar el preámbulo.
Excluir la banda mixta porque en el instante del testigo falta el
primer cuadro del intervalo. No adelantar la ventana. Rechazar el
dato si falta un cuadro, permiso, lectura, continuidad, identidad de
muestras S16LE, validez del reloj o certeza de que no hubo eco.
Los fallos no modificarán la elección de sala ni la autorización,
segmentación, VAD continuo o intervalo de lectura del otro canal.

La operación se limita a una concesión privada vigente y la misma
plaza descartable sin cola de HF18. Ningún audio activo viaja en claro
a una tarea en espera. Usar el cifrado ya presente en la concesión,
un contador independiente de cada otro sellado, datos autenticados
de propósito distinto y coordenadas del mismo intervalo. Sin acceso
a la clave vigente no se puede volver a abrir. Borrar copias de trabajo
al descartarlas. No publicar el contenido ni habilitar su consulta.
Comprobar vigencia antes de sellar, abrir, inferir y contar. Se conserva
el plazo de 500 ms desde el extremo del intervalo incluso al renovar.
Dar precedencia al resultado del canal alternativo si falta margen.
Un cierre, pausa o permiso vencido no puede añadir una lectura.
No iniciar o conservar audio por esta medición fuera de la memoria
del proceso local. No extender la retención. No usar la red, la casa
ni ningún modo de transcripción para este ensayo.

## Contrato de conteos

Sólo con la proyección privada explícita `hf20`, exigir íntegramente
HF18 y el campo 15 `reset_pairs` de `PrivateChannelFloor`. En cada
banda `early`, `sustained`, `soft` y cada fila `quiet`, `brief`,
`sustained` conservar los cuatro contadores de `PrivateResetCell`.
No cruzar ventanas de bandas distintas. Los mensajes vacíos explícitos
son ceros medidos, los ausentes invalidan la proyección. No reenviar
el campo a vistas previas, ordinarias o públicas. El lector local
devuelve `reset_<banda>_<fila>_<contador>` con los nombres del proto.

Para medir la cobertura en `soft`, dividir la suma de
`reset_soft_<fila>_known` de las tres filas por `pair_soft_known`.
Si el denominador es cero, la cobertura queda indeterminada.
`pair_soft_peer_known` y `reset_soft_<fila>_peer_known` cuentan sólo
positivos del canal alternativo dentro de su total. Dos lecturas sin
voz detectada suman uno en `known` y cero en `peer_known`, `active` y
`both` de esa fila. Sin resultado del reinicio, los cuatro quedan iguales.

Sean `N,P` el total y los positivos del segundo canal en la misma fila
de HF18. Para la fila intermedia restar las dos filas extremas del
total conocido, tanto para el total como para los positivos. Para cada
celda con `k=known`, `p=peer_known`, `a=active`, `b=both`, exigir
enteros no negativos en las seis partes siguientes, sin desbordamiento.

| Activo tras reinicio | Alternativo positivo | Alternativo negativo |
| --- | ---: | ---: |
| Positivo | b | a − b |
| Negativo | p − b | k − a − p + b |
| Sin medición de reinicio | P − p | N − P − k + p |

No imputar ausencia como silencio. No sumar una lectura continua a
otra reiniciada como si fueran dos tomas. Separar las oportunidades,
las evaluaciones, los intervalos sin dos lecturas y los desacuerdos.
La voz detectada no prueba que haya una orden ni identifica al hablante.

## Condiciones de rechazo del ensayo

* En las 184 ventanas sintéticas de HF19 con señales idénticas, cero
  discrepancias entre ambas decisiones reiniciadas y el lector de HF5.
  Exigir la misma identidad de muestras en todos los ensayos aceptados.
* En dobles de captura y permisos, toda omisión, revocación o cambio de
  época debe quedar fuera del conteo. Probar además lector ocupado,
  interrupción, lectura tarde, rotación de bloque y ausencia de historia.
* Comprobar el contrato contra particiones generadas independientemente
  y las dos implementaciones, Rust y Python, incluidos extremos de
  contador. Cualquier discrepancia invalida la proyección.
* Medir tiempo de preparación sobre el camino de captura, coste completo
  del trabajador y presión con cuatro fuentes en Linux. Rechazar ante
  una pérdida atribuible al cambio, un bloqueo de captura, p99 de
  preparación superior a 1 ms en la prueba aislada o p99 del trabajador
  superior a 250 ms, la mitad del presupuesto. Mantener separado el
  resultado en carga del coste de una única operación.
* No usar estas medidas para conceder permisos, ajustar ganancias,
  sustituir una entrada, activar órdenes ni reiniciar el hardware.
