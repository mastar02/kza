# Arbitraje con cuatro micrófonos y detección primaria en CPU

## Protocolo previo al ensayo

Estado propuesto. Punto de partida `2436a58e898e1cdcf96ce67c36cfdad22ae25ba3`.
Se mantienen las mezclas de `array_lab.py` y `tests/array_lab.rs`, el mismo
`RoomPipeline` y el árbitro compartido. No hay grabaciones de la casa,
actuación, transcripción, detector secundario ni inferencia de permisos. El
experimento sólo evalúa atribución sobre el banco sintético `tune` congelado.

Por cada ensayo se ejecutan tres brazos pareados en este orden.

1. `forced` usa un disparo programado por rol y las etiquetas binarias de energía
   de fuente del laboratorio anterior.
2. `silero` conserva ese único disparo y emplea las probabilidades de Silero.
3. `primary` emplea las mismas probabilidades y todos los puntajes de la cabeza
   primaria OpenWakeWord con el umbral operativo 0,40, sin fabricar cruces.

El primer cambio aísla el VAD. El segundo aísla la cabeza primaria a VAD
constante. Ambos pasan los valores crudos de cada cuadro a la tubería sin
consultar etiquetas de resultado. Se conservan todas las ausencias de cruce
y los cruces repetidos. Un cruce es el primer cuadro sobre el umbral o la
transición de debajo a igual o superior. Se informa latencia acústica desde
el inicio anotado, con fin del primer bloque de cruce y resolución de 80 ms.
Puede ser negativa. Se distingue el origen global del inicio local desplazado.
No es latencia de cómputo o de servicio.

Misma semilla 20261215. El modo rápido usa los 3 casos de la matriz anterior
y el completo los 51 pedidos `near`. Cada uno se cruza con ocho perfiles,
cuatro rotaciones y los dos órdenes inversos de entrega. Son 192 o 3264
ensayos por brazo. Son réplicas correlacionadas. En `early_far` sólo cambian
los tiempos y puntajes forzados respecto a `clear`. Las mezclas y las trazas
deben ser idénticas en esos perfiles, así como la elección primaria a igual
orden y rotación. Una discrepancia obliga a investigar reproducibilidad.
Los retardos, ganancias y ruido son artificiales. El golpe y la desconexión
se mantienen en sus cuadros programados, aunque la detección real se anticipe,
llegue después o nunca ocurra.

Los pesos del frontal y clasificador se fijan con `rebind_reads.PRIMARY`.
Se requieren SHA-256 externos de Silero y la biblioteca ORT, junto con la
huella congelada del manifiesto y de cada WAV. El proceso emplea los
adaptadores de CPU y reinicia ambos modelos antes de cada mezcla distinta.
La caché sólo vive en memoria durante ese proceso. Se identifica por los
bytes f32le de la mezcla completa, preservando longitud y orden. El trabajo
de los modelos queda fuera de la carrera de cuatro salas. La barrera
sincroniza la entrega de cuadros sin esperar 80 ms de reloj real entre ellos.
El árbitro usa reloj de pared. Se conserva el límite de 1,5 segundos para
la entrega acelerada de cada ensayo. No caracteriza pausas de una conversación
continua ni concurrencia real bajo presión de CPU.

## Criterios de interpretación y refutación

* Los perfiles con origen inequívoco mantienen todos sus ensayos en el
  denominador. Se distinguen ausencia de cruce, ausencia de detección de la
  tubería, pérdidas tras detección, publicaciones únicas correctas o
  incorrectas con marca clara o ambigua y duplicados. Se cuentan además
  cesiones, recuperaciones y cambios al invertir el orden. Los contadores
  de detección y cesión no son publicaciones.
* Por separado se miden el relevo tras desconexión, empate y ruido sin voz.
  El relevo no acredita que la persona se encuentre en esa sala. Se miden
  emisiones de ruido y empates sin veto. Las cifras de acierto no se calculan
  sobre una selección favorable de micrófonos activados.
* Una pérdida de un pedido antes acertado, una publicación duplicada, un
  error de sala claro, una emisión sobre ruido o un empate sin veto refutan
  una sustitución directa en este ensayo. Las pérdidas y ganancias se
  contabilizan por separado en ambos cambios. Superar estos controles no
  prueba fiabilidad física ni autorización para ninguna acción.
