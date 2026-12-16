# PC7 · Vida de las observaciones de final de voz

Estado propuesto. Prerregistro sobre `5deafb82`. Sólo instrumentación
`cfg(test)` de `command_tail`, reloj virtual, identificadores artificiales
y valores escalares inventados. Sin muestras, permisos, acciones ni consultas
a servicios. El alcance es el componente de final de voz del [ensayo de
cola](PRIVATE_PROBE_QUEUE.md). Una entrega puede seguir pendiente por separado.

## Hipótesis

`Monitor::begin` no confirma el alta. En `command_tail.rs:130–189,202–240`,
`wait` busca sala, época y UUID cuando **se sondea**. Un lector sin sondear
antes de un reemplazo puede encontrar otra observación, y un UUID repetido
puede encontrar un veredicto retenido. Cancelar el lector no retira la tarea.
El registro rechaza el alta que excede 32 entradas, sin desalojar otra
vigente. Los veredictos retenidos 8 s consumen plaza, pero ya no esperan voz.

Se contrasta la inferencia por respuesta o instantánea con una marca dentro
del alta **aceptada** y del cierre en el registro real. Una cuenta por
instancia de sala. La palabra atómica conserva altas y plazas pendientes.
Las plazas llevan vencimientos efímeros, sin UUID, voz ni cronología en
el lector. Los cambios se escriben bajo el bloqueo que la mutación ya
tiene. Vincular el lector al dueño real y sus señales de cierre antes del
ensayo. Después leer sin tomar ese bloqueo y contrastar dos lecturas de
la palabra por si se modificó al consultar vencimientos. Un sondeo
disputado, discontinuidad, cambio de fuente o estado, reloj agotado,
desborde o pérdida sin decisión dan desconocido. No rearmar ese testigo.
Una respuesta demorada no restaura la certeza.

## Criterios previos

- Observar una sala sin publicador ni entrega que puedan enmascarar la
  espera. Quiet tras 24 cuadros y Continued tras voz adyacente. Diferir,
  cancelar, repetir e invertir el consumo de las decisiones. Comprobar
  rechazos a capacidad, colisión antes y después de terminar y reutilización
  tras vencer. Un rechazo no incrementa el trabajo real.
- Probar un reemplazo con idéntica sala, época y UUID, con futuros ya
  sondeados y sin sondear. Forzar una espera nueva mientras se recoge
  el resultado reutilizado. Demostrar al menos un falso libre de la
  aproximación. Verificar aislamiento entre salas, retiro del dueño,
  hueco, fin incierto, pausa y apagado.
- Dos altas y dos lecturas por identidad en ambas órdenes de publicación,
  con ventanas superpuestas o separadas. Variar el orden de alta de los
  dos identificadores. Comparar con un oráculo de vida por pasos de cuadro,
  también ocultando un ciclo entero de actividad entre dos consultas.
  Un intervalo incluye ambos extremos y toda alta intermedia. Medir por
  separado falsos libres de una instantánea de pendientes y del testigo.
  Exigir cero falsos libres, coincidencia exacta en intervalos íntegros,
  vuelta a libre tras un intervalo vacío y desconocido ante toda pérdida.
  El veredicto conservado o el lector demorado no cuentan como trabajo.

El ensayo acota la viabilidad de observar el registro desde su creación.
No cubre por sí solo la autorización privada, la cola de entregas ni la
composición de ambos relojes en ejecución. No cambia PC6 ni habilita P12.
