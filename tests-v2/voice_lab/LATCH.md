# Rearmado de P12 con aviso de ocupación

## Prerregistro del 15 de diciembre de 2026

[La regla de silencio](CARRYOVER.md) se adelantó al cierre protegido en
335 y 329 ocasiones con márgenes completos en `rc27carry1`. A 24 cuadros
hubo 43 y 35 reservas solapadas. Congelar esta comparación antes de obtener
los resultados nuevos. El objetivo es intentar refutar una mejora, sin
otorgar permisos ni modificar la captura o las inferencias.

### Entradas y variantes

Usar exactamente las 12 secuencias de `carryover.py` y su referencia por
ocurrencia. Revalidar con los mismos pines, las dos pruebas nativas, las
cachés y las ondas sintéticas registradas de `tune` y `guard`. Conservar la
alternancia, repeticiones, cuerpos y pausas. Recalcular la referencia, con
huella de las mismas filas. Los recorridos comparten entradas y no constituyen
réplicas estadísticas independientes.

1. **Referencia.** Misma puerta de `carryover_stream.observe`, sin aviso.
2. **Cota con oráculo de ocupación.** La única señal adicional es una
   ocupación que empieza en el primer cruce de cada ventana publicada en
   aislamiento, tanto habitual como adicional. El aviso de comienzo sólo
   se aplica **después** de decidir el cruce de ese cuadro. No concede ni
   recupera reservas. El cierre sólo aparece si se conservó el cuadro real
   de cierre. Desde allí esperar los 24 cuadros siguientes. En las adicionales
   simular además una verificación de 0, 640 o 1800 ms tras esa cola, como
   en `runtime/lab_probe.rs`, con redondeo hacia arriba a 0, 8 o 23 cuadros.
   La vía habitual conserva su protección de 24 cuadros en los tres ensayos.
   Todas las ventanas deben liberarse. El cierre de una no libera otra.
   Si falta el cierre, el bloqueo pendiente dura hasta el final de la sesión.
3. **Contraste causal sin oráculo.** Tras cualquier cruce habitual o P12
   exigir al menos 120 cuadros de distancia desde el último cruce. Suma
   10 de espera, 63 para cubrir cinco segundos de cuerpo, 24 de cola y 23
   de verificación. Comparar con las protecciones de la prueba de 1800 ms.
   Es un temporizador para medir coste y buscar fallos. No acredita fin de
   verificación, ausencia de colas ni disponibilidad real.

En todas las variantes iniciar bloqueado. Exigir al armar 24 cuadros
consecutivos válidos y sin cruces que terminen en ese instante. La evidencia
de silencio previa a una interrupción no se acumula. Un cero digital
invalida el armado. Solo se puede armar tras procesar el último cuadro
protegido, nunca en el de apertura. No se difieren cruces descartados.
La prioridad habitual, la exigencia de VAD previo, los umbrales nativos y
la espera original de la sonda se conservan. Etiquetas, resultado, tipo de
pedido, límites de la pieza y plazos futuros no llegan al selector.
Un cruce que la referencia no podía reservar tampoco se puede reservar aquí.

### Auditoría y criterio

- Congelar las decisiones antes de auditar. Aplicar las comprobaciones de
  `carryover_report.window` sobre las ventanas originales. Exigir el mismo
  cruce, espera, prefijo, cuerpo y cola comprobable. Un cierre ausente, cola
  parcial o verificación inconclusa no cuenta como oportunidad acreditable.
  Separar las colas que cruzan una junta. No reutilizar una verificación
  pasada como prueba de que el nuevo recorrido habría publicado.
- Durante la verificación simulada también vetar competencia habitual,
  incluso en el último cuadro. Señalar otra reserva dentro de una protección
  en ambos sentidos. Distinguir la incertidumbre tras perder un cierre de
  los solapamientos con plazo observable. Una exposición posterior al plazo
  se conserva como diagnóstico y nunca revoca una decisión pasada.
- Medir reservas, adelantos, demoras acústicas, pérdidas y motivos, además de
  nuevas exposiciones de controles, por ocurrencia. Comparar con el aporte
  aislado, la referencia original y la referencia a igual plazo. Distinguir
  cambios de reserva de cambios en la auditoría. Un tramo censurado por falta
  de cierre puede anular todo el resto del recorrido. Informarlo por separado
  para que la abstención permanente no parezca una mejora gratuita.
- Para seguir explorando exigir cero reservas y cero rearmados anticipados
  en protección, cero reservas tras perder evidencia, cero nuevas exposiciones
  de controles y ninguna pérdida de pedidos adicionales de márgenes completos.
  Señalar también las reservas repetidas y tras la prioridad habitual en la
  misma entrada. Un resultado favorable sólo justificaría un ensayo nativo.

El oráculo conoce qué cruces tuvieron publicación en el WAV aislado. Aunque
entregue cada aviso en orden y después de resolver el cruce, ese conocimiento
selecciona qué bloqueos existirán y omite ocupaciones fallidas. El oráculo
tampoco retira el aviso si la nueva puerta perdió esa reserva. Este sesgo
impide tratarlo como una solución ejecutable o una cota matemática estricta.
Las inferencias se reiniciaron entre WAV. No se midieron tiempos reales,
prioridades de CPU, continuidad de la red, épocas, reproducción, emisiones,
reconocimiento de palabras, admisión ni acciones.
