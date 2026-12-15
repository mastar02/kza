# Cuándo se consulta la continuación de la voz

## Protocolo fijado antes de medir el momento de consulta

**Estado** `proposed` · 15 de diciembre de 2026. Solo laboratorio.
No se cambia el criterio de silencio, la duración de las observaciones
ni el estado de los servicios de producción.

La lectura de `flow_pairs` con reloj a 80 ms de `a8716aee` dio una señal
inesperada. En 96 cuadros de separación, los 29 primeros pedidos completos
del método habitual y los 45 del método H90 tuvieron un final desconocido.
La evidencia en `command_tail.rs` se conserva durante ocho segundos después
de cerrar una observación. El ensayo pregunta al terminar el WAV. Si
aún quedaban varios segundos de silencio y un segundo pedido entero, la
decisión pudo haber caducado. Una consulta real puede llegar mucho antes.
Un final desconocido nunca debe reinterpretarse automáticamente como silencio.

- Repetir las tres capturas nativas del ensayo con reloj de
  [pares sintéticos](FLOW_PAIRS.md) sin seguimiento. Congelar el SHA-256
  del primer análisis con reloj en
  `069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00`.
  Mantener el banco de 360 WAV, la caché, la cadencia, el verificador local,
  los umbrales, la fuente simulada y el observador tardío original.
  La repetición usa fuentes posteriores. Exigir igualdad de los resultados
  de captura por posición y de las etiquetas de la prueba tardía antes de
  atribuir una diferencia entre corridas a una sola causa. Comparar además
  dentro de cada repetición para no depender de esa hipótesis.
- Para cada publicación que se puntuaba antes, preguntar a la misma API
  local de audio al recibirla y con demoras planificadas de 250 y 1000 ms
  desde su recepción. El primer instante es el de recepción del suscriptor,
  no el del habla. Las otras dos son hipótesis de costo de preparación
  y de reconocimiento. No contienen una medida del tiempo de STT.
- Las tres lecturas son concurrentes y de solo lectura. Mantener en cada
  una el presupuesto externo de 2600 ms de Brain y el cierre interno del
  servicio. El cuarto lector conserva los 250 ms y el momento de fin de
  onda del laboratorio anterior. Contar demoras reales hasta iniciar,
  duración de cada consulta y estado. No inventar muestras al terminar,
  no alargar el período de captura ni emitir seguimientos, reproducción,
  acciones domésticas o llamadas a otros servicios.
- Guardar en otro archivo únicamente el índice sintético de onda y su
  huella, límites de publicación, tipo y resultados de estas cuatro
  observaciones. No conservar identificadores de sesión, audio o texto.
  Rechazar entradas incompletas, vinculaciones de posición inciertas,
  órdenes de consulta mal rotulados y estados no reconocidos.
- Separar cada cambio a silencioso, continuado o desconocido por variante,
  intervalo y posición. Mostrar también los casos sin publicación,
  parciales, mezclados y duplicados. Informar las demoras p50, p95, p99
  y máxima. Comparar la consulta de 250 ms con la tardía como contraste
  principal. Contrastar la inmediata y la de 1000 ms como sensibilidad.
  Considerar respaldada la hipótesis de caducidad solo si un mismo recorte
  da una decisión determinada temprano y queda sin decisión al final
  transcurridos al menos ocho segundos desde aquella respuesta. Este
  patrón es compatible con una caducidad, no la demuestra por sí solo.
  Una continuación temprana y un silencio posterior bloquearían el uso
  del resultado como referencia sin investigar la discrepancia.
- El análisis de sesiones sobre la primera corrida sigue siendo evidencia
  de consultas tardías. No sobrescribir sus entradas ni convertir el
  resultado de esta medición en autorización de dispositivos.
