# RW9 · Guardado durante una revisión ambiental

**Propuesta de simulación.** Base `e5fabf56`. La curva de [RW7](REVIEW_AMBIENT.md)
redujo cancelaciones CPU, pero tuvo regresiones de demora por sala. Se
contrasta una excepción más estrecha después de la corrección de purgas.
Sólo en tests con reloj virtual. Ningún resultado habilita el cambio.

## Supuesto y límites

A mantiene los avisos actuales. B usa el aviso de espera ya ensayado en RW7
únicamente cuando se guarda una conversación durante una comparación CPU de
otra conversación y no hay trabajo de pedidos pendiente en ninguna sala.
No se predice la llegada siguiente. Una orden nueva o un cambio de permiso
pueden cancelar la comparación inmediatamente, incluso en el mismo instante
del guardado. El único consumidor sigue aplicando las prioridades y pausas
existentes. Se conserva la hora de última actividad, aunque no se cancele.

Además de todas las comprobaciones RW7 antes y después de insertar bajo
el mismo bloqueo, exigir lo siguiente.

* La comparación es de una fila ambiental con sesión. Excluir interrupciones
  o continuaciones en la fila activa o en la nueva. La inserción debe sumar
  exactamente una fila válida. Sin expulsión ni cuotas al límite.
* Los pedidos publicados y las capturas incompletas deben haber concluido
  su primera lectura cuando corresponda, su transcripción, su comparación
  CPU y todas las pruebas de señal. Un error terminal no está pendiente.
  Contar las dos variantes de relleno de la bóveda independientemente de las
  filas. Ante una solicitud posible o pendiente del otro canal, abstenerse
  incluso si nunca llega una respuesta.
* La bóveda y el archivo deben conservar margen para la RPC completa en
  ambos relojes aplicables, incluidas las etiquetas de conversación. Excluir
  ventanas con marcas de borrado. No alterar permisos, cuotas, vencimientos,
  purga, prioridades, reintentos ni el canal de interrupciones.

## Comprobaciones y calendarios

Usar los dobles y el consumidor real de RW7. El testigo de orden directa debe
seguir cancelando en A y B. Repetir con comparación ambiental en curso y
exigir que sólo B complete ante una inserción aislada. En ambos brazos y
con ambos orígenes, la actividad simultánea antes y después, pausa, borrado,
expulsión y caducidad deben prevalecer. Repetir el rechazo tras purga
y los controles de estado, página y anotación de RW8. Incluir controles
específicos de los pendientes de otras salas y del despertar al llegar
una conversación sin otra actividad. Sin inferencia, audio real ni HA.

1. Reproducir sin cambios las 44 parejas de RW7, con la referencia actual
   de esta base. Mantener sus cuatro combinaciones de CPU y señal, el orden
   contrabalanceado de A/B, la ocupación residual, el desempate a favor del
   ingreso y los 600 s de drenaje.
2. Medir separadamente ocho parejas adicionales, cuatro costes por calendario.
   Cada uno tiene 24 llegadas y usa las longitudes y cuatro salas de RW3.
   En cada ciclo rotar una sala el punto de partida y avanzar una por fila.
   El corte es el comienzo del ciclo inmediatamente posterior al último.
   * `return` tiene seis ciclos de 24 s. Conversaciones en los segundos
     0 y 7, pedido en el 8 y captura incompleta en el 9. Se comprueba que
     una comparación preservada en el primer guardado cede al pedido.
   * `surge` tiene tres ciclos de 31 s. Conversaciones de las cuatro salas
     al inicio, dos más en el segundo 10 y dos pedidos en el segundo 16.
     Así se ejerce presión sobre la cola de señal y el retorno a solicitudes
     simultáneas en otra fase del trabajo.

## Rechazo y reproducción

Aplicar los contadores, percentiles y vetos de RW7 a cada calendario, con
inicios estimados que excluyen los rechazos inmediatos por ocupado. Comparar
también cuántas comparaciones por clase se interrumpen por llegadas sólo
ambientales o con pedido simultáneo. Exigir menos cancelaciones CPU en cada
bloque de 44 y 8, sin compensar pérdidas. Una prueba sin oportunidad no
demuestra una ventaja. Bloquear ante diferencias de entradas, purga sin
interrupción, trabajo no drenado, finalización perdida, más cancelaciones o
descartes por propósito, peor p95 por sala de CPU o señal, más de 6 inicios
GPU o más de 2.250 ms GPU reservados en 5 s. Conservar los resultados
adversos. Un cambio de demora simulada no implica un cambio de latencia en
la casa ni de comprensión de órdenes.

```sh
cargo test --offline --locked -p nexa-brain --lib rw9 -- --include-ignored --nocapture --test-threads=1
```

El prefijo `RW9=` contiene sólo agregados de esta simulación.
