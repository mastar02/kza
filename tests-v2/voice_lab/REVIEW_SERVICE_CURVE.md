# RW3 · Espera y servicio de la revisión privada

Prueba sintética en `6708e9ef`. Ejecutar el consumidor real de Brain con
Tokio en pausa, archivos temporales de consentimiento y una casa sin clientes
activos. El doble ML reconoce cada fila por su longitud sintética única.
No hay dispositivo, modelo, HTTP, reproducción ni conservación de muestras.
La espera mínima de 5 s, la separación de 1 s entre inicios, los presupuestos
de 2 y 18 s, las prioridades y los reintentos pertenecen al código medido.

* Contraste adversarial sin cola nativa residual. Una orden directa, dos
  rellenos, un repaso y su comparación CPU. Entregar hasta cuatro observaciones
  incompletas autenticadas durante los intentos CPU de esa orden. Verificar
  que no avanza el reloj de voz en vivo. Como control entregar las cuatro
  después de completar la comparación. Revisar la causa terminal en la ficha.
* Curva factorial. 24 llegadas, rotando órdenes, observaciones incompletas y
  conversaciones, dos de cada tipo en cada una de cuatro salas. Periodo medio
  20, 10 o 6 s. Llegadas regulares, tríos simultáneos o tríos con desfases
  de 0, 1 y 2 s. Una orden recibe también el canal opuesto. Supuestos de
  servicio fijo en ms por RPC, sin latencia de transporte ni espera previa
  de admisión. Rellenos y repaso 215, CPU 4300 o 4600, señal 290 o 400.
  Si se interrumpe CPU, su permiso sigue ocupado hasta el fin inicialmente
  previsto. Otro intento CPU en ese intervalo devuelve ocupado. El trabajo
  de señal mide el texto aunque no haya diagnóstico acústico opcional.
* Cortar antes de 24 periodos y volver a contar tras 600 s virtuales sin
  entradas. La carga demandada incluye las etapas aún no elegibles. Por
  etapa, espera hasta el primer intento real por fila y demora hasta el
  último éxito requerido, desde el ingreso, p50 y p95 por rango superior.
  Mostrar denominadores, trabajo pendiente al corte, intentos interrumpidos,
  presupuesto vencido, trabajo descartado y causa terminal. No imputar
  demora cero a una fila sin intento. La ventana de retención no vence en
  estos horizontes. Un control aparte supera el límite de la comparación.
  Una cuota de despacho no prueba que la RPC llegue a terminar.

```sh
cargo test --offline --locked -p nexa-brain --lib rw3 -- --include-ignored --nocapture --test-threads=1
```

El ensayo caracteriza estas fases de llegada y estos costes. No estima
frecuencias de uso doméstico ni autoriza cambios de permisos, registro,
plazos o prioridad de la voz en vivo.

## RW5 · Un adelanto limitado para una cola de señales

Prerregistro sobre `cef9d552`, con las notificaciones y el vencimiento de
RW4. Ensayo exclusivo de pruebas con tiempo virtual. Hipótesis de trabajo:
cuando ya terminaron los demás pases se puede reducir la demora de las
señales sin perder trabajos ni concentrar el uso estimado de GPU más allá
de los límites que se fijan aquí.

**Única variante.** A conserva 1000 ms entre inicios. B admite 750 ms
desde el inicio de la señal anterior si terminó bien en hasta 400 ms.
Puede adelantar como máximo un inicio en cada ventana móvil de 5 s.
En cada despertar se vuelven a exigir todos los rellenos correctos y todos
los repasos y comparaciones terminados, incluso si estos últimos fallaron.
El siguiente trabajo solo puede ser una señal y lo elige el consumidor
habitual. No se anticipan llegadas. El reloj de actividad en vivo, los 5 s
de espera, la rotación, las cuotas, los presupuestos y las interrupciones
siguen vigentes. La separación de 1 s usada para priorizar comparaciones
no se modifica.

* Repetir en A y B las 36 filas RW3 con las mismas llegadas, costes y
  drenaje. Comparar cada par, con corte antes del tiempo nominal. Agregar
  dos pares a 4600 ms de CPU y 400 ms de señal. El primero carga las cuatro
  salas a la vez, cada 30 s durante 18 rondas, con la misma rotación de
  clases por fila. Son 72 entregas con longitudes sintéticas diferenciadas.
  El segundo repite los tríos simultáneos de periodo medio 20 s, con
  actividad en vivo adicional a los múltiplos positivos de 13 s hasta la
  última llegada. Se notifica actividad sin crear otros audios ni RPC.
* Conservar las fichas RW3 por etapa, sala y clase. Comparar también por
  fila la demora hasta completar todas sus señales y su comparación CPU,
  con pérdidas y recuperaciones aparte. Dar el último fin y el tiempo de
  drenaje. Contar inicios y milisegundos de servicio totales y máximos en
  ventanas móviles de 5000 ms, extremo derecho excluido. Separar CPU,
  señal y el conjunto de rellenos, repasos y señales como estimación
  conservadora de GPU. Para las llamadas canceladas informar tanto el
  servicio hasta la interrupción como la reserva hasta su fin originalmente
  previsto. Una respuesta de ocupado consume un inicio y ningún servicio.
  Esta reserva adicional no cambia el doble ni genera inferencias.
* Registrar en ambos brazos si se exceden 6 inicios GPU o 2250 ms de
  servicio GPU reservado en alguna ventana. Distinguir excesos previos,
  nuevos y agravados. Descartar B ante un exceso en B, más cancelaciones
  o descartes finales por etapa en un par, pérdida de una fila CPU o señal
  previamente completada, o si la suma de las demoras de señal emparejadas
  de las 36 condiciones no disminuye. Los casos de estrés tienen veto
  propio por carga y pérdidas. No se compensan daños con ganancias de
  otras condiciones. Estas cotas solo sirven para descartar el prototipo.

```sh
cargo test --offline --locked -p nexa-brain --lib rw5 -- --include-ignored --nocapture --test-threads=1
```

Los intervalos ocupados de RPC no miden utilización física, cuotas reales
de GPU ni demora de una orden en un servidor. La prueba no habilita otra
cadencia fuera del laboratorio.
