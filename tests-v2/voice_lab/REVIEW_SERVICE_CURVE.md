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
