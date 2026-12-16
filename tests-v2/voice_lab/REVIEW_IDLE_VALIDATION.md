# RW11-V · Validación separada de las cancelaciones de revisión

**Prerregistro de laboratorio.** Base `e2143fff`. Se contrasta la regla
fija de [RW10](REVIEW_IDLE_CPU.md) con el consumidor habitual en cuatro
calendarios nuevos. Todo el ensayo usa el reloj detenido de Tokio, la cola
de revisión y los dobles sintéticos de RW3. No se usan tiempos observados de
personas o equipos, datos de la casa ni inferencia.

## Entradas fijadas antes de medir

En cada calendario hay 24 llegadas. C es una conversación, P es un pedido
directo que atraviesa el ingreso simulado de la revisión y activa el aviso
habitual y F es una captura incompleta autenticada. La sala de la fila
`i` es `(i + i/4) % 4`, con índices desde cero, división entera y las cuatro
salas en orden RW3. Cada grupo de cuatro cubre todas las salas y rota su
primera sala. Los tiempos son segundos virtuales.

1. **irregular** empieza en cero. Los intervalos sucesivos, incluido el que
   va de la última fila al corte, son
   `8 13 0 11 7 14 10 9 12 0 14 8 9 7 11 12 13 10 0 9 14 8 11 7`.
   Los ceros son llegadas simultáneas que se procesan en orden de fila.
   Se repite C C C P. En el campo de informe `period_s` se usa cero
   para indicar que no hay periodo uniforme.
2. **uniform** conserva sólo C, una cada 11 s, con corte a los 264 s.
3. **alternating** presenta P C P C simultáneas al inicio de cada uno de
   seis ciclos de 32 s. Para los tamaños de RW3 se usan los índices locales
   `0 2 1 3` en lugar de `0 1 2 3` dentro de cada ciclo. Dos índices de
   pedido separados por dos harían coincidir un relleno de 160 ms con otro
   de 320 ms. La permutación deja posiciones, orden, etiquetas y salas
   intactos. Comprobar que cada longitud identifica una sola fila por etapa
   en todos los calendarios.
4. **late_room** presenta C C F P en los segundos 0, 10, 18 y 31 de cada
   uno de seis ciclos de 43 s. El pedido tardío de otra sala compite con
   el trabajo de las tres llegadas previas.

Para cada calendario cruzar CPU de 4.573 y 6.553 ms con señal de 287 y
383 ms, cuatro pares por calendario y 16 en total. Mantener las otras
lecturas en 215 ms. A es la referencia y B conserva RW10 bajo `SINGLE`.
A/B para 287 ms y B/A para 383 ms. Mantener ocupación residual, desempate,
presupuestos, plazos, cuotas, pausa por actividad, corte y drenaje de
600 s de RW10. Sin cambiar la política, las pruebas ni las exigencias
de los ensayos previos.

## Controles y rechazo

Repetir bajo `SINGLE` la purga al fallar una inserción y la pausa por
consentimiento con comparación ambiental en curso. Exigir interrupción
inmediata en ambos brazos y ausencia del resultado tardío. Comprobar
en el mismo ámbito que un guardado puramente aditivo sobre la única
comparación ambiental puede dejarla terminar, y que trabajo de otra sala
pendiente de CPU todavía lo impide. Verificar también el número de pares
informados al acumular y que un empate de los 56 de RW10 seguiría vetado.

Conservar cada veto de RW10 por par. Exigir entradas idénticas, drenaje
completo, ninguna pérdida de finalizaciones por fila y propósito, ningún
aumento de cancelaciones o descartes por propósito, ningún empeoramiento de
p95 de CPU o señal por sala y a lo sumo seis inicios GPU y 2.250 ms GPU
reservados en cinco segundos. Sin redirecciones, exigir además identidad de
cronología y desenlace de cada llamada. Una diferencia o un control fallido
invalida la medición. Exigir reducción estricta de cancelaciones CPU sobre
estos 16 pares solos. Informar sin ganancia los casos sin oportunidades.
Registrar también los casos adversos, sin variar calendarios o costes en
función del resultado. Un resultado favorable no autoriza una promoción
ni demuestra una mejora para pedidos escuchados en la casa.

```sh
cargo test --offline --locked -p nexa-brain --lib rw11 -- --include-ignored --nocapture --test-threads=1
```

El prefijo `RW11=` incluye únicamente los agregados sintéticos de validación.
