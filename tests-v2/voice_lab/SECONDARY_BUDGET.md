# WK414 · Coste del testigo de una entrega secundaria

Propuesta de laboratorio del 22 de diciembre de 2026 UTC. Relectura
sintética de [WK366](SECONDARY_CONFIRM.md). Las diferencias de WK366 ya
son conocidas. La lectura principal registrada allí era WLA1 con Cohere.
Este análisis separa cambios del testigo a igualdad de lector de la frase.

## Inventario y presupuesto

Reabrir el índice de WK366
`fee7ee83b348b2523be9ff761bd2549742327fb3e4e38e7db51fda9b4c5cce86`
de la revisión `216b98bfb241504b71a86017bafc8231ccda027b`, sus fuentes, 18
recibos y resultados. Recalcular la proyección original antes del nuevo
informe. Comparar Parakeet con Nano y con Cohere para cada uno de los
tres lectores primarios. Mantener los dos órdenes y las 117 posiciones,
57 pedidos y 60 controles ya publicadas. Mantener aparte los 14 controles
cancelados sin testigo. No recortar de nuevo ni ejecutar el simulador o
un servicio real.

El umbral operativo del verificador es estricto. Rechazar el testigo
vacío. Exigir que su latencia observada más una espera hipotética fija
sea menor de 1.800 ms, también si el valor registrado es exactamente
1.800. Contrastar 0, 100, 300, 800, 1.500 y 1.800 ms de espera.
No sumar dos veces el tiempo de solapamiento. Mantener independiente la
etiqueta original de oportunidad de la ventana, hasta 1.600 ms del final.
La edad impuesta en la simulación con cierre más 240 ms no se modifica.

## Límites de la lectura

- Separar soporte, coincidencia léxica, puerta multivelocidad, admisión,
  plan confirmado, reproducción y acierto oportuno según disponibilidad
  en las dos pasadas. Un plan no garantiza reproducción ni identifica por
  sí mismo el permiso aplicado. No sumar efectos de dos órdenes de visita.
- Informar ganancias y pérdidas por posición sobre todo el banco, pedidos,
  referencias, variantes, F02, F02 con variantes, acciones, consultas,
  aclaraciones, controles y cancelaciones. Los grupos se solapan.
  Conservar vetos, exposiciones, incidentes y diferencias entre pasadas.
  Un control sin testigo no se convierte en éxito.
- Una cota de disponibilidad con espera supuesta no mide el reloj de
  producción. No observa preempción, colas, permisos ni invalidación por
  otra activación. No modela una publicación que no existió. No elegir un
  vencedor sobre estos mismos datos ni cambiar criterios de autorización.
  Si un resultado cambia al completar el plazo real, conservar ambos
  valores y señalar la causa. No exportar texto ni audio.
