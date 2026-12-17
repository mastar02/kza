# WN14-I · Unir dos lecturas de la misma ventana sintética

## Propuesta de laboratorio del 17 de diciembre de 2026 UTC

Aplica [WN14](WAKE_FUSION.md) a las adquisiciones cerradas, sin seleccionar
ejemplos ni repetir inferencias de Turbo o del codificador de caracteres.
Los lectores originales reconstruyen WN5-E con Silero y verifican los activos
locales y las dos pasadas de cada caché. Conservan sus requisitos de entorno.
No hay entradas de micrófonos, sesiones privadas, órdenes ni permisos nuevos.

## Correspondencia

* En ajuste, usar los dos recibos WN8 indicados por WN12 y los dos WN6
  indicados por WN9. Cotejar inventario, exposiciones, ventanas y partición.
  El índice se cuenta dentro de cada partición, aunque los recibos intercalan
  las dos. Mantener 7.344 ejemplos de ajuste y 540 de diagnóstico. Cotejar
  sus etiquetas con WN12-L, incluido el orden de origen y rol del diagnóstico.
  Cada diagnóstico debe referenciar la misma pareja que su fila de reserva
  interna. El diagnóstico queda fuera del ajuste y de la estandarización.
* En transferencia, comprobar las dos pasadas WN8 y las dos WN9. Conservar
  las 2.740 ondas, aun las 173 sin ventana. La coordenada es el banco y
  el índice de onda original, con huecos. Nunca renumerar sólo los cierres.
  Reconstruir en ambas ramas la misma agenda de 2.567 ventanas, sus
  exclusiones y las marcas históricas. Descartar el primer banco reconstruido
  antes de abrir el segundo, conservando las coordenadas para cotejarlas.
* Cada posición liga la misma huella f32 de la ventana y dos relojes.
  T corresponde a pasos de 320 muestras, cuatro por cuadro de 80 ms.
  Con campo de 400 muestras, el lector español entrega T−1 posiciones.
  Verificar forma, orden C, finitud, vuelta exacta a f16 de Turbo, masa de
  los 41 caracteres y los bytes de ambas matrices contra sus índices firmes.
  Entregar sólo las dos vistas f32 de lectura, sin concatenar, interpolar
  ni duplicar el conjunto. La etiqueta de dirección viaja fuera de la pareja.
* Conservar los sellos semánticos originales. El tercer sello es SHA-256
  de la lista de filas en el orden del índice WN8, serializada con
  `hybrid_run.encode`. Cada fila contiene en orden partición o banco, índice,
  SHA-256 de la ventana, T, SHA-256 de Turbo f16le y SHA-256 de CTC f32le.
  Debe coincidir entre réplicas. Una discrepancia invalida el conjunto entero.

## Uso y límites

El lanzador fija la revisión y compara `source()` antes y después. Llama a
`training(root, i)` o `transfer(root, i)` con i igual a 1 o 2. Al terminar
vuelve a comprobar los cuatro índices con `unchanged(root, purpose)`, para
`fit` o `transfer` respectivamente. Esta comprobación final cubre los recibos.
La lectura íntegra de las matrices ocurre al abrir las cachés. La paridad
demuestra correspondencia del material sintético, sin establecer calidad del
modelo ni independencia estadística.
