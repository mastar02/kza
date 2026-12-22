# LP288 · Aprovechar el margen restante de una entrega larga

## Pregunta del 22 de diciembre de 2026 UTC

LP282 puede adelantar el comienzo de una orden que ocupa 48 o 49 cuadros
de 80 ms. Queda sitio para dos o un cuadro respectivamente. La implementación
habitual conserva tres o ninguno. ¿Qué gana el reconocimiento al conservar
exactamente lo que cabe, sin tocar la cola ni superar cuatro segundos?

El piloto de geometría se conoce. En VD54 los cuatro cambios nativos no
aumentaron la cantidad de pedidos con cobertura completa. Un control ganó
cobertura. No se conocen todavía las lecturas de esta comparación. Es un
ensayo exploratorio sobre señales sintéticas ya estudiadas. No hay datos
de la casa, micrófonos, voz de personas ni acceso a dispositivos.

## Diseño

1. Usar los tres bancos completos y ambas direcciones del ejecutor
   [LP284](SOFT_ATTACK.md). Comprobar contra el flujo y los armados
   originales de FT97, sin reconstruir las referencias a partir de texto.
   Fijar como control la segunda vía de `68389b26`, con la condición de
   continuidad, y como candidata la segunda de `f08e02da`, cuyo único
   cambio frente a `87bb09fe` es activar la opción de laboratorio. La
   revisión del límite absoluto del primer cuarto en LP285 se contrasta
   aparte. No combinar cambios de esa otra variante en este informe.
2. Verificar igualdad exacta de los brazos desactivados, respuestas,
   contadores, otras publicaciones, final, estado de corte y origen.
   Exigir que los únicos cambios sean en el inicio de la primera entrega
   primaria, de una sala sin disputa ni corte indicado, y que todos y sólo
   ellos entren en el inventario. Verificar las posiciones ausentes y la
   deriva histórica. No admitir una deriva en el grupo medido. Conservar
   siempre los negativos y los pedidos, también los que siguen recortados.
3. Fijar la huella de todos los recortes antes de reconocer. Leer las
   mismas señales en CPU con un hilo, Turbo, WLA1 y WLA2, en orden directo
   e inverso, `int8_float32` y `float32`, como en [LP200](EDGE_READS.md).
   Agrupar bytes idénticos sólo dentro de la columna. No existe lectura de
   un recorte intermedio simulado. Mantener separados los tiempos de
   adquisición de la verificación sin inferencia.
4. Aplicar los mismos criterios de LP200. Medir cobertura, nombre,
   palabras, intención y propuesta inerte, casos ganados y perdidos,
   exposición en controles y estabilidad. Una regresión, una lectura
   inestable o un aumento de exposición veta el brazo. Exigir además al
   menos una ganancia en pedidos, repetida en ambas precisiones y sentidos.
   Separar siempre la cobertura nominal del reconocimiento. Sin promoción
   automática ni acciones. No presentar las lecturas como éxito de la casa.
