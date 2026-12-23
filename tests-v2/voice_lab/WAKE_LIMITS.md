# HC1093 · Límites de la detección por puntajes acústicos

23 de diciembre de 2026. Prueba sintética posterior a
[HC1067](BACKGROUND_CROSSINGS_RESULTS.md). Ya se conocen BA1 y sus particiones.
No hay evaluación independiente. De los 90 pedidos sin entrega normal, 84
no alcanzan los umbrales del primario ni del banco. ¿Cuántos de esos 84
pueden distinguirse de controles con las mismas dos señales, o añadiendo
el tercer puntaje acústico P12? La unidad de cuenta es la onda.

## Población

Reabrir las mismas entradas que HC1067, exigir su sello, las 1.204 ondas,
156.963 cuadros de 80 ms y la identidad de las 856 ondas sin cruce a través
del banco completo. La referencia usa los umbrales nativos de la primaria
y del banco. Evaluar solamente las ondas sin ningún cuadro que alcance esos
umbrales. Verificar que ninguna tuvo entrega. Esta condición mira toda la
onda y sirve para aislar un problema. No es un filtro causal de producción.

Distinguir pedidos, apagados F02 y F04, controles sin invocación y las seis
clases de controles con nombre de [FJ1](FUNCTION_JOURNEY.md). Un control
con nombre puede necesitar una respuesta. No debe autorizar una acción
inmediata. La coincidencia acústica de cualquier grupo no determina el
texto ni el resultado de la casa.

## Pregunta y regla de comparación

Fijar por separado dos conjuntos que deben quedar sin coincidencias nuevas.

* `unaddressed` protege sólo los controles sin invocación.
* `controls` protege todos los controles, incluidos los que contienen el
  nombre. Es una restricción adicional para analizar coste y ambigüedad.

En ambos casos medir primero qué admite una regla calculada exclusivamente
con los controles de `tune`, sin emplear los pedidos para ajustar nada. Contar
por separado los controles que entran en `guard` y `holdout`. Después medir
una cota retrospectiva usando todos los controles protegidos de BA1. Esta
segunda medición usa las etiquetas de las tres particiones y no se debe
evaluar como generalización. No guardar ni exportar umbrales ni reglas.

Usar los puntajes nativos, sin cuantizar, con dos coordenadas (primaria,
banco) o tres (las anteriores y P12), para cada una de estas tres familias.

1. **Umbrales independientes**. Basta superar estrictamente el mayor
   puntaje protegido de una coordenada en al menos un cuadro. Es la mayor
   cobertura que puede obtener un OR de umbrales sin aceptar los controles
   protegidos. Los empates se rechazan.
2. **Máximos por onda**. Considerar cualquier regla monótona no decreciente
   sobre el vector de máximos de cada detector. Pueden corresponder a
   instantes distintos. Un control con todos sus máximos mayores o iguales
   que los del pedido lo bloquea.
3. **Cuadros simultáneos**. La misma regla monótona se aplica por separado
   en cada cuadro. Cualquier cuadro aceptado basta. Sólo queda bloqueada la
   onda si cada cuadro está dominado por algún cuadro protegido. Los
   testigos pueden provenir de controles diferentes.

Para 2 y 3, aceptar todo punto no dominado alcanza la cota. Si un punto
está dominado, cualquier regla monótona que lo acepte debe aceptar también
el testigo. El complemento del conjunto dominado es monótono porque
aumentar una coordenada nunca crea un testigo. Así se obtiene el mayor
conjunto admisible sin buscar un umbral sobre las frases objetivo. Una
regla temporal con memoria, información fonética u otro modelo puede
salirse de estas familias. No extrapolarles la cota.

## Comprobaciones

Contrastar con enumeración exhaustiva en ejemplos pequeños, con empates,
máximos en tiempos distintos, duplicados y orden inverso. Comprobar que
sumar P12 no reduce la cota, proteger más controles no la eleva y los dos
análisis conjuntos contienen los casos de umbrales independientes. Verificar
el censo completo, la ausencia de admisiones en los controles usados como
referencia y que el recorrido inverso reproduzca los conjuntos por onda.
Reabrir los insumos al cierre. Publicar sólo conteos, restricciones y
huellas. No medir ni ejecutar acciones, alterar permisos o aplicar reglas a
micrófonos reales. Si aparecen controles nuevos en la reserva, la extensión
de ajuste queda descartada como protección suficiente.
