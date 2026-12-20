# SS140 · Leer la mezcla en el intervalo que abrió el separador

Experimento sintético del 20 de diciembre de 2026. Las voces de VD86,
los resultados de SS132 y las referencias son conocidos. La comparación
se define antes de transcribir la mezcla. No constituye una validación
independiente, un cambio del umbral de activación ni una autorización
para controlar la casa.

## Pregunta

Si abrir una ventana sobre la señal separada permite recuperar un pedido
perdido, ¿cuánto del resultado corresponde al intervalo elegido y cuánto
depende de transcribir esa misma señal separada? En particular interesa
saber si el nombre o el apagado local se pierden al separar las voces.
La mezcla original puede incluir intervenciones de otra persona. No se
puede atribuir una palabra al hablante correcto sólo por una coincidencia.

## Selección previa

Se mantienen los 1.528 casos disponibles y los ocho huecos del banco
de SS132. En cada brazo se toman todos los primeros recortes nuevos
donde la captura original no publicó nada. La selección depende de esa
captura y de las publicaciones del separador. No depende de las palabras,
los tiempos de la anotación ni la decisión de la casa. Se conserva el
subconjunto sin cruce nativo, veto ni publicación múltiple para describir
un límite más restrictivo.

| Señal que produjo la ventana | Ventanas nuevas | SHA-256 de la medición SS98 |
| --- | ---: | --- |
| noisy | 245 | `bfcd5337b72cc55b35dc65936fbdce3c749dd0e93aece53c60aaaf3602eeb309` |
| clean | 211 | `2f0790f9ed10b7890ea4bd4fc79d1b1272df08591e3449e80449cab83d9e7a6c` |
| enhance | 56 | `89f4665aa39e95bc569af8c0d03bca5e954f433c506dc219faf49e172e3027ec` |

## Lectura y puntuación

Para cada intervalo de muestras [inicio, fin) se conserva el audio de la
salida seleccionada y se extrae la misma región de la mezcla que entró al
separador. Un brazo no comparte intervalos con otro por defecto. No se
vuelve a buscar el nombre ni se modifica la ganancia, el relleno, la cola,
los vetos, la verificación secundaria o la sala. Estas condiciones permiten
comparar únicamente la señal que entra en la primera transcripción.

Cada señal se transcribe de nuevo en orden directo e inverso con la receta
local de SS132. Son cuatro servicios por brazo, 2.048 lecturas en total.
Los hashes de cada bloque, los modelos, los parámetros, los recortes y las
revisiones de software se fijan antes de medir. Las señales, las órdenes
de lectura y los recibos de la casa deben estar vinculados y publicar
únicamente lotes completos. Se comprueba la repetición frente a SS132.

El doble FT63 aplica los mismos tiempos simulados, permisos, estado
inicial, verificador y modelo silencioso de SS132. Se informan los cambios
de la mezcla a la señal separada y las diferencias al invertir el orden.
Se distingue un acierto íntegro de un efecto sin cobertura, un control
expuesto, un duplicado y un intento accidental. Ganar un riesgo es una
regresión. Nunca se escoge la mejor lectura de cada caso conociendo su
respuesta. No se suman mejoras de brazos ni de los dos recorridos.

## Límites

Un texto o una acción correcta en el simulador no demuestra causalidad
en tiempo real. Se reutiliza el verificador del intervalo separado incluso
al sustituir el audio del lector principal. La comparación no mide el
costo de decidir esa sustitución ni la latencia acústica. Los resultados
se mantienen como diagnóstico. Está excluida la ejecución en producción.
