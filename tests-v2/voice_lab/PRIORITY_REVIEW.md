# RV416 · Prioridad de la lectura concurrente en CPU

Propuesta para laboratorio del 22 de diciembre de 2026 UTC. Partir de
`422748ad30a3da68e296e0878ec9ff30ea1e289f`. Sólo RT55 sintético. No
intervienen conversaciones, GPU, servicios de la casa ni acciones.

## Pregunta y control

En las dos pasadas de [RV394](PARALLEL_REVIEW.md) se recibieron 24
lecturas de 24 sin alterar los resultados previos, pero el aumento
mediano por par caliente fue de unos 630 y 650 ms. ¿Se puede reducir
esa interferencia bajando la prioridad de la segunda lectura sin que
quede trabajo pendiente tras la primera?

Conservar la selección, los pesos, la CPU, la trama del RPC, el plazo,
el orden A/B y B/A y las comparaciones de RV394. Una réplica recorre las
24 posiciones y la segunda invierte las posiciones y cada pareja. En A
se lee el original. En B se añade WLA1 en paralelo, nunca una cola.
Usar en cada réplica un proceso Linux nuevo con nice 13 y cuatro hilos
de inferencia para WLA1. Tanto el cargador temporal de WLA1 como el hilo
que entra en el lector trabajan a nice 13 en control y 19 en candidata.
Correr control 1, candidata 1, candidata 2 y control 2, en serie. No
atribuir las diferencias de coste sólo al planificador. Otras tareas
del servidor pueden cambiar durante el ensayo.

Hacer dos censos estables antes y dos después de cargar. Exigir una o
más tareas nuevas con la prioridad prevista y ninguna alteración del
conjunto anterior. Confirmar la salida del cargador antes de censar.
Comprobar el hilo que entra en el lector y su prioridad antes y después
de cada llamada. Cerrar y comprobar el recuento contra el reloj nativo.
El censo muestra una coincidencia temporal. No prueba la filiación,
la prioridad futura de todos los hilos ni el tiempo efectivo en CPU.
No cambiar la prioridad del padre, REVIEW ni ningún servicio instalado.

## Criterio previo

Medir cada réplica con el criterio completo de RV394 y añadir veto por
cualquier lectura ausente o tardía mediante RV410. Una tarea nativa
puede terminar después de que deje de esperar el llamador. Conservar
ese residuo. Las salidas censuradas no son lecturas. Separar coste
frío, incremento caliente, pared, CPU, máximo residente, margen,
fallos, trabajo posterior al cierre y cambios de resultado. Exigir
también igualdad de las 24 lecturas en las dos direcciones. Comparar
la mediana de los incrementos por pareja en caliente de cada réplica
con la de su control en el mismo sentido. Exigir que ambas caigan y
ninguna exceda 500 ms. Ninguna medición abre permisos de la casa ni
valida decisiones de acción. Sólo repetir fallos de infraestructura
identificados, conservar los intentos y comunicar cualquier cambio de
procedimiento.
