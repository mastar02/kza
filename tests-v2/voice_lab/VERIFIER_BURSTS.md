# VT2 · Cuatro salas en la cola del verificador de nombre

## Protocolo del 17 de diciembre de 2026 UTC

[VT1](VERIFIER_CPU.md) midió la inferencia por separado. Sus dos rondas
completas y ambos órdenes conservaron las 129 lecturas por configuración.
Cuatro hilos redujeron la mediana de unas 610 a unas 250 milésimas de
segundo, con más tiempo de CPU. Interesa la latencia desde el pedido de
verificación hasta la resolución cuando otras salas usan el mismo modelo.

Reutilizar los 129 recortes de la misma fuente sellada, en su mismo orden.
Agregar al final las posiciones 0, 1 y 2 como relleno para completar
33 lotes de cuatro. En el sentido inverso invertir **las 132** posiciones.
Así se cambia el turno de cada una dentro del lote y se conservan los
mismos compañeros. El reloj de la onda, el nombre de la sala y la distancia
no forman parte del experimento. Las cuatro peticiones no corresponden
a una misma voz real. Se busca una cota de carga con cuatro pedidos
sintéticos simultáneos.

Para cada proceso calentar con el primer recorte canónico, y medir los
lotes en secuencia sin sesiones externas, publicaciones ni consumidores.
Usar una instancia de `SharedShadow`, un único permiso y el plazo de la
aplicación de 1800 ms, incluida la espera. Usar el método real `resolve`
y la entrada sin relleno acústico. El propio servicio añade sus dos
márgenes de 320 ms. La prueba de silencio ya ha terminado al entrar.
Iniciar los cuatro futuros en orden fijo con Tokio de un solo hilo y
trabajador de inferencia bloqueante. Antes del lote siguiente, esperar
el retorno del permiso incluso si caducó el plazo. Medir aparte tiempo
del proceso, CPU y RSS máximo. Poner un límite exterior por proceso.

Usar un único ejecutable optimizado para las seis celdas de cada ronda
y las bibliotecas, pesos y huellas de VT1. En orden directo medir 1, 2
y 4 hilos de codificador y en el inverso 4, 2 y 1. Ejecutar dos rondas
sin afinidad fija. Repetir como contraste de contención con la afinidad
del proceso de ensayo limitada a cuatro núcleos físicos del mismo L3 y
después a dos, sin reservar los procesadores ni cambiar la prioridad o
la afinidad de otro servicio. Declarar expresamente cualquier interferencia
con otras pruebas. No saturar el servidor ni generar carga artificial
en producción.

## Contabilidad

Para cada turno registrar el resultado real, el tiempo de resolución
en nanosegundos y, en caso de éxito, la lectura y el tiempo entero de
trabajador en milisegundos. Diferenciar caducidad esperando el permiso,
caducidad después de enviarlo y finalizaciones exitosas que exceden o
igualan el límite según el reloj exterior. Usar la decisión real de
Tokio. Calcular p50, p95 y p99 por rango más cercano, incluyendo los
tiempos agotados. El p95 de trabajador sólo existe para los éxitos.
Separar los 129 originales, los cuatro con pérdida previa, los otros
125 y el relleno. Por turno hay 33 posiciones, incluido el relleno.

Con 2 y 4 hilos vetar por orden cualquier plazo agotado, éxito tardío o
cambio de una lectura exitosa respecto de la original, aun en el relleno.
Además, en los 129 originales exigir una reducción de p95 de al menos
15 % respecto de un hilo del mismo sentido sin aumentar p99. Mantener
los resultados de las cuatro rondas por separado. No inferir el tiempo
de cola exacto por resta de dos relojes con precisiones distintas.

Ni VT1 ni VT2 prueban la captura en paralelo, la elección de sala, la
eficacia de la activación ni una acción en la casa. Queda por medir el
efecto en la captura real del simulador y el coste con el resto del
sistema antes de considerar cambiar una configuración de producción.
