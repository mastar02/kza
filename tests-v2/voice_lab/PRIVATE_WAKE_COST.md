# Cuatro detectores simultáneos con y sin P12

## Protocolo PC1-C previo a la ejecución, 16 de diciembre de 2026 UTC

Estado `proposed`. Base `05038596954a66f0c6a6496fad5e2a79571b6186`.
Ensayo complementario de [PC1](PRIVATE_WAKE_COVERAGE.md). Medir el costo
de añadir la lectura privada P12 al trabajo de openWakeWord en CPU con
cuatro flujos simultáneos, forzando todos los cuadros de síntesis a ser
elegibles tras el calentamiento. No usar micrófonos, grabaciones de la
casa, RPC, archivos de ejecución ni servicios activos. No probar acciones.

1. Reutilizar solo las huellas congeladas de `tune` y de los cuatro
   modelos de `shared_wake`. Formar cuatro secuencias diferentes, idénticas
   entre rondas. Para el flujo i y segmento j, ambos desde cero, tomar
   la voz (i+j) módulo 3, el perfil (i+j) módulo 2 y la frase en posición
   j de [1, 0, 5, 7, 12, 17, 34, 48, 3]. Son 36 WAV sintéticos distintos.
   Incluir los primeros 87 bloques de cada WAV desde su origen, sin los
   ceros previos y posteriores que añade el lector de casos. Conservar
   solo 750 cuadros continuos de 80 ms por flujo. El último segmento
   aporta 54. No reiniciar al cambiar de segmento. Preceder cada flujo
   por 32 cuadros adicionales de ceros que calientan la vía principal
   antes de consultar P12.
2. Calcular una sola vez, antes de medir, los cruces con P12 independiente
   en las cuatro secuencias, con el mismo calentamiento y reinicio entre
   flujos. Liberar el clasificador independiente antes de las rondas.
   Hacer dos réplicas en orden A–B y B–A. Cada ronda carga cuatro motores
   nuevos, uno por hilo, antes de iniciar el reloj común. A llama solo
   a `wake_score`. B añade `lab_private_crossing` en el historial de cada
   uno tras completar cada cuadro elegible. Esta llamada de laboratorio
   es exclusiva de material sintético y de la compilación `voice-lab`.
3. Usar entregas simultáneas programadas desde un mismo origen monotónico
   más 80 ms por índice. Cada hilo espera su entrega y procesa todas las
   tramas, aun si hay atraso. No mover las entregas posteriores ni omitir
   tramas. El plazo es la siguiente entrega nominal. Terminar en el mismo
   instante del plazo cuenta como cumplimiento. Cuatro rondas suman
   12 000 cuadros medidos y 240 s nominales. Limitar la prueba a cinco
   minutos excluyendo la compilación. No repetir para descartar una
   observación lenta.
4. Informar en nanosegundos p50, p95, p99 por rango superior más próximo
   y máximo de espera desde la entrega prevista hasta iniciar el trabajo,
   llamada primaria, lectura extra, trabajo total y finalización desde
   la entrega prevista. Dejar el extra de A ausente. Contar plazos perdidos
   al terminar la vía primaria y los adicionales al terminar P12,
   plazos perdidos por cualquier flujo y dispersión del inicio de los
   cuatro hilos. Separar cada ronda, los flujos y el agregado por modo.
   Contar cambios de cumplimiento en posiciones emparejadas entre A y B.
5. Exigir igualdad de bits F32 del primario para todos los cuadros
   correspondientes, incluido el calentamiento, cruzando cada ronda con
   la primera A. Exigir coincidencia de todos los cruces de B con
   el P12 independiente en ≥0,90 F32. Contar por separado los cruces
   primarios ≥0,40 F32. Comprobar casos con y sin cruce en cada detector
   sobre el conjunto de cuatro secuencias y evitar resultados vacíos.
   Rechazar una lectura secundaria ausente en B. Comprobar pesos y
   procedencia antes y después. Solo conservar métricas agregadas y
   huellas del ensayo sintético.
6. El presupuesto p99 menor de 1 ms de PC1 corresponde al ensayo de un
   flujo. Referirlo también en este contraste, de forma descriptiva.
   La espera de planificación y la actividad de otros procesos pueden
   cambiar el resultado. Cuatro hilos de inferencia ejercitan la sección
   de wake, sin Silero, ALSA, segmentación, permisos, colas de Tokio ni
   reproducción. El tiempo de pared incluye desalojo del hilo por el
   sistema operativo. No mide tiempo de CPU consumido ni disponibilidad
   de los micrófonos. No usarlo como evaluación de exactitud, verificación
   de privacidad o autorización para instalar cambios.
