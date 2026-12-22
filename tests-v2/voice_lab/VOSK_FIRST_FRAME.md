# VK668 · Medición del primer cuadro

Ampliación de VK664 fijada antes de abrir el primer informe de VK658.
Se mantienen las comparaciones de VK658 y VK664. Para que un comienzo
lento no se diluya entre cuadros baratos, registrar por separado el
p99 de los primeros cuadros por banco y sentido. Si llega a 80 ms, se
aplica el mismo veto que para todos los cuadros en ese lector. Informar
también cuántos cuadros alcanzaron 80 ms, aunque el p99 esté por debajo.
Un veto sobre un lector, una combinación, un banco o un sentido descarta
la modalidad completa. Los indicadores individuales explican la causa.

El avance de la unión paga el cuadro completo con ambos lectores en
serie, incluido el último, incluso si Vosk cruza primero en ese cuadro.
Los avances posteriores del lector restante se miden por separado.
El lector de control se evalúa después de ambos y queda fuera de los
tiempos por cuadro. El máximo de memoria incluye todas las sesiones de
control dentro del proceso. Se usa una CPU lógica y las opciones de un
hilo por lector. Pueden existir hilos auxiliares de las bibliotecas.

La decisión de la versión anterior se compara por sus tablas completas
e identificadores de los resultados. Repetir en un entorno nuevo no
reemplaza un resultado anterior que quedó fuera de plazo. Ninguna de
estas mediciones habilita la promoción de un detector.
