# BA15-T · Lectura de los nuevos recortes y su repetición

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Complemento de
[BA15](ADDRESSED_CONTROLS.md) fijado tras el doble cotejo de las dos
síntesis y antes de terminar la adquisición nativa y reconocer los
recortes. Las 1.152 señales forman el único conjunto de este ensayo.
Se conservan 143.349 cuadros de 80 ms, sin muestras limitadas en la
mezcla. No se usa para ajustar los motores ni se abren reservas anteriores.

## Recorrido

1. Fijar la huella de las dos generaciones, de la adquisición nativa
   y de la repetición de los tres brazos, las respectivas revisiones
   y la identidad de los ejecutables. Cotejar las señales contra la
   caché, la traza del nombre y el banco de ritmos. VAD y la sonda P12
   sólo constan en la caché. El pase nativo de P12 subordinada escribe la
   caché antes de poder ensayar el filtro. Toda divergencia de entrega
   entre ese pase y el brazo de observación se comunica como bloqueo.
2. Hacer dos recorridos completos. Primero visitar las ondas en orden
   del manifiesto y después en orden inverso, invirtiendo asimismo el
   orden de los brazos. Iniciar una nueva instancia del modelo en el
   segundo recorrido. Compartir las dos lecturas únicamente en el mismo
   recorrido, onda e intervalo verificado, conservando los metadatos de
   cada publicación. Una onda sin entregas no ocasiona lecturas. Un brazo
   con varias entregas de la misma onda invalida la comparación de una
   columna por brazo. No retener sólo la primera.
3. Reutilizar el procedimiento de EA2 en español. Turbo FP16 en GPU 0,
   dos hilos, haz cinco, celda 000 sin pistas ni VAD adicional. Una
   lectura desde el comienzo exacto y otra con 320 ms de ceros al
   principio. Comprobar temperatura, ocupación y memoria con los límites
   de FA1, sólo con exclusión mutua de inferencias del laboratorio. Sin
   conexión a servicios externos ni al trabajador activo de la casa.
4. Guardar en el orden original de ondas, incluso al volver. Para cada
   columna comprobar la identidad de onda, recorte, puntuaciones,
   lectura de la sombra y procedencia. Reproducir en frío cada vínculo
   sin ASR. Las dos pasadas deben coincidir en el texto y las mediciones
   del motor exceptuando sus tiempos. Conservar divergencias verificables,
   sin elegir la lectura más favorable. Para TR1 se toma el primer
   recorrido. La copia del contenido de ASR de una publicación coincidente
   no copia su tiempo de sombra de un brazo a otro.
5. Medir WER sobre publicaciones y sobre todas las ondas de cada grupo.
   Las omisiones aportan la longitud del guion de referencia a la
   distancia de edición. Comparar también aciertos literales del primer
   intento y con relleno, nombre inicial, negaciones, demora y consumo.
   Informar por separado controles invocados, cancelados, citados, sin
   nombre y con nombres confundibles. No dar por autorizado un cambio
   por una lectura correcta o por la coincidencia de las dos pasadas.
6. En la casa de TR1 usar las instantáneas de 2.5.49 y candidata 2.5.50
   de [BA14-M](LIVE_MATRIX.md), empezando por `on_off` y `silent`.
   Probar las otras once condiciones y la secuencia inversa con procesos
   de prueba independientes. Conservar el orden de publicaciones en cada
   archivo. Atribuir un bloqueo a la etapa donde se observó. Medir por
   separado candidatos, aciertos y fallos compartidos. Todos los
   inhibidores definidos en BA15 se mantienen.

Sólo se publican métricas sintéticas agregadas y huellas de inventarios
en la documentación. Los WAV, salidas de reconocimiento y recibos quedan
fuera de Git y del índice de documentos. Una promoción de producción
requiere evidencia diferente y la autorización doméstica vigente.
