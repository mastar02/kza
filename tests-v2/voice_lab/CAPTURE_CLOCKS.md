# PR9 · Ritmo de los cuatro contadores ALSA

**Estado** `proposed`, 17 de diciembre de 2026 UTC. Base `21c7601c`.
Una comprobación exploratoria de los cuatro punteros mostró dos pares
separados por unos 170 ms después de aproximadamente 8.640 segundos, con
inicios separados por menos de 5 ms. No usar esa diferencia para ajustar
la casa. Fijar el método antes de tomar series. El experimento es
descriptivo, sin cambios en los dispositivos, modelos o decisiones.

## Pregunta y límites

¿Se mantiene una diferencia fija, aparece una pendiente o hay saltos de
lectura? Contrastar cada contador de captura con el reloj monótono del
servidor. Contrastar también cada uno de los seis pares. Un controlador
compartido y relojes parecidos no demuestran sincronía acústica. El
instante de arranque no es el instante de la primera muestra. ALSA
informa `tstamp_mode NONE`. No hay referencia común de presión acústica
ni medición del retardo interno del XVF3800.

En la aplicación, `ring/arrival.rs` fecha la escritura que completa un
cuadro de 1.280 muestras con el reloj del host. Cada sala lo hace por
separado. Una diferencia acumulada en el número de muestras no se suma
directamente al tiempo de entrega. Las fases de los cuadros y los lotes
sí pueden alterar el momento observado del disparo. No corregir la hora,
la confianza ni la selección de sala con este experimento.

## Protocolo previo

Usar únicamente como `nexa` el lector
[`watch_capture_clocks.py`](../../deploy/nexa/watch_capture_clocks.py).
No abrir un PCM adicional ni tocar controles. Resolver las cuatro
salas por su puerto configurado. Exigir en cada extremo el mismo dueño
del hilo de captura dentro de `nexa-audiod.service`, puerto, tarjeta,
formato S16_LE entrelazado estéreo, 16.000 Hz, período de 320 y búfer
de 5.120 muestras por canal. Invalidar la serie si hay cambio de dueño,
discontinuidad del arranque, retroceso del puntero, pérdida de lectura,
estado que deje de ser RUNNING o un contador incompatible.

Primero comprobar la lectura durante 30 s. Después observar 1.200 s
con un intervalo nominal de 200 ms y un desplazamiento determinista
menor de 17 ms del objetivo intermedio para variar la fase. Alternar
el orden de los cuatro puertos. Registrar en memoria sólo contadores
y tiempos de esta prueba. Evitar ráfagas de recuperación si se retrasa
el observador. Exigir que cada ronda dure a lo sumo 10 ms, sin demoras
de inicio de 100 ms ni ausencias. Si se excede un límite, descartar la
serie y repetir sin ocultar el intento. No persistir identificadores
de dispositivo, tiempos de arranque, trazas crudas ni datos de audio.
No depende del estado del panel de conversaciones.

## Cálculo

Tomar el punto medio de cada consulta a `status`. Calcular el residuo en
ns como el instante de arranque más `hw_ptr × 62.500` menos el instante
de lectura. Ajustar con mínimos cuadrados una recta al residuo frente
al tiempo monótono transcurrido y medir los desvíos absolutos. La
pendiente en partes por millón describe el ritmo observado del puntero,
incluidos los efectos del USB y el controlador. Publicar duración,
cotas de sondeo, variación de punteros, disponibilidad, retardo y
resumen de los residuos. Para cada par usar el primer residuo menos
el segundo frente al tiempo medio de ambas consultas. Indicar también
la deriva proyectada a siete segundos si se mantuviera esa pendiente y
la diferencia de las medianas del último y primer sexto de la serie.

Mantener la salida en un solo informe agregado, con los percentiles por
rango superior, versión de la medida y permiso de promoción falso. No
seleccionar un perfil por la pendiente. Guardar sólo agregados y huellas.
