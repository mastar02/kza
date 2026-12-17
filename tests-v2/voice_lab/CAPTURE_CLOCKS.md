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

## Revisión posterior del diagnóstico de contadores

**Estado** `proposed`, 17 de diciembre de 2026 UTC. El formato
`nexa-alsa-counters-v2` añade alertas descriptivas tras la revisión de
PR9. No se aplicaron al informe original. Se conservan el muestreo, los
ajustes y todas las observaciones de cada serie completa. Al enumerar
tarjetas se omiten las que carecen de enlace `device` resoluble por
ausencia de archivo. Los cuatro puertos configurados siguen siendo
obligatorios y se verifican en ambos extremos.

Para `hw` y `app` por separado, comparar el avance en muestras multiplicado
por 62.500 ns con el tiempo real entre puntos medios. Evaluar desde cada
posición posible dos ventanas contiguas de cinco intervalos cada una
(un segundo nominal por ventana). Hay alerta si en **ambas** el avance
excede al tiempo transcurrido en más de un búfer de 5.120 muestras
(320 ms), o en ambas queda por debajo por más de ese margen. En
`counter_alerts` se registra el prefijo `hw_` o `app_` seguido de `fast`
para exceso, `stalled` para déficit con avance total nulo en las dos
ventanas y `slow` para los demás déficits. Cada código figura una vez
por sala. `counter_anomaly` marca el informe y cada par que incluya
alguna sala con alertas.

`nonadvancing` y `app_nonadvancing` cuentan intervalos sin avance de
hardware y aplicación. `hw_jump_steps` y `app_jump_steps` cuentan los
intervalos individuales cuya diferencia absoluta supera ese mismo
margen. `delay_below_available` cuenta lecturas con demora menor que
disponibilidad. Por sí sola, una lectura así, un salto o un intervalo
sin avance no activa la alerta sostenida.

La salida 0 entrega JSON sin alertas sostenidas. La salida 1 rechaza la
serie sin JSON y comunica un motivo cerrado por stderr. La salida 2
conserva el JSON completo y comunica `PR9 counter_anomaly` por stderr.
Estos límites distinguen anomalías grandes de contador. La inmovilidad
del puntero no mide ausencia de habla y el avance tampoco prueba que la
señal sea útil ni que los canales estén sincronizados.

## Relectura acotada de disponibilidad

La versión 2 invalidó dos intentos por contadores incompatibles. En una
comprobación independiente de 3.101 consultas por sala, dos de las
12.404 lecturas discreparon entre disponibilidad y diferencia de punteros,
una por 16 y otra por 320 muestras. Ninguna tenía el búfer lleno o demora
fuera del límite. Se desconoce si el origen fue una lectura no atómica de
`status`. No se deduce un fallo del dispositivo.

La versión 3 permite **una** segunda lectura inmediata únicamente si
la discrepancia absoluta es de 1 a 320 muestras, un período como máximo.
Ambas observaciones deben tener punteros y disponibilidad dentro de los
límites, misma identidad y orden temporal, sin retroceder entre ellas.
La segunda debe satisfacer la igualdad exacta. La ronda completa sigue
teniendo un presupuesto de 10 ms. Ninguna otra condición admite reintento.
La regresión usa sólo el punto medio de la lectura coherente.

Registrar por sala `pointer_rereads` y `max_reread_skew_frames`.
No equiparar una serie con relecturas a una sin incidencias. La alerta
sostenida exige dos ventanas consecutivas en la misma dirección. Los
saltos alternados pueden quedar sólo en los contadores individuales.
Una parada prolongada con bordes parciales puede generar tanto
`stalled` como `slow` en diferentes ventanas de la misma serie.
