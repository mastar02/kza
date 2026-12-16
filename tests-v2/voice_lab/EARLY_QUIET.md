# LP6 · Salida temprana de una escucha que nació en silencio

## Prerregistro del 16 de diciembre de 2026 UTC

**Estado propuesto.** En [LP5](ONSET_READS.md) las 12 solicitudes con dos
entregas corresponden a una pausa entre el nombre y el cuerpo. El pulso
artificial se ubicó 30 cuadros antes del comienzo anotado. El primer
recorte se cerró al terminar el cuadro 104. Un nuevo cruce en el 105 abrió
otra captura sin el nombre completo. No juntar recortes ni completar la
primera orden con una frase posterior. Comprobar si es posible liberar
el micrófono antes de la primera sílaba.

### Cambio experimental

Solo para un commit de laboratorio con `voice-lab` y fuera de la release.
Comparar la versión B de [LP4](ONSET_PRESSURE.md) con una única variante C.
La diferencia permitida es cerrar por falta de voz al llegar al vigésimo
cuadro después del cruce, 1.600 ms, si la escucha primaria sigue abierta y
el seguimiento de LP3 confirma nivel y actividad bajos, sin discontinuidad.
Este tiempo, menor que los 2.500 ms habituales, deja aproximadamente un
segundo para recuperar el prefijo antes de las pruebas con pulso 31 o 32.

- Exigir el estado de escucha de LP3. Activación inicial y los veinte
  cuadros contiguos con RMS positivo hasta 0,004 inclusive y actividad
  de voz en [0, 0,2). Sin cuadros de voz en el prefijo normal de memoria
  completa, reproducción, seguimiento, otra entrega, origen perdido ni
  veto de recorte heredado. La prueba no exige que el RMS de todo el
  prefijo anterior haya sido bajo.
- Solo se permite pasar de escucha a rechazo. Mantener el cierre por
  nivel, el tiempo máximo, los estados de disputa, la devolución al
  detector y las condiciones del siguiente cruce. Rechazar también cuenta
  como un intento ante el control de actividad. No conservar audio de
  la captura descartada ni completar una orden con otra. Un nuevo cruce
  tiene que sostenerse por sí solo.

### Contraste

Repetir desde cero los 1.204 WAV de LP4 en el orden fijado, usando las
mismas entradas crudas y el mismo ejecutor de sala. No alterar LP1 ni
el cálculo de posiciones. Registrar la revisión y árbol de la variante.
Usar la referencia B con SHA-256
`47a2268ba4d7902697801383b88dc60a84ab2f43bfa94deface4c2a41bd399af`.
La primera divergencia temporal de cada ejecución afectada debe ser el
rechazo anticipado a exactamente veinte cuadros de una apertura real del
simulador. Comprobar continuidad de los puntajes y niveles. El primer y
último recorrido sin pulso deben seguir siendo idénticos entre sí.

Medir en toda la grilla, en las ejecuciones sin pulso y en LP5, la
cobertura íntegra por una sola publicación sin marca, los cambios de
texto potencialmente expuesto, el comienzo y final perdidos, la cantidad
de órdenes fragmentadas y el tiempo hasta liberar la captura. Separar
cambios de publicación de cambios en la detección. Desglosar por banco,
consultas, encendido, apagado, otros pedidos y controles. Las posiciones
de un mismo WAV son ensayos asociados. No conceder crédito por mantener
varios fragmentos de una misma orden.

No considerar para el servicio si se pierde una solicitud completa, si
aparecen nuevos controles publicados o exposiciones antes recortadas, si
aumentan los envíos múltiples o si se altera un primer cierre sin
evidencia de silencio. Incluso un resultado enteramente favorable exige
pruebas de interpretación, recuperación, colas, salas en competencia y
validación independiente. Una ausencia de voz larga puede corresponder
a una pausa intencional. Una activación sintética no determina la tasa
de este problema en la casa. Retirar el cambio experimental de la rama de
integración y comprobar que el código activo queda idéntico al anterior.
