# AR380 · A qué hora habría evidencia de dos micrófonos más

Ensayo sintético del 22 de diciembre de 2026 UTC. Se reutilizan los dos
bancos de desarrollo de [AR378](ARRAY_CORROBORATE.md) y sus objeciones
conocidas. Se quiere refutar la equivalencia entre la regla retrospectiva
y un medidor por cuadros con memoria acotada. No habilita cambios de
permisos, prioridad, selección, publicación ni despacho en una casa.

## Condiciones fijadas antes del contraste

- Reconstruir AR226, AR228 y AR231 por los caminos de AR378. Conservar
  la decisión de los dos recorridos de 696 mezclas y los ocho de 1.400
  mezclas. Recalcular los tres resúmenes de señal, los dos juegos de
  instrucciones de simulación y sus cinco SHA-256 registrados en
  `array_corroborate.REPLAY` en `b088a715b0ddbe358dd2bb37619b88f18b94a287`.
  No elegir muestras por el resultado de las acciones.
- Tratar cada mezcla como un comienzo de reloj común. Sólo se mide la
  primera detección por rol. Excluir del contraste de señal los relojes
  rechazados, ninguna o varias publicaciones, ambigüedad, recuperación
  o recorte señalado. Contar estas posiciones en el denominador.
  La publicación y el ganador se toman de la simulación original.
- Medir por micrófono el nivel RMS, la probabilidad de voz y el
  cruce del detector primario cada 80 ms. Conservar precisión F32. Sin
  texto, intención ni etiqueta de vivienda en la evaluación de Rust.
  Una serie alineada termina a más tardar en W+3. El medidor recibe
  sólo el cuadro actual y mantiene el piso, la primera detección de
  cada micrófono y 19 posiciones del intervalo. No conocerá el fin
  de la publicación, el ganador o el instante W de antemano.
- Exigir máscaras nulas en todo rol fuera de su primer cruce más tres.
  En el último cuadro consultado cotejar el ganador con el protocolo
  Python. Si la onda termina antes, queda sin medida. Si sólo la
  publicación es corta, conservar el diagnóstico retrospectivo de
  elegibilidad y nunca contar esa objeción como disponible a tiempo.
  Invalidar la equivalencia ante una sola discrepancia. Repetir con
  las series en sentido contrario, sin invertir el audio, y cotejar
  las respuestas individuales.

## Hipótesis de entrega

Comparar la última marca W+3 con el cierre exclusivo original, en
múltiplos de 40 ms, y conservar el margen de cada objeción ya
corroborada. Mostrar cuántas de esas marcas se perderían si la evidencia
de los otros micrófonos, en conjunto, llegara 40, 80, 160, 320 o 640 ms
después. Incluir margen cero. Un empate de tiempo puede usarse sólo
si la entrega de evidencias se ordena antes del cierre. Informar
también el recuento estricto ante el empate. No se agrega espera real.

Además desplazar **la evidencia**, sin retocar los tiempos de detección
de la ganadora, una posición adelante o atrás en un solo rival por vez.
Son seis desalineaciones enteras de 80 ms. Al desplazar hacia adelante
se ignora el primer cuadro común original, para no inventar un cuadro
de silencio. Al desplazar hacia atrás se necesita el cuadro original
W+4 del rival, siempre que exista. Declarar la posición sin soporte
si falta ese cuadro, si se descarta un cruce al principio o si W
queda fuera de los cuadros conservados. Un corte de la historia inicial
también puede cambiar el piso de referencia. Comparar además con la
señal alineada bajo ese mismo corte de historia. Exigir exactamente los niveles y cruces de las
secuencias desplazadas. Registrar diferencias contra el recorrido sin
desplazar y en particular las objeciones nuevas al origen conocido.
No interpretar la desalineación como un cambio de la entrega real
o de la física del micrófono.

Agrupar por solicitudes y controles y dar el desglose de apagado
implícito en AR226. Conservar las diferencias de cronología por
posición. No considerar a los giros, órdenes ni desfases personas
independientes. Una objeción nueva al origen conocido o una pérdida
de objeción a los tres apagados críticos ante el desfase impide tratar
el criterio como robusto. Este ensayo de relojes discretos no cubre la
fase del VAD, varias conversaciones seguidas, la propagación de voz,
la disponibilidad real del dispositivo ni la latencia de inferencia.
