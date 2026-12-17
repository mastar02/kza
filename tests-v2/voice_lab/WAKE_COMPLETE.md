# WN5 · Verificación conjunta del nombre y del sentido al final de la frase

**Propuesta experimental, 17 de diciembre de 2026 UTC.** Se congela
antes del primer ajuste. Sólo PCM sintético de los inventarios firmados.
No hay suscripciones en directo, permisos domésticos, identificadores
de hablantes ni adaptaciones a las visitas. Ningún resultado permite
publicar una orden, seleccionar el dispositivo o activar el detector.

## Hipótesis y población

Una ventana temprana puede contener «Nexa» y omitir qué le piden o si
retiran el pedido. Se pregunta si una sola decisión tras la guarda de
silencio conserva más apagados que el reconocimiento abreviado al inicio,
sin confundirlos con relatos, otras personas, citas o retractaciones.
El reloj de la detección temprana y el del verificador son distintos.
Consignar la demora de esperar el final aunque se descarte el prototipo.

- Reproducir las 2.160 señales originales de WLA2 y las 1.080 de WN2
  con `wake_sequence_fit.bank`, en ese orden. Sólo los papeles `on`
  y `off` tienen su sentido como etiqueta. Los otros siete son rechazos.
  Conservar fuera del ajuste los grupos enteros 0, 7, 14, 21, 28 y 35.
  Por cada uno de los 2.916 originales restantes, añadir inmediatamente
  una perturbación WN4-A, con el índice global del original y sin cambiar
  ninguna constante. Ninguna perturbación del diagnóstico.
- Anexar las 1.728 señales WN5-X de la segunda versión, en su orden
  congelado. Reservar los grupos enteros 1, 9 y 17. Las dos variantes
  afirmativas de cada sentido son positivas y los ocho contrastes por
  celda se rechazan. Las parejas cerca y lejos ya aportan dos mezclas,
  sin otra transformación. No volver a sintetizar ante un rechazo de VAD.
- Exigir 7.344 entradas previstas de ajuste y 540 de diagnóstico.
  Comparar las huellas de los bytes originales, del redondeo al cuadro y
  de la entrada con cola contra las de todas las otras filas. Prohibir
  además una ventana idéntica que cruce la partición. Los recortes
  idénticos dentro de una partición se informan, no se descartan.
  El diagnóstico comparte voces, marcos y parte del vocabulario con el
  ajuste. No representa voces nuevas.

## Ajuste y repetición

[WN5-E](WAKE_COMPLETE_WINDOW.md) toma el primer cruce, cierra una sola
vez y se abstiene si vuelve el habla durante la guarda. En ajuste y
diagnóstico aplicar `fit=True`. Registrar incluso la ausencia de cruce,
los plazos vencidos y los fallos de guarda. Entrenar sólo con ventanas
cerradas. Aplicar LM1 únicamente a la copia entregada por WN5-E en pasos
de 20 ms y 24 bandas. El modelo no recibe datos del generador, índices
de voz, VAD, horas, etiquetas externas ni longitud del archivo.

[WN5-M](WAKE_COMPLETE_MODEL.md) define la red temporal, el enmascarado
y las 18 épocas. Sin selección de época, barrido de semillas ni ajuste
de umbral. Repetir la serie completa en dos procesos CPU de dos hilos
y exigir igualdad de pesos en formato f32le, de historia y de todos
los diagnósticos reconstruidos. Comprobar el inventario inicial y
final, modelos locales, versiones e identidad de código. El mismo
umbral 0,99 inclusivo para ambos sentidos deja los demás casos como
abstenciones. Contar una abstención en un pedido positivo como pérdida.
Informar los rechazos no observados por separado de los clasificados.

## Prueba de transferencia

Sólo tras comprobar ambas réplicas de ajuste, enfrentar tres brazos
a BA15 y WN4-V2 completos. WN5 solo, WN5 con el clasificador original
de WN4 y WN5 con el de datos aumentados. Las dos puertas exigen además
su propia puntuación de nombre de al menos 0,99 en el primer instante
f+15, sin aplazarlo ni repetirlo. Usar las dos réplicas certificadas de
WN4 y su misma escala, sin reentrenar. Ningún brazo recorta la onda en
función de anotaciones. Sólo el evaluador conoce el nombre escrito, el
destino, los intervalos de referencia y las exposiciones de otras rutas.

Procesar todas las ondas primero en orden de banco y después en orden
inverso. WN5-E se ejecuta con `fit=False`, sin añadir cola. Exigir
igualdad del primer cruce respecto de WN4 y de la traza nativa de BA15.
Evitar cualquier solapamiento de PCM con los bancos de origen. Fijar
cada probabilidad y su ausencia, los motivos, las coberturas del inicio
y el final y el SHA-256 de las observaciones en orden canónico. Registrar
memoria y p50, p95, p99 de cómputo aparte de la demora de escuchar la frase.
No confundir un acierto de polaridad con un cambio de estado.

Vetar un brazo si admite una instrucción ausente, negada, retirada,
de otra tarea o dirigida a otro asistente, si invierte un sentido o si
propone actuar con un recorte incompleto. Descartarlo también si no
aporta aciertos completos en los dos bancos y en pedidos antes perdidos
sin cruce ordinario de BA15, o si hay discrepancias en la repetición.
Una misma señal no se puede rescatar en intentos posteriores. Ambos
bancos fueron usados en otras investigaciones. Ninguno constituye la
validación externa de una decisión de producción.
