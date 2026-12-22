# CP289 · Coste y estabilidad del relleno acústico de Whisper

## Pregunta y antecedentes del 22 de diciembre de 2026 UTC

La primera pasada de RW286 con WLA1 dio 3,56 s de mediana y 3,60 s de
p95 en 22 recortes sintéticos de hasta cuatro segundos, en CPU con cuatro
hilos. La primera lectura desde carga sumó 7,10 s. Las sondas opcionales
de revisión comparten dos segundos, con otras tareas dentro de ese plazo.
¿Se puede ahorrar trabajo al codificar sólo parte del silencio de relleno?

Prueba de posibilidad, anterior a este protocolo. CTranslate2 4.9.1 en
CPU, dos hilos, WLA1 local, 128 bandas de valor constante −1,5, sin texto.
Con 3.000 columnas el codificador tardó 6.233 y 5.974 ms. Con 500, 800,
600 y 1.500 tardó 538, 866, 723 y 1.675 ms. Las salidas tuvieron 1.280
componentes y la mitad de pasos. Una pasada, aparte del retorno a 3.000,
sin información sobre precisión. Huella de la salida de `rc289pre1`
`9244c96fe51a4afb3f48a84ea8ea53ba076a42a3cc5b070ce3151d18f70da47c`.

## Comparación fijada antes de leer con menos relleno

- Mantener el inventario, el orden de lectura, los pesos locales, el
  decodificador, la política de idioma y las opciones del trabajador de
  RW286 (`847c53d1`). Son los mismos 22 recortes sintéticos de LP200 de
  5.120 a 64.000 muestras que entran en la ventana de revisión, sin
  seleccionar a partir de los aciertos. Ninguna grabación de la casa.
- Ejecutar cada columna en un proceso nuevo, sin GPU ni descarga. Repetir
  en sentido inverso. Para Turbo, WLA1 y WLA2, comparar los 3.000 pasos de
  referencia de RW286 con 500, 800 y 1.500. CPU de cuatro hilos, un solo
  trabajador, `int8_float32`. No escoger longitud según el resultado.
- Acortar únicamente el extremo derecho **después** de calcular las
  características completas. Exigir una sola llamada y que la región
  descartada esté dentro del relleno y sea idéntica al silencio final en
  todas sus columnas. No cambiar el PCM, el filtrado, los límites de
  segmentación, las marcas temporales ni la generación. Una dimensión
  incompatible o lectura incompleta impide aceptar la columna.
- Comparar por clave las lecturas directas e inversas y sus referencias.
  Registrar por separado diferencias de texto exacto, métricas de
  confianza y ausencia de voz. Separar la carga, la primera lectura,
  las restantes, el p50, p95, p99, máximo, CPU y pico de memoria.
  Conservar la verificación sin inferencia. No usar la repetición como
  otra observación independiente.
- Descartar como sustituto transparente toda variante que cambie un
  texto o un valor de confianza. Tampoco avanza como opción de coste si
  hay deriva interna, p95 caliente de 1,5 s o más, o una lectura mayor
  de 1,9 s en cualquiera de los sentidos. Registrar por separado si los
  textos se conservan, incluso cuando cambien las puntuaciones. Si hay
  cambios, medir consecuencias lingüísticas en un estudio posterior.
  No sumar la velocidad ganada al permiso de uso de voz.
- Esta medición no incluye colas, transporte, cancelación de un trabajo
  nativo ni el resto de las sondas. Tampoco demuestra que el modelo
  reconozca la frase correcta. No permite usar otra geometría en vivo,
  ampliar una ventana de consentimiento ni controlar dispositivos.
