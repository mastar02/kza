# WT102 · Transferencia al lector de órdenes de Nexa

## Pregunta y alcance

Protocolo previo a las lecturas. Determinar si las dos adaptaciones congeladas
[WLA1](WHISPER_TRANSFER.md) y [WLA2](WHISPER_CONTRAST_FIT.md) conservan
beneficios con el decodificador de órdenes de Nexa y cortes causales.
Se ensayan exclusivamente ondas sintéticas autorizadas por los recibos FT97.
Quedan excluidos el tráfico de voz real y cualquier canal de ejecución.
La respuesta de una función de transcripción no prueba fin de la secuencia,
obediencia de la casa ni presencia de una persona.

## Diseño fijo

- Usar el manifiesto FT97 completo y conservar una posición por caso y perfil.
  BA1 mantiene sus 1204 posiciones y particiones, VD54 sus 240 posiciones
  (incluidas las cuatro ausencias) tras verificar sus réplicas. VD86 tiene
  1536 posiciones previstas. Conservar los fallos de generación y publicación.
  Reproducir el inventario y sus solapamientos con el entrenamiento.
  Los resultados son exploratorios y las repeticiones no añaden casos.
- En una posición, comparar el primer recorte publicado de referencia con
  el primer intervalo de cada receta causal de Silero registrada en FT97.
  La corta usa 3, 6 y 2 tramas de inicio, silencio y cola. La larga usa
  6, 14 y 4. Cada trama dura 80 ms. Conservar intervalos abiertos, parciales
  e incluso ajenos al tramo principal. Nunca elegir a posteriori el que
  contiene más palabras. No cambiar muestras, rellenar ni ajustar el nivel.
- Ordenar por primera aparición de cada SHA-256 de muestras f32le del banco.
  Hacer una sola lectura por clave en cada recorrido y brazo. Primero
  `base`, `wla1`, `wla2` con las claves en orden directo. Después invertir
  ambos órdenes. Reiniciar el proceso entre brazos. Registrar cada recibo
  antes de iniciar el siguiente. Una interrupción invalida toda la lectura
  parcial del brazo. No mezclar recibos de commits o exportaciones distintas.
- Comprobar los 16 tensores FP16 contra el modelo local y recomponer cada
  actualización FP32 con el producto y escala fijados. Redondear una vez
  al peso FP16 final. La base de CTranslate2 no se escribe. En las copias
  sólo esos intervalos pueden cambiar. Sellar y verificar los archivos
  completos. La aritmética difiere de las pruebas con ganchos BF16.
- Usar el trabajador Python de Nexa y Faster Whisper locales, CUDA 0 de
  desarrollo en exclusiva, FP16, un trabajador, dos hilos, español, haz 5,
  temperatura cero, marcas de tiempo ordinarias, sin pista léxica, sin
  condicionamiento previo y sin segundo VAD en la lectura. Versión y
  argumentos efectivos fijados por FA1 y DT1-A. Sin acceso a red o GPU 1.
- Registrar tiempo del trabajador, reloj exterior y CPU del proceso para
  cada clave. La carga del modelo va aparte. Tomar muestras de memoria
  libre, temperatura y ocupación antes y después de cargar y al cerrar
  cada bloque de hasta 32 lecturas. Aplicar los límites de FA1. Medir
  percentiles y factor de tiempo real sobre ondas únicas. Incluir la
  primera llamada. El muestreo no mide máximos instantáneos ni latencia
  de extremo a extremo.

## Comparación y criterios

Reconstruir las posiciones por huella. Proyectar todas las respuestas,
incluida la cadena vacía, dos veces mediante el doble inerte FT58-I2.
Exigir recibos iguales. Nunca invocar una integración doméstica.

Comparar cada adaptación con la base a igual corte y cada cambio de corte
con el publicado a igual lector. Mostrar por separado los dos órdenes,
sus desacuerdos y el paso de acierto a pérdida o viceversa. La medida
principal en pedidos es la propuesta con nombre, intención y valores
correctos sobre tramo completo. Sólo BA1 permite acreditar sala. Informar
también texto exacto, WER (todas, disponibles y no vacías), reconocimiento
inicial del nombre y apagado literal. Revisar por separado controles,
órdenes a otro asistente, pérdida de prohibiciones y propuestas que
requieren veto. Una variación favorable de un indicador no compensa
una nueva propuesta peligrosa. Un resultado que dependa del orden o
del banco requiere otra validación. Este experimento no habilita promoción.

## Reproducción en la cuenta de desarrollo

Ejecutar desde el mismo checkout limpio todos los módulos y verificar
cada recibo con `--verify SHA256`. Usar directorio privado 0700 ajeno a Git,
archivos 0600, volcado de memoria deshabilitado, `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=1` y entorno de modelos desconectado
antes de importar los módulos. En adquisición, reservar el laboratorio
y CUDA 0 con los bloqueos de la cuenta. En verificación, ocultar CUDA.

```text
ct2_export ROOT
ct2_run ROOT SUITE BASELINE EXPORT ORDER ARM
ct2_report ROOT BINARY SUITE BASELINE EXPORT BASE_F WLA1_F WLA2_F WLA2_R WLA1_R BASE_R
```

Los recibos se obtienen por orden de ejecución. El verificador de adquisición
debe poder comprobar la procedencia y la forma de cada lectura sin repetir
la inferencia. La comparación vuelve a comprobar el exportador, los seis
recibos y el doble de interpretación. Conservar la evidencia y los modelos
fuera del checkout. Sólo publicar el código y conclusiones agregadas.
