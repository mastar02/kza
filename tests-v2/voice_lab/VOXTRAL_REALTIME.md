# VX52 · Reconocimiento con un decodificador causal en los recortes de BA15

## Protocolo del 17 de diciembre de 2026 UTC

Estado `proposed`. Medición exclusivamente sintética, posterior a
[GR5](GRANITE_CTC.md), [GB52](GRANITE_SEQ.md) y al ensayo de plantillas
del nombre. La implementación para la máquina de desarrollo debe estar
cerrada y probada antes de procesar el banco. No ajustar los parámetros,
la selección de intervalos ni el criterio de bloqueo a partir de los
resultados. En ningún caso se permite modificar la admisión de un turno,
ejecutar una acción ni activar un lector sobre conversaciones.

**Hipótesis.** Una representación causal puede reducir la pérdida de las
primeras sílabas de un apagado hablado de corrido sin introducir el
nombre en controles. Comparar el primer texto del motor con la primera
lectura neutral de Turbo sobre todas las publicaciones originales.
Los motores, recursos y frontales son diferentes. Una diferencia no
identifica cuál de ellos la produce.

## Fuente y límites del experimento

* [Modelo de Mistral y uso offline](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/8160ae27f7475eb76809dc4ac296817a05fc60e8).
  Una sola revisión `8160ae27f7475eb76809dc4ac296817a05fc60e8`.
  Exigir SHA-256 por archivo y versión de las bibliotecas.
  `model.safetensors`, configuración de modelo, de generación y de
  procesamiento y `tekken.json`. Código instalado de Transformers 5.24.1,
  sin descargar código del modelo. Usar el entorno CPU de GR5 con
  `mistral-common` 1.13.1, `tiktoken` 0.14.0 y `soxr` 1.2.0. Sin red
  durante la inferencia, sin pistas de idioma, nombres o dispositivos.
* Usar [BA15-T](ADDRESSED_READS.md) con su productor original y los
  sellos de GR5. Mismos 521 intervalos únicos, mismos PCM mono de 16 kHz
  y límites de publicación, sin texto de apoyo. Usar lote de uno,
  CPU BF16 con cuatro hilos y uno de interoperabilidad. Conservar los
  480 ms de retardo configurados. Procesar la señal de cada recorte ya
  cerrado, de acuerdo con el ejemplo oficial para Transformers. No
  confundir ese parámetro con el tiempo para responder a una persona.
  No se mide lectura simultánea al habla en este ensayo.
* Validar dimensiones, frecuencia, relleno y duración. El prefijo son
  un inicio y 38 símbolos de espera. Cada cuadro de 80 ms corresponde
  a ocho columnas de características. Hay 32 cuadros de margen izquierdo
  y 17 derecho. La generación voraz no puede superar el número de cuadros
  con ambos márgenes. Conservar el prefijo exacto, verificar los máximos
  finitos y rechazar truncamientos no explicados por un fin explícito.
  Sólo se admiten componentes ordinarios del vocabulario, los símbolos
  de espera y de comienzo de palabra, y un final único en la última
  posición si se generó. Comprobar el texto por dos caminos de decodificación
  y volver a derivarlo de los tokens durante la verificación.
* Misma secuencia de dos pasadas que GR5 en orden directo e inverso, con
  una sola carga del modelo. Un fallo del motor cuenta como lectura vacía
  y bloqueo, sin reintento. Una inconsistencia estructural invalida la
  medición. Mantener ambos resultados y sus divergencias. La primera
  pasada es la principal.
* Conservar métricas, grupos, controles y bloqueos del comparador GR5,
  con identificador del lector separado. Incluir ondas sin publicación,
  apagados literales, pérdidas de palabras de negación y cancelación,
  menciones sin destinatario y sustituciones del sentido. Registrar
  tiempo de carga, p50, p95 y p99 de CPU y de reloj por recorte y pico
  de memoria del proceso. Los sellos de salida no incluyen datos de
  la casa. Una ganancia de texto no demuestra una mejora de ejecución
  ni constituye una reserva independiente.
