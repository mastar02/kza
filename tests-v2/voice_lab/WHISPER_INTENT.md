# WIC1 · Reconocimiento del sentido de conmutación en una secuencia de Turbo

## Protocolo del 17 de diciembre de 2026 UTC

[VP1](POLARITY_PROBE.md) reducía el codificador de Turbo a promedios
temporales y una dispersión global. [WE1](ENCODED_OFF.md) exploraba otra
partición de momentos estadísticos. [VP3](TEMPORAL_POLARITY.md) medía
distancias temporales sobre cepstrales. La hipótesis en WIC1 es que el
orden local y la atención sobre varios instantes conservan información
necesaria para distinguir apagado, encendido y distractores.

No es una comprobación independiente de Turbo. Se recibe una secuencia
completa después del recorte. No se mide detección en vivo y no se puede
determinar una habitación, un permiso ni la identidad de quien habla.
Los resultados jamás se devuelven al asistente.

### Separación y controles

Reutilizar **únicamente** el banco sintético autenticado de
[WLA1](WHISPER_TRANSFER.md). Mismo productor del codificador congelado
`2df188835c3eef0feef76fe73687351d8d1d3c78` y sello externo
`b5d5af7bec1f1d1b185cf7f7f7788ede5fedf9e4c36f3176da6e5f7d2d32bc68`.
Probar de nuevo la ausencia de audio idéntico entre las particiones, los
metadatos, las referencias y todas las formas y huellas de los estados.
No reutilizar el adaptador, las predicciones o los pesos del decodificador
de WLA1. Tampoco usar etiquetas de control como datos de entrada.

El ajuste contiene 2.160 ejemplos, 720 de cada clase. Conservar el orden
de [VP1-D](POLARITY_CORPUS.md) por clave. La prueba tiene 1.144 ondas y
2.119 señales con sus publicaciones. Contabilizar KS2, LQ1 y MA1 por
separado. Hay voces compartidas en LQ1 y los resultados anteriores de
estos bancos ya son conocidos. Nunca abrir la reserva ciega, leer una
captura real, escribir nuevos audios o invocar una casa.

### Configuración única

* Conservar de cada matriz FP16 los primeros ⌈⌊muestras / 160⌋ / 2⌉
  pasos de 20 ms. Copiar a FP32, sin silencios de relleno de los 30 s
  de Whisper. No se usan alineaciones de texto, origen o duración real de
  la voz para distinguir la porción hablada.
* Normalización por paso sin parámetros, proyección 1280 a 96 con GELU
  y convolución de ancho tres, relleno simétrico, GELU y conexión residual.
  Excluir el relleno del lote tanto en la convolución como en la atención.
  Cuatro proyecciones escalares independientes con normalización softmax
  sobre los pasos. Concatenar las cuatro medias ponderadas y la media
  uniforme. Dropout 0,1 en el vector final y salida lineal de tres
  componentes en orden apagado, encendido y abstención.
* PyTorch 2.11 CPU sin red, dos hilos y un hilo entre operaciones.
  Determinismo activado. Semilla 20261217 para inicialización, orden y
  dropout. Ocho épocas sin parada por resultados. Lote 24. AdamW con
  paso 0,002 y decaimiento 0,01. Entropía cruzada con pesos 1, 1 y 2.
  Recortar en 1 la norma de gradientes. Guardar pérdidas, huellas del
  orden, del modelo inicial y del final. Dos entrenamientos desde cero.
  Exigir igualdad binaria de los estados finales y de la trayectoria.
* Puntuar de a una señal directa y otra vez en orden inverso, un modelo
  por sentido. Exigir igualdad exacta de los tres valores previos al
  softmax de cada señal. Medir sólo la inferencia de la cabeza en ns.
  Indicar tiempo total, pico de memoria y uso de CPU por separado. La
  evaluación de coste no incluye volver a calcular los estados de Turbo.

### Mediciones y motivos de descarte

Una primera regla elige el máximo único si corresponde a encendido o
apagado. Otra requiere además una probabilidad normalizada de al menos
0,95. No interpretarla como confianza calibrada. En los recortes comparar
con la lectura neutral de Turbo, que debe empezar por Nexa, sin marcas
de riesgo y con sentido único según SC2. Medir el acuerdo literal entre
esa regla y la estricta como posible veto.

Separar órdenes de conmutación, apagados locales, fórmula literal, otros
pedidos y controles. Medir acierto de sentido, abstención, inversión y
propuestas indebidas sobre onda, primera entrega ordinaria o H90,
integridad de esa primera entrega y riesgo de cualquier entrega. Nunca
rescatar una primera frase parcial con otra posterior.

Bloquean las inversiones, las propuestas en controles, otros pedidos o
entregas parciales, y cualquier pérdida individual de aciertos de Turbo.
En cada banco y condición exigir además mayor acierto en apagados locales
de primera entrega completa. Para el acuerdo como veto, exigir conservar
cada acierto y reducir exposiciones en controles, otros pedidos o cortes
parciales. Una etiqueta correcta jamás acredita ejecución, destino ni
nombre correcto. Conservar todas las regresiones aunque suba el promedio.
