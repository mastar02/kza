# VT3 · Tiempo de entrega con las cuatro salas capturando

## Protocolo del 17 de diciembre de 2026 UTC

El contraste de [VT2](VERIFIER_BURSTS.md) saturaba un permiso compartido
con cuatro trabajos juntos. La configuración instalada al diseñar VT3
usa el banco de ritmos únicamente en escritorio. Las otras salas usan
la ruta primaria. Al acelerar el verificador es posible que la espera de
silencio o el arbitraje absorban la ganancia que se midió en aislamiento.

Mantener los 129 casos de [VT1](VERIFIER_CPU.md) con una sola publicación
adicional de escritorio en el registro de SF-W2. Recuperar las ondas
completas de MA1, sin recortar ni añadir silencio al final. Hay 16.399
cuadros, 1.311,92 segundos nominales por pasada. Esta selección ya fue
detectada previamente y no representa la población de pedidos. Incluye
órdenes y controles. No mide cuántas activaciones faltan en la casa.

En los otros tres canales generar cada vez sendos fondos digitales
variables e independientes, sin voz. Usar Xorshift32, desplazamientos
13, 17 y 5, con estado inicial a partir de la posición canónica de la onda
y del índice de sala. Usar el residuo módulo 97 menos 48, en unidades S16
y convertir a FP32. Ambas direcciones deben recibir las mismas muestras.
No se intenta imitar una habitación, la acústica entre salas, un dispositivo
USB o una distribución real de ruido de fondo.

Cada caso utiliza cuatro capturas locales simuladas con señal a 16 kHz,
el mismo árbitro normal y un verificador. Ejercitar los modelos reales
de Silero, OpenWakeWord principal a 0,40 y las dos velocidades adicionales
en escritorio. No habilitar diagnóstico privado, revisión, propuestas de
laboratorio, respuesta ni reproducción. Reiniciar el estado de las salas
entre casos. Reutilizar los pesos en el proceso. Mantener separado el
primer caso en los datos originales, sin descartarlo por calentamiento.

## Comparación

* Usar la misma biblioteca ORT, activos y binario nativo con soporte de
  laboratorio para todas las pasadas. Verificar inventarios y SHA-256
  antes y después de cada ejecución. Proceso nuevo por celda, un hilo de
  codificador con la configuración ordinaria, dos y cuatro con la variante
  de VT1. En orden directo probar uno, dos y cuatro. Al invertir probar
  cuatro, dos y uno. Sin fijar afinidad. No permitir una segunda ejecución
  de captura del laboratorio sobre el mismo equipo al mismo tiempo.
* Reloj común para las cuatro salas. El primer cuadro vence a los 80 ms,
  el segundo a los 160 ms y así sucesivamente. No desplazar el origen
  tras un retraso. Medir inserción respecto del vencimiento por cuadro y
  duración de la inferencia del nombre sin VAD. Verificar el final del
  procesamiento. Drenar las entregas sin fabricar más muestras ni provocar
  una recuperación al agotar el plazo de dos segundos de captura.
* Registrar las decisiones, entregas y tiempos por onda, en la sesión
  sintética. Medir desde el final **nominal** del último cuadro incluido
  en el recorte hasta recibir la publicación en el consumidor. Incluye
  posibles silencios esperados después del recorte, planificación y
  arbitraje. No corresponde al tiempo desde la última palabra ni incluye
  la respuesta de la casa.
* Para cada sentido emparejar con un hilo sólo entregas únicas que
  conservan tipo, sala, intervalo y lectura de la referencia. Exigir las
  129, ninguna pérdida o duplicación, ningún cambio de detección o
  selección, ninguna activación de las otras salas ni recuperación.
  Distinguir los cuatro casos de pérdida anterior. Informar aunque falte
  un par. No suplir los tiempos ausentes con valores favorables.
* Por variante exigir al menos 15 % de reducción en ambos p95, el del
  trabajador y el de la entrega, sin aumentar el p99 de entrega. Usar
  rango más cercano. Rechazar una demora de inserción o una inferencia
  de nombre superior a 80 ms o una contradicción de los relojes.
  Separar CPU de proceso, tiempo real y máximo residente. Contar
  interferencias de otros trabajos, sin atribuirles una causa por
  coincidencia. No modificar automáticamente un servicio.
