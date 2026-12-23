# HX904 · Qué queda del pedido al verificar una captura

Plan sintético fijado el 23 de diciembre de 2026 UTC con las primeras
capturas de [HX856](TEMPORAL_ENDPOINT.md) ya visibles. Se observaron
muchas más entregas que avisos útiles, así como tres nuevas publicaciones
en prohibiciones del piloto. Ni el aviso ni la publicación prueban una
ejecución. Todos los vetos anteriores siguen en pie. Este ensayo no valida
un cambio de producción. No consulta micrófonos, datos privados, asistentes
externos ni dispositivos.

## Cobertura

* Reabrir los dos órdenes completos de HX856 con sus sellos, recibos,
  planes, trazas y WAV originales. Confrontar los eventos sin ocultar
  sustituciones, pérdidas, cambios de orden ni duplicados. Excluir de la
  identidad sólo el tiempo de Parakeet. Un desacuerdo entre repeticiones
  invalida esta comparación emparejada.
* En cada presión de guardia comparar silencio, aviso por presupuesto y
  aviso incondicional. Los retardos instantáneo y tardío sólo pertenecen
  al análisis de sensibilidad anterior. Mantener las 1.204 ondas por
  presión, incluso las que no publican nada. Separar ajuste, controles
  difíciles y reserva. Las vueltas en sentido contrario no agregan casos.
* Para cada publicación conservar su posición, ordinal, intervalo único
  dentro del WAV, metadatos, lectura de Parakeet y huella de las muestras.
  Extraer exactamente ese intervalo de PCM mono S16LE, convertir a f32
  mediante división por 32.768 y deduplicar por bytes para inferencia.
  No rellenar, acortar ni buscar otra ventana. Distinguir ondas, lecturas
  únicas, ocurrencias y órdenes duplicadas. Conservar el denominador de los
  recortes incompatibles e informar cada motivo de exclusión.

## Lecturas locales

* WLA1 sobre CPU con cuatro hilos, int8_float32 y el adaptador WT102.
  Una carga por sentido, mismo inventario en orden directo e inverso.
  Comparar lecturas, puntajes y costo con los recibos de CP216. No mezclar
  tiempos de CUDA. Informar exposición a datos de ajuste. Es un diagnóstico
  condicionado por las entregas y por el material sintético ya visto.
* Usar Nano como verificador alternativo con su adaptador WT453, siempre
  sobre los mismos intervalos compatibles. Dividir en lotes contiguos de
  hasta 222 señales de cuadros enteros, sin duplicar la última para completar
  un lote. Dos recorridos por lote. Conservar vacíos y diferencias. Dar
  la latencia de inferencia separada de carga y espera. Comparar el costo con
  un presupuesto de 1.800 ms, con esperas de 0, 100, 300, 800, 1.500 y
  1.800 ms. Un resultado vacío o que iguala el límite no está disponible.
* El inventario de entrada y las identidades de lector, código y modelos
  preceden a cada lectura. Comprobarlos de nuevo al cerrarla. Reconstruir
  los recibos y los informes sin volver a abrir modelos. Fallar si se
  mezclan columnas de fuentes, órdenes o versiones distintas.

## Decisión simulada

Medir primero la regla literal de BA14 sobre el texto íntegro. Reproducir
en el simulador de casa las publicaciones representables con la primera
lectura WLA1 y el verificador original o Nano. Sólo se sustituye el
verificador para vías que lo usan. El banco no contiene una autorización
doméstica. Si hay que suponer relojes, conservar explícitos los supuestos
de WK366 y cuantificar el material que queda afuera. Un resultado
condicionado al clip no representa una conversación completa.

Comparar aciertos al primer intento, rechazos, consultas, acciones falsas,
múltiples y dirigidas a otro destino, con foco en apagados, F02,
prohibiciones, cancelaciones y controles sin nombre. Separar altas entre
ausentes, cambios de clip, pérdidas y competidores. No atribuir el origen
de un clip por tipo o confianza. Las pérdidas, sustituciones, duplicados,
acciones incorrectas o nuevos controles publicados mantienen el veto
aunque aumente la cantidad de pedidos recuperados. Tampoco se levanta
ningún veto de un ensayo anterior si estas cuentas mejoran.
