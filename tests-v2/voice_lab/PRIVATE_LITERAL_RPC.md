# WN10-D · Comparación local por el socket de revisión

Protocolo experimental del 17 de diciembre de 2026, previo a la corrida.
Sólo usa las 2.567 ventanas sintéticas de [WN10](PRIVATE_LITERAL.md). Mide
el coste y la conservación de la respuesta al pedir una medición adicional.
No aporta autorización, validación ciega, precisión de la casa ni decisiones
sobre dispositivos.

## Selección y orden fijos

Reconstruir las dos pasadas de WN10-R del productor
`a23ac79c337de88a79fa7767fc93b3fd87e87140` con los SHA externos del
índice y de cada recibo, la procedencia congelada, el entorno numérico y
el cotejo de masas y votos de ambas réplicas. No modificar el productor.
Seleccionar por banco, ordinal y cantidad de muestras. El selector no
recibe votaciones, texto, picos, aciertos ni tiempos de inferencia.

Tomar 28 ventanas distintas. Dentro de cada grupo ordenar por longitud
ascendente y desempatar por ordinal de la fuente. El cuantil k/d usa el
índice entero inferior de (n − 1) × k/d, desde cero.

- En BA15 tomar la más corta y la más larga de cada una de las cuatro
  fórmulas literales de referencia. Corresponden a los pedidos de índices
  0, 4, 6 y 7 según WN9.
- En WN4-V tomar la más corta y la más larga de los pedidos de apagado
  de la luz y del escritorio por separado.
- En cada uno de esos bancos tomar una ventana de cada control de
  negación, cancelación, cita, nombre parecido y nombre omitido. Usar
  el primer cuartil en BA15 y el tercero en WN4-V. Informar cuántas
  abstenciones efectivas había, sin cambiar la selección para buscarlas.
- Sumar seis ventanas de FJ1 en los cuantiles 0/5 a 5/5, incluidos los
  extremos. Si falta una posición, detener la prueba.

Ordenar los seleccionados por SHA-256 de la codificación canónica de
`["wn10-d", banco, ordinal]` de hybrid_run. En un solo proceso y socket
privado ejecutar primero A y B sobre la primera ventana para medir el
arranque. Dejar este par separado. Luego medir los 28 pares alternando
AB y BA desde AB. No repetir un fallo ni excluirlo del denominador.
Identificar la primera carga efectiva del modelo opcional aunque ocurra
después del par inicial.

## Comparación y descarte

A y B pasan los mismos bytes F32LE sin modificar a REVIEW local en
castellano, haz 1, sin pistas ni GPU. Ambos piden el replay de base y
sus dos velocidades. Sólo B pide la comparación literal. Usar Large v3
INT8 CPU, OWW y P12 locales y el lector de caracteres WN10. Mantener los
18 s del RPC, los 2 s compartidos de replay, 100 ms de margen y 900 ms
máximos para la evaluación adicional. Cronometrar por separado el RPC,
el replay del servidor y el evaluador, distinguiendo entrega y cómputo.
El coste de pared incluye planificación y carga de modelos. La caché
del sistema operativo puede estar caliente.

Exigir para paridad dos respuestas a tiempo, con texto no vacío idéntico,
modelo y tres indicadores numéricos idénticos válidos, picos y cuadros
idénticos y completos para los tres replay, ausencia en A y par explícito
en B con receta, tamaño y clasificación exactos de la referencia. Una
abstención exige dos ceros presentes. La latencia del modelo se compara
como coste. Medir ausencias, respuestas inválidas y discrepancias
incluidos controles, plazos y resultados tardíos. Mostrar diferencia
pareada B menos A, percentiles de costes y cobertura por banco, orden
y clase de referencia. Sin paridad completa no se declara equivalencia.

Sólo se conservan la procedencia técnica, códigos cerrados, tiempos e
indicadores de igualdad o disponibilidad. Sin texto, huellas de texto,
picos, etiquetas por ventana, PCM ni rutas de usuario. La verificación
con el SHA externo vuelve a autenticar las entradas y reconstruye las
métricas sin abrir un socket ni ejecutar un modelo. Las comparaciones
en memoria sólo se pueden auditar con otra corrida independiente.
