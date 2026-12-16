# BA3-R · Qué conserva la verificación fonética en los aportes de P12

Protocolo propuesto el 16 de diciembre de 2026 en UTC sobre `79ec300a`.
Medición condicional sobre señales sintéticas individuales, sin conexión a
dispositivos. El detector de la casa y sus permisos quedan intactos.

## Pregunta y fuentes fijas

Los 60 controles adicionales de [BA2](BRIDGE_FRONT.md) comenzaban con
el nombre. No eran casos sin invocación. Eso puede explicar por qué
pedir evidencia acústica más fuerte también eliminó aciertos. El rechazo
del ensayo sigue en vigor. Hay que distinguir el reconocimiento de un
nombre de la autorización de una orden. Esta prueba estima el costo de
una comprobación fonética previa a la transcripción del aporte, manteniendo
el criterio estricto anterior. Los controles fonéticos difíciles sobre
señales íntegras se miden por separado. No se los mezcla con estos cortes.

1. Acreditar los 1.204 WAV de BA1, manifiestos, inferencias, entregas y
   sombras mediante el contrato BA2, SHA-256 de su informe
   `b2c618944aebe6f08cb38b2b29d7e8e35ec74a2a71a5770998ff7997dd7b1e08`.
   Solo son elegibles los 117 aportes con intervalo intacto que no tenían
   una publicación habitual. Los 312 recortes ordinarios quedan intactos.
2. Usar la misma casa simulada y los mismos textos congelados. Volver a
   pasar ambos brazos por el cerebro de `79ec300a04517c19872ccee475714b6b4d0c21df`.
   Para la vía habitual se usan los comprobantes de `rc41repair1`, SHA-256
   de `output.pins` igual a
   `348bd1a9d77be276283a86e35f9b109b51f92d0babb056c19d2cf97b675ae4ac`.
   Para la vía subordinada se reserva `rc41sub1`. Verificar cada una de
   las tres propuestas por separado, misma concurrencia de cuatro.
   Rechazar cambios en lecturas, decisiones o resultados de la vía
   habitual. La antigüedad, latencia de captura e inferencias originales
   siguen siendo históricas.
3. Para cada recorte extra, usar el PCM en S16 desde el WAV con las
   posiciones nativas `[start, end)`. No completar con ceros ni recortar
   por etiquetas. No usar textos para elegir un intervalo. Ejecutar la
   [prueba IPA](CTC_CROPS.md) con su modelo fijado, dos hilos de CPU y
   la regla congelada de `rc24c-ipa`, umbral 0,025, hueco de ocho y margen
   de 0,25. No entrenar ni ajustar. La masa base sin competidores, con
   umbral 0,025, se muestra únicamente como control del método.
4. Ejecutar dos pasadas en orden normal e inverso con instancias nuevas
   del reconocedor. Comparar todas las decisiones y guardar por separado
   diferencias de evidencia, tiempo de pared, CPU y memoria. Calentamiento
   con el primer recorte en ambas pasadas, sin incluirlo como observación
   adicional en latencia. El informe solo contiene identificadores y
   cifras sintéticas, sin texto, ondas, parámetros de voz ni enlaces a
   dispositivos. Verificar las entradas al inicio y al final.

## Decisión prevista

En cada banco y para cada propuesta, contrastar la proyección completa
con la proyección en la que solo se conservan los aportes que verifican
el nombre. Contar aciertos con denominador completo, apagados de luz local,
lecturas retenidas, consultas al modelo, respuestas y efectos en controles,
pérdidas de planes confirmados, duplicados y envíos no acreditados.
Exigir que las dos pasadas sean reproducibles, que no se pierda ningún
aporte correcto, una ganancia frente a la vía ordinaria en cada banco de
pedidos y ninguna exposición nueva de controles frente a esa vía. Separar
la hipótesis de exposición por el motivo del control. Nunca usar esta
prueba aislada como autorización para publicar ni ejecutar una orden.
El costo del reconocimiento adicional no se suma al reloj histórico del
turno. Haría falta medir de nuevo los plazos en una integración real.
