# VD54 · Otra síntesis para separar pronunciación y reconocimiento

## Diseño previo a la primera generación del 20 de diciembre de 2026 UTC

En FJ2-R las síntesis de «apagá» de varios perfiles anteriores se
confundieron con otras palabras. No sabemos cuánto contribuyeron el
sintetizador y la detección. Se agrega otra fuente de voz, sin ajustar
la pronunciación a los lectores de Nexa.

Se usa [Qwen3-TTS 1.7B VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/tree/5ecdb67327fd37bb2e042aab12ff7391903235d3)
en español con la biblioteca [qwen-tts 0.1.1](https://pypi.org/project/qwen-tts/0.1.1/).
El modelo y el tokenizador de voz sólo se abren desde el depósito local
después de verificar sus SHA-256. Todo el trabajo se hace en CPU con
cuatro hilos y uno de interoperabilidad. Sin referencia de voz, muestras
de usuarios, perfiles de personas ni modelos remotos.

1. El piloto técnico comprueba carga, longitud, fin, nivel, rango,
   repetición y coste en tres textos ajenos a las pruebas de actuación.
   Se permite ajustar aquí los límites de generación y el uso de CPU.
   No se cambia la puntuación de los pedidos para mejorar su resultado.
2. Fijar antes del ensayo el inventario de frases, descripciones vocales
   ficticias, semillas, particiones y perturbaciones. Incluir pedidos
   directos, otros destinatarios, pagos, fragmentos, negaciones,
   autocorrecciones y preguntas. Mantener una parte separada por voz
   y formulación cuando se compare una adaptación.
3. Producir una sola muestra por combinación y conservar todos los fallos.
   Una reproducción con idéntica semilla sirve para evaluar estabilidad.
   Si da un resultado diferente no se elige el que entienda mejor Nexa.
   Registrar el audio nativo verificado y cada variante sintética con su
   huella, intervalo y nivel. Prohibido filtrar los WAV por transcripción.
4. Separar la lectura con límites conocidos de la detección causal y la
   ejecución simulada. Comparar lectores en los mismos intervalos, con
   nombre, verbo, destino, WER y pérdidas de negación o cancelación.
   Mantener los rechazos, fallos y posibles duplicados en los recuentos.
   No combinar esta población con FJ2-R, BA15 ni observaciones de la casa.

Las instrucciones de estilo describen un acento deseado. No acreditan
que el modelo lo haya producido. Los perfiles de síntesis no son
hablantes humanos ni réplicas de una misma voz física. No hay acceso
a Home Assistant ni habilitación para publicar o ejecutar pedidos.
