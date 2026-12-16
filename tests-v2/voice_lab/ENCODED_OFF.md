# WE1 · Distinguir el apagado en la señal de entrada de Turbo

## Prerregistro del extractor, 16 de diciembre de 2026 UTC

Prueba de diagnóstico sin permisos domésticos. La pregunta es si la
representación previa a la decodificación de Whisper conserva una señal
de apagado que se pierde al leer la frase. El texto de referencia no
participa en la extracción. Se evalúan también referencias al nombre
ambientales, pagos, preguntas, negaciones, correcciones y citas.

Se fijan las 960 ondas sintéticas de [OFF](OFF_CONTRAST.md) y las
primeras hipótesis de Turbo ya calculadas sobre ellas. La comparación
no elige el mejor recorte. Un gemelo del que se retiró el contexto
hablado es indistinguible de una orden y se conserva como control
explícito. La grilla ya se usó en estudios anteriores. Solo se mantiene
la separación de voces y complementos. No se abre la reserva ciega.

Se usa Faster Whisper con large-v3-turbo local, CUDA 0, FP16, dos hilos
para el anfitrión y una sola entrada por inferencia. Se acepta únicamente
el banco sellado. Se reconstruye la señal a 16 kHz, sin modificar pausas
o niveles, y se aplica la misma extracción mel de 128 bandas que en FA1.
El motor recibe la matriz completa de 3.000 posiciones. Se toman solo
los primeros n estados de 1.280 componentes del encoder, con n igual a
la duración del audio en bloques de 20 ms. No se usa una anotación del
inicio, alineación al verbo, decodificador, lista de palabras ni idioma.
Los estados reciben contexto de todo el intervalo y del relleno del motor.
Es un ensayo tras el recorte, sin valor como detector causal por sí mismo.

Por onda se calculan media y desvío poblacional por componente sobre n,
y tres medias en orden temporal con cortes enteros en n/3 y 2n/3.
Las estadísticas se calculan en float64 y se convierten a float32 al final.
Los 6.400 valores entran al contraste independiente WE1-S. No ajustar el
modelo de transcripción ni persistir los estados, el lector o los pesos.
No usar archivos de voz real, procesos de servicio, textos privados ni red.

Ejecutar dos veces en procesos nuevos, la segunda en orden inverso, y
exigir que las características reordenadas y el informe de clasificación
sean idénticos. Rechazar diferencias en los controles de procedencia,
forma, peso, PCM, duplicados, orden y finitud. Registrar versión, GPU
muestreada, RSS, tiempo de cálculo y relación entre tiempo y duración,
excluyendo calentamiento con ceros. Las lecturas de GPU de este ensayo
son instantáneas del dispositivo compartido, sin atribuir consumo total
a una inferencia. Ninguna métrica permite completar una palabra, presumir
la intención ni enviar una acción.
