# FA1 · Lectura acústica de veinte prefijos rivales

**Propuesto el 16 de diciembre de 2026 UTC.** Enlace con el protocolo
de puntuación de `342ff0ed`. En la grabación de prueba original no siempre
queda el verbo en el texto de Turbo. Queremos saber si pedirle que puntúe
explícitamente secuencias alternativas retiene evidencia del comienzo.
Es una prueba con audio sintético exclusivamente. No es una ruta de
transcripción, una prueba de destinatario ni evidencia que autorice una acción.

El banco [OFF_CONTRAST](OFF_CONTRAST.md) ya se utilizó. Se congela el
manifiesto `250839f564e748241f0655209e1288554f8635b686b966a776091eaee0147a36`
y la tabla neutral `eb8dbe1881517b84129be6c7b25796cf989b7a3a89e969e9e6dbb166a31e39ba`.
Comparar las 960 posiciones con orden de grilla intacto. Hay 940 archivos
distintos por contenido. Evaluar una sola vez cada uno y reutilizar
exactamente el resultado para su gemelo. Nada en la inferencia recibe
nombre de archivo, índice, voz, perfil, referencia, rótulo o resultado previo.

## Lista y cómputo anteriores a la prueba

Usar CTranslate2, Whisper Turbo multilingüe en CUDA FP16, idioma español,
tarea de transcripción y un único codificador por señal mono S16LE a
16 kHz. Rellenar el espectrograma a 3.000 cuadros. Entregar a `align`
sólo la duración útil en cuadros de 10 ms y grupos fijos de cuatro
secuencias con la misma representación codificada. Una prueba de interfaz
con un seno sintético de 3 s dio ligeras variaciones de las probabilidades
de tokens comunes entre tamaños 1, 2 y 4. Mantener tamaño, orden y
agrupamiento. Exigir coincidencia exacta al repetir la primera señal.
El prefijo de cada cadena incluye un espacio ASCII inicial y la
puntuación impresa. Sin token de fin ni palabras después del fragmento.

| Índice | Cadena sin el espacio inicial |
| ---: | --- |
| 0 | Nexa, apaga |
| 1 | Nexa, apagá |
| 2 | Nexa, apágame |
| 3 | Nexa, apagar |
| 4 | Nexa, paga |
| 5 | Nexa, pagá |
| 6 | Nexa, págame |
| 7 | Nexa, a pagar |
| 8 | Nexa, para |
| 9 | Nexa, apagada |
| 10 | Nexa, no apagues |
| 11 | Nexa, no la apagues |
| 12 | Nexa, prende |
| 13 | Nexa, enciende |
| 14 | Nexa, la luz |
| 15 | Nexa, a parar |
| 16 | Nexa, papá |
| 17 | Nexa, aprende |
| 18 | Alexa, apaga |
| 19 | Nexa, ella dijo |

Sumar los logaritmos naturales de las probabilidades condicionadas de todos
los tokens de texto, con piso 1e-30 para un cero numérico de FP16. No
corregir la longitud ni calibrar sobre la reserva. Sólo 0–2 corresponden
a la hipótesis de apagado imperativo. El infinitivo cuenta entre los rivales.
La normalización entre veinte candidatos no mide una probabilidad de
orden en una casa. Favorece cadenas cortas, y algunas secuencias pueden
estar contenidas en otras. No mide un final de frase. Incluso una coincidencia
perfecta en una frase recortada puede omitir una negación anterior o una
cancelación posterior. Contrastar los recuentos por pareja y por voz.
Un error en cualquier huella, asociación, longitud, probabilidad o
repetición invalida el experimento. Medir coste desde la extracción del
espectrograma hasta el cálculo de los veinte resultados, sin contar la
lectura del WAV o la carga del modelo. Registrar la carga por separado.
