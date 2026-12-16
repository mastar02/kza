# SC2 · Adaptación acústica del reconocedor español a órdenes domésticas

## Protocolo del 16 de diciembre de 2026 UTC

Se propone verificar si adaptar únicamente la salida CTC preserva más
palabras de la frase sin sugerir un nombre o una orden al decodificar.
La hipótesis se descarta para uso doméstico si aparecen nombres en
controles sin invocación, se pierden negaciones, aumenta la exposición
de un control, hay una nueva inversión de sentido o se pierde un acierto
de apagado literal en cualquiera de los dos brazos. Exigir también
menos errores de palabra y más apagados literales exactos en cada banco
frente a Turbo y al CTC original. No compensar pérdidas entre bancos.
Aun si se cumplen esas condiciones, SC2 no otorga autorización.

### Entrenamiento

Usar sólo las 2.160 señales de [VP1-D](POLARITY_CORPUS.md) en
`rc34vp1-training` con SHA-256
`6663bd5f5043ffaf050cd002e91a1471e80526ca402b6bf8fd9e244d79b7070d`.
Comprobar la receta y asociar cada ID con el texto completo, incluidas
negaciones, menciones, contradicciones y pagos. Verificar coincidencias
de señales, textos y voces con la evaluación. No usar otras voces para
ajustar. Completar a la derecha con cero al próximo cuadro entero de
80 ms cuando haga falta. Registrar la cantidad de muestras añadidas.

Partir de [SC1](SPANISH_POSTERIOR.md) con NeMo FastConformer español
INT8 de 1.025 salidas, mismo vocabulario y cálculo de características.
Sobre una copia en memoria exponer además la salida de la última
normalización de 512 canales, previa a la proyección. Comparar con la
salida original en las mismas señales y rechazar diferencias de ruta
voraz. No modificar pesos de la instalación ni crear una sesión de red.

Entrada del adaptador por paso de 80 ms, vector de 512 valores dividido
por su raíz cuadrática media con mínimo 1e-5. Sumar a los logaritmos
originales una proyección lineal 512 × 1025 y sesgo inicializados a
cero. Objetivo CTC con blanco 1024 sobre el texto de VP1-D en minúscula,
sin puntuación, con tildes, cada palabra precedida de ▁. Segmentar cada
palabra con el mínimo número de piezas, desempatar por la tupla de
índices menor. Nunca truncar un objetivo o descartar un ejemplo.
Ponderar por dos los rechazos. AdamW en CPU, tasa 0,002, decaimiento
0,01, norma de gradiente máxima 1, lotes de 24 y cuatro épocas en orden
de una permutación NumPy PCG64 de semilla 4817 por época, generador
único. Promediar la pérdida por pieza y dividir la suma ponderada por
la suma de pesos del lote. Repetir desde cero y exigir igualdad del
resultado. No usar la evaluación para seleccionar época ni escala.

### Evaluación

Mantener corte y orden de las 504 ondas de [Q17](Q17.md) y las
640 ondas de [MA1](MA1_READS.md), con todas sus entregas ordinarias y
H90. No son bancos nuevos ni validación ciega. No cruzar entregas ni
acreditar en producción una lectura de la onda completa. Separar por
banco y por brazo la onda completa, primera publicación y todos los
contactos de controles. Comparar la lectura voraz original y la adaptada
en ambos órdenes, y Turbo en las entregas que existen. Medir WER,
texto exacto, nombre inicial, sentido del verbo, apagado literal,
ausencias, inversiones, nombre inducido, exposición léxica y negaciones
omitidas. Usar las convenciones de Q17. Medir tiempos p50, p95, p99,
memoria y estabilidad. La comparación es sintética y local, sin
reproducción de audio, conexión con la casa ni llamadas a dispositivos.
No instalar el adaptador. No entrenar con audio de la vivienda.
