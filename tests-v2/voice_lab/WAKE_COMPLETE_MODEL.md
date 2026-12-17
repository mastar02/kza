# WN5-M · Clasificar una frase ya terminada

Protocolo previo al ajuste. Hipótesis experimental en señales sintéticas.
La frase completa podría conservar evidencia de negación, retractación y
destinatario que falta en una ventana inicial. Una mayor tasa de aciertos
con más confusiones de dirección o más aceptaciones indebidas no demuestra
una mejora segura. Comparar esos errores por separado en las mismas ondas.
Esta salida carece de autoridad para aceptar una invocación, cambiar permisos
o solicitar acciones. No mide latencia de detección temprana.

## Ejemplos y separación

Recibir dos listas ya separadas por el productor, de 1 a 8.856 pares para
ajuste y de 1 a 540 para diagnóstico. Cada par contiene una matriz NumPy
float32 finita de 24 bandas con 4 a 424 pasos presentes en múltiplos de
cuatro y una etiqueta literal. El orden de las tres salidas es `on`,
`off`, `reject`. Cada fila del inventario cuenta una vez por época, en
su clase original, sin sobremuestreo adicional. La partición por grupos
y la independencia de las reservas externas corresponden al productor.
Esta interfaz no recibe identificadores, textos, índices ni tiempos de
síntesis. No accede a reservas externas o audios reales.

Usar la estandarización de [WN2](wake_sequence_model.py) sobre todos los
pasos presentes del ajuste, sin relleno. Media y desviación poblacional
por banda en float64, escala mínima 0,000001, parámetros float32 y recorte
a ±6. Aplicar los mismos parámetros al diagnóstico y a la inferencia.
Completar por derecha hasta el máximo del lote con ceros estandarizados.
La longitud original alimenta exclusivamente las máscaras y reducciones.

## Clasificador

1. Mantener de [WN4](wake_address_model.py) la convolución inicial centrada
   de ancho 7, 24 entradas y 64 salidas. Usar LayerNorm sobre 64 canales
   en cada instante, con parámetros afines y épsilon 0,00001, y GELU.
2. Aplicar seis bloques residuales de 64 canales. Cada rama contiene una
   convolución centrada de ancho 5 con dilatación respectiva 1, 2, 4, 8,
   16 y 32, LayerNorm por instante, GELU y convolución puntual. Aplicar
   GELU tras sumar la rama y su entrada. Convoluciones con sesgo. Poner
   a cero las posiciones ausentes antes de la primera convolución, tras
   la etapa inicial y tras cada bloque. Nunca normalizar sobre el tiempo.
3. Concatenar en orden la media y el máximo por canal de los pasos presentes
   y luego la media y el máximo de los primeros 76 pasos presentes o todos
   si son menos. El relleno no entra en la suma, el denominador ni el
   máximo. La segunda pareja usa el mismo mapa de la frase completa y puede
   contener contexto posterior. Una capa afín de 256 a 3 produce los logits.
   Informar las tres probabilidades softmax, sin umbral ni selección aquí.

## Ajuste y comprobación

Usar el proceso CPU determinista de [WN2](wake_sequence_fit.py), dos hebras
de cálculo y una entre operaciones. Semilla 2026121705 para los parámetros
iniciales de Torch y para un generador NumPy PCG64 independiente que permuta
todo el ajuste cada época. Lotes de 64 en ese orden, incluido el último
incompleto. Entropía cruzada media sin pesos, AdamW con tasa 0,001,
betas 0,9 y 0,999, épsilon 1e-8, decaimiento 0,01 y `foreach=False`.
Recortar la norma global del gradiente a 5 antes de cada paso y rechazar
valores no finitos. Fijar 18 épocas. Registrar por época las pérdidas
medias por ejemplo durante el ajuste y, sin gradiente y en orden original,
sobre el diagnóstico al finalizar la época. Conservar exclusivamente el
último estado. El diagnóstico jamás elige parámetros o época.

`learn(torch, train, held, *, progress=None)` devuelve bytes y una lista
de pares de pérdidas. Si existe, invocar `progress(epoch, train_ce, held_ce)`
a partir de la época 1. `restore(torch, raw)` devuelve primero la red en
evaluación y luego los parámetros de estandarización. `classify(torch, net,
params, x)` devuelve una tupla de tres float. El bloque plano de 643.020
bytes contiene 24 centros, 24 escalas y 160.707 parámetros de red en
float32 little-endian. Orden de ejecución, peso seguido del sesgo en cada
capa. Sin objetos serializados. El productor debe autenticarlo externamente.

Exigir reproducción binaria de pesos y pérdidas en réplicas equivalentes.
Variar sólo el diagnóstico debe conservar pesos y pérdidas de ajuste.
Comprobar recarga exacta, invariancia ante cambios del relleno, equivalencia
numérica entre ondas solas y en lotes de distintas longitudes, gradientes
nulos en el relleno y rechazo de entradas y paquetes inválidos. Estas
pruebas sintéticas verifican el cálculo, sin acreditar calidad en la casa.
