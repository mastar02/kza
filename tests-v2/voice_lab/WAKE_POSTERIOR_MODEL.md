# WN6-M · Orden de emisiones CTC y tiempo de la frase observada

Protocolo previo al ajuste. Se pregunta si una representación de caracteres
ya entrenada conserva mejor el nombre y el sentido al cambiar de voz que las
bandas acústicas de [WN5-M](WAKE_COMPLETE_MODEL.md). Su salida es diagnóstica.
No concede permiso para actuar ni equivale a una detección anticipada del nombre.

## Entradas y contraste

Mantener la población, las particiones, la ventana cerrada, las dos réplicas
y los vetos de [WN5](WAKE_COMPLETE.md). El productor comprueba las 7.344
filas previstas de ajuste y las 540 de diagnóstico, incluidas las ventanas
ausentes, y suministra al modelo sólo las utilizables. Mantener el límite
técnico de la interfaz de 8.856 y 540 pares respectivamente. Cada lista debe
tener al menos un par. No seleccionar con las reservas de transferencia.
La comparación incluye pérdidas por abstención, confusiones de sentido y
aceptaciones indebidas por separado. El umbral externo común para ambos
sentidos sigue en 0,99 inclusivo. Ningún cambio de umbral o de etiqueta.

Por ventana, una matriz NumPy float32 contigua en orden C con 1 a 512
instantes y 41 probabilidades del modelo `char` de [nombre inicial](initial_ctc.py).
Exigir valores finitos en [0, 1] y suma por instante a distancia máxima de
0,00002 de uno, acumulada en float64. El blanco ocupa la columna cero.
Las únicas etiquetas son `on`, `off`, `reject`, en ese orden. Sin vocabulario,
texto reconocido, índices de voz o de destino, duración del archivo, marcas
de síntesis ni ejemplos reales.

## Tiempo y orden

Preservar todos los instantes, incluso blancos. No decodificar ni eliminar
pasos según un umbral. Para las probabilidades por instante y columna
`p[t,k]`, tomar cero antes del inicio y calcular

```text
q[t] = clip(sum(k=1..40, p[t,k] * (1 - p[t-1,k])), 0, 1)
u[t] = sum(j<t, q[j])
v[t] = sum(j>t, q[j])
```

Con caminos independientes por instante, q es la probabilidad de iniciar
una emisión tras colapsar repeticiones CTC. u y v son recuentos esperados.
Su interpolación sirve para ordenar indicios, sin afirmar una alineación
exacta. En particular, una repetición tras un blanco vuelve a contar.

1. Transformar cada probabilidad con `sqrt(p + 1e-6) - 0,001` y anexar q.
   Proyección afín de 42 a 32 canales por instante y GELU. Conservar este
   mapa local para el prefijo. Desde ese mapa aplicar tres bloques residuales
   de 32 canales con dilataciones 1, 3 y 7. Cada rama usa convolución centrada
   de ancho 5, LayerNorm por instante con parámetros afines y épsilon 1e-5,
   GELU y convolución puntual. Aplicar GELU a la suma de entrada y rama.
   Enmascarar antes de transformar, después de proyectar y tras cada bloque.
   El relleno derecho por lote no genera emisiones, contexto ni estadísticos.
2. Para la posición ordinal r y el reloj z tomar como peso en el instante t
   `q[t] * max(0, 1 - abs(z[t] - r))`. Sumar el mapa ponderado y dividir por
   el máximo de uno y la suma de pesos s. El centro temporal se calcula
   ponderando el índice del instante y dividiendo por `max(s, 1e-6)`.
   Anexar como canal 33 el intervalo frente al centro anterior en la misma
   rama. Usar `log1p(max(0, intervalo)) / log(513)` multiplicado por
   `min(s,1)` de ambas posiciones. En la primera posición vale cero.
   Así se conserva una separación larga entre indicios sin borrar blancos.
3. Tres proyecciones afines independientes a 32 canales, cada una con GELU
   sobre su salida y con posiciones concatenadas en orden cronológico.
   Prefijo en el mapa local con u de 0 a 5. Sentido en el mapa contextual
   con u de 3 a 15. Final en el mapa contextual con v de 7 a 0 para cubrir
   una posible retractación incluso tras una frase larga. Las ramas tienen
   supervisión conjunta y carecen de etiquetas auxiliares de nombre o verbo.
4. Concatenar en ese orden las tres salidas, la media temporal y el máximo
   temporal del mapa contextual sobre todos los pasos presentes. Capa afín
   de 160 a 64, GELU y capa afín de 64 a 3. Informar softmax. Este resumen
   puede perder orden detallado en el centro de una frase muy larga.
   Las probabilidades del modelo de caracteres ya pueden usar todo el audio.

## Ajuste y verificación

Usar el proceso CPU determinista de [WN2](wake_sequence_fit.py) con dos
hebras de cálculo y una entre operaciones. Semilla 2026121706 para Torch
y para PCG64 independiente de NumPy. Permutar todas las filas de ajuste
en cada una de 18 épocas, lotes de 64 con el último parcial, sin copias
ni pesos adicionales. Entropía cruzada media y AdamW con tasa 0,001,
betas 0,9 y 0,999, épsilon 1e-8, decaimiento 0,01, `foreach=False` y norma
máxima de gradiente 5. Rechazar valores no finitos. Evaluar el diagnóstico
en su orden original sin gradiente tras cada época. Registrar las pérdidas
medias por ejemplo de ajuste y diagnóstico. Conservar sólo la última época.

Interfaz de WN5-M con `restore` en orden red, parámetros. Los parámetros de
normalización son una tupla vacía. No ajustar estadísticas de probabilidades.
El paquete plano de 237.196 bytes lleva 59.299 valores float32 little-endian,
peso y sesgo por capa en orden de ejecución, sin objetos serializados.
El productor autentica los bytes. Verificar recarga exacta, equivalencia de
lotes con longitudes distintas frente a secuencias solas, invariancia al
relleno, conservación del orden y las pausas y reproducción de entrenamiento
en CPU. Cambiar sólo el diagnóstico debe conservar pesos y pérdidas de ajuste.
