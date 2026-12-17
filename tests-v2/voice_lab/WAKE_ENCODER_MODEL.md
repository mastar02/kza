# WN8-M · Verificación temporal con el codificador Turbo congelado

Protocolo previo al ensayo del 17 de diciembre de 2026 UTC. Se pregunta
si las representaciones acústicas de Whisper Large-v3 Turbo permiten
reconocer conjuntamente una invocación directa y el sentido de una orden
completa sin decodificar texto. Una sola decisión tras la guarda de WN5-E.
El clasificador no autoriza acciones ni identifica el destino. Una red y una
representación distintas cambian juntas. El contraste no separa sus efectos.

## Entradas

Conservar los bancos, grupos, transformaciones y exclusiones de
[WN5](WAKE_COMPLETE.md). El productor verifica las 7.344 filas previstas
de ajuste y 540 de diagnóstico. Mantener incluso las ausencias en los
denominadores externos. El modelo recibe sólo las ventanas cerradas, al
menos una por partición, en dos listas de pares. Etiquetas y orden de
salida `on`, `off`, `reject`. Sin datos reales, texto, voz, perfil,
índices, anotaciones ni duraciones del archivo.

El productor suministra la matriz congelada del codificador de
[Turbo](WHISPER_TRANSFER.md), desde el inicio de la ventana hasta
`ceil(muestras / 320)` pasos, convertida de float16 a una matriz NumPy
float32 contigua C, finita, de 1 a 1.000 pasos y 1.280 canales. El resto
de las filas del codificador queda fuera del clasificador. La representación
ya puede incorporar contexto de toda la entrada de Turbo, incluso del
relleno acústico usado por el extractor. No afirmar independencia de ese
contexto ni detección causal del nombre.

Calcular en dos pasadas y float64 la media y desviación poblacional por
canal de los pasos presentes de ajuste. Guardarlas en float32 con escala
mínima 0,0001. Estandarizar y recortar a ±6 con los mismos parámetros en
todas las particiones. Completar cada lote sólo hasta su máximo temporal.
Excluir el relleno del lote antes de proyectar, tras la proyección y tras
cada bloque, de los pesos de atención y de las reducciones globales.

## Atención ordenada

1. Proyección afín por instante de 1.280 a 48 canales, LayerNorm de canales
   por instante y GELU. Dos bloques residuales de 48 canales con dilataciones
   1 y 3. En cada rama, convolución temporal centrada de ancho 5, LayerNorm
   por instante, GELU y convolución puntual. GELU tras sumar la entrada y la
   rama. Usar sesgos y normalizaciones afines con épsilon 1e-5.
2. Proyectar el mapa contextual a dos puntuaciones por instante, una por
   escala. Para cada escala formar cinco distribuciones de atención centradas
   respectivamente en las fracciones 0, 1/4, 1/2, 3/4 y 1 del intervalo
   observado. Con T pasos presentes, `s = max(1, T-1)`, centro
   `c = fracción × (T-1)` y anchura `w = 0,18 × s` para la escala amplia
   y `w = min(0,14 × s, 20)` para la estrecha. Aplicar softmax sólo en los
   instantes válidos t a estas puntuaciones

   ```text
   4 × tanh(puntuación[t] / 4) − 0,5 × ((t − c) / w)²
   ```

   Dentro de cada escala las cinco posiciones comparten la puntuación de
   contenido y la anchura. El cociente de dos distribuciones consecutivas
   favorece tiempos crecientes al avanzar el centro. Los tiempos medios
   quedan ordenados sin exigir límites de fonemas ni supervisión auxiliar.
   La rama estrecha limita la anchura a 20 pasos para retener una señal breve
   cerca del nombre o una retirada al final incluso en frases largas.
3. Concatenar diez medias ponderadas de 48 canales, primero la escala amplia,
   luego la estrecha, en orden temporal dentro de cada una. Añadir media
   y máximo globales por canal sobre los pasos válidos. Dropout 0,15 sobre
   los 576 componentes sólo en ajuste. Capa afín de 576 a 64, GELU y capa
   afín de 64 a 3. Devolver las probabilidades softmax sin aplicar decisión.
   Mantener en el evaluador externo el umbral común inclusivo de 0,99 y
   los vetos de exposiciones, inversiones, recortes y pérdidas literales.

## Ajuste y verificación

Usar el proceso CPU determinista de [WN2](wake_sequence_fit.py), dos hebras
de cálculo y una entre operaciones. Semilla 2026121708 para Torch y para
PCG64 de NumPy independiente. Permutar todo el ajuste cada época. Lotes de
32, incluido el último incompleto. Entropía cruzada media por ejemplo sin
pesos. AdamW con tasa 0,0008, betas 0,9 y 0,999, épsilon 1e-8, decaimiento
0,01 y `foreach=False`. Norma de gradiente máxima 5. Rechazar valores no
finitos. Fijar 18 épocas y conservar únicamente la última. Por época
registrar la pérdida media por ejemplo durante el ajuste y sobre el
diagnóstico en orden original sin gradiente ni dropout tras la época.
No seleccionar con el diagnóstico ni con reservas de transferencia.

`learn` devuelve el bloque de parámetros y la lista de pares de pérdidas.
`restore` devuelve primero la red en evaluación y luego el par media,
escala para `dump` y `classify`. El bloque plano de 517.588 bytes contiene
1.280 medias, 1.280 escalas y 126.837 parámetros de red en float32
little-endian, peso seguido de sesgo por capa en orden de ejecución.
Sin objetos serializados. Autenticación externa por el productor.

Exigir réplica binaria de parámetros y pérdidas. Probar con matrices
artificiales la separación por orden, el enmascarado, la equivalencia
entre ejecución sola y en lotes heterogéneos, la exclusión del diagnóstico
del ajuste, recarga exacta y rechazo de matrices y pesos inválidos. Una
prueba aprendida con matrices artificiales sólo comprueba el cálculo.
