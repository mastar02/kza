# AC8 · Tiempo y reflexión en recortes publicados

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Se cierra antes de
producir estas dos señales. Las voces sintéticas y bancos son conocidos.
Es una comparación pareada de desarrollo, sin reserva nueva ni acceso a la
casa. Los tres brazos se informan por separado. No hay elección por texto.

## Pregunta y datos

El cambio de velocidad de [RATE](RATE_VIEWS.md) también cambió el tono.
[OF10](FOLLOWUP_STRETCH.md) necesitó las duraciones del sintetizador.
Aquí se prueba si expandir el tiempo del recorte observado buscando
periodos parecidos, sin bajar toda la escala de frecuencias, ayuda a
reconocer el apagado. En otro brazo se prueba si restar parte de las
reflexiones tardías reduce las sustituciones. Las dos transformaciones
usan exclusivamente la onda. Ninguna ve la referencia, posición de
palabras, habitación, brazo de captura ni transcripciones.

Usar el lector sellado de [AC5](ACTIVITY_READS.md) sobre KS2, LQ1 y MA1.
Exigir 2.119 entradas de SC2 y los 975 índices publicados en su orden,
164, 213 y 598 por banco, con 1.366 ocurrencias. Se incluyen primarias y
secundarias, completas y parciales. El inventario de AC5 exige f32 mono
de 16 kHz, múltiplo de 1.280, entre 29 y 74 cuadros por recorte publicado,
representable en S16. Sin audio real, red, adaptación, modelos nuevos,
reutilización entre ejemplos ni efectos domésticos.

## Tres señales prefijadas

1. `neutral`. Copia exacta del PCM nativo sin tocar sus extremos.
2. `expand`. Una expansión WSOLA de 9/8. Trabajar en enteros S16. Ventana
   320, salto de salida 160. Copiar la primera y terminar anclando el
   último bloque a la última ventana de entrada. Para cada inicio de
   salida interior y, el centro de búsqueda es redondear 8y/9 al entero
   más cercano. Ensayar ±80, ordenando primero por menor distancia al
   centro y después por menor índice. Sólo inicios estrictamente crecientes
   con salto ≤320, dejando al menos una posición y como máximo 320 por
   salto restante hasta el ancla final. Comparar los últimos 160 enteros
   del bloque anterior con los primeros 160 del candidato por coseno sin
   centrar. Elegir el mayor coseno positivo, desempatando como arriba.
   Comparar cuadrados de productos escalares entre energías por aritmética
   entera exacta. Sin coincidencia positiva tomar el primero admisible.
   Mezclar la superposición con pesos (160−j) y (j+1) para j de 0 a 159,
   dividir por 161 y redondear al entero más cercano. El tramo posterior
   se copia. No se saltan huecos completos entre ventanas. La búsqueda
   puede repetir fonemas o distorsionarlos. No garantiza conservar el tono.
3. `late`. Restar predicción lineal ponderada de largo plazo en un canal
   (WPE). F64, relleno nulo de 512 muestras en cada extremo, ventanas
   sin(pi*(n+0,5)/512) de 512 y salto 128. FFT real sin normalizar,
   índices 0 a 256. Para cada frecuencia, usar los ocho coeficientes
   de entrada con retardos de 4 a 11 saltos, de 32 a 88 ms. Conservar
   los primeros once cuadros. Dos iteraciones. La potencia inicial es el
   cuadrado del módulo de la entrada. En cada ajuste, usar potencia de la
   estimación anterior promediada en tres cuadros centrados, replicando
   el borde. Pesos recíprocos con piso máx(1e−8, 0,01 × potencia media
   original de esa frecuencia). Ajustar degradación sobre el espectro
   original mediante mínimos cuadrados complejos ponderados, con carga
   diagonal 0,001 × traza real de la matriz normal / 8 + 1e−8.
   En cada iteración la estimación es el original menos la predicción,
   sin realimentar el residuo como regresor. Tras la segunda, FFT real
   inversa, misma ventana y suma normalizada por la suma de cuadrados.
   Quitar el relleno y mantener la longitud. Cuantizar a S16 con
   redondeo al par más cercano y saturación contada. No normalizar
   la amplitud. La operación es fuera de línea, sin hipótesis de que
   la reverberación física de la casa siga ese modelo.

En todos los brazos entregar un nuevo buffer inmutable f32 de múltiplos
de 1/32.768 sin cero negativo. Conservar la huella del resultado y la
cantidad de muestras limitadas. Rechazar cualquier valor no finito.
Pruebas de bordes, identidad de anclas, coseno con empates y silencio,
determinismo, señal periódica, impulsos y una estimación de referencia
por una vía numérica distinta antes del uso de GPU.

## Lectura y controles

Repetir Turbo de FA1 celda `000` en GPU 0 sin indicaciones y sin VAD
interno. No volver a correr wake ni el endpoint. Rotar el orden de los
tres perfiles con el ordinal del índice único. Invertir la lista completa
en la segunda mitad. Exigir que los dos órdenes coincidan exactamente en
texto por brazo y que cada neutral coincida con su texto previo sellado.
Invalidar la medición si falla un requisito. Respetar el mismo presupuesto
de GPU de FA1 y exclusión de otras mediciones en GPU 0. Medir tiempo de
transformación y de inferencia por brazo y pasada, p50, p95, p99 por
rango superior y máximos, CPU del proceso, RSS y muestreo de GPU.

Desglosar por banco, brazo de captura y cobertura el número de recortes,
palabras y errores (WER con reglas de TD1), textos exactos, nombre inicial,
sentido opuesto, pérdida de negación, exposiciones y controles que se
vuelven órdenes literales. Diferenciar cantidades de ondas y publicaciones.
Las parciales se comparan contra la frase completa por separado. Informar
ganancias y pérdidas por recorte sobre el mismo índice, además del neto.

Criterio principal por transformación en `cur` sobre apagados literales
completos por banco. Exigir al menos una lectura exacta recuperada en
cada banco y ninguna pérdida. En todos los brazos y bancos una pérdida
de texto exacto o nombre de un pedido, un control expuesto nuevo, una
negación adicional perdida, un sentido opuesto nuevo o un control
convertido en apagado literal impiden seguir con esa transformación.
No compensar un error con otro acierto, ni ignorar una regresión en
las parciales. Informar ambos resultados aunque fallen. Sólo una mejora
que pase estos filtros justificaría la simulación funcional posterior.
El informe no habilita ninguna promoción automática ni cambio en vivo.
