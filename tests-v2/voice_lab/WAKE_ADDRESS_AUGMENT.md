# WN4-A · Perturbación acústica del ajuste sintético

Estado propuesto el 17 de diciembre de 2026 UTC. Receta fijada antes de
generar las perturbaciones. Se contrasta si añadir una copia perturbada
de cada ejemplo de ajuste ayuda al detector de invocación directa a
tolerar cambios de nivel, coloración, reflexiones y ruido. No se elige
la copia por su predicción. El ensayo no concede permisos ni mide
acciones, y no reproduce un micrófono ni una sala concretos.

## Población y reloj

El llamador autentica los dos bancos y las alineaciones de
[WN3](WAKE_DENSE.md) y mantiene el orden global de [WN2](WAKE_SEQUENCE_CTC.md).
Enumera de 0 a 3.239 **antes** de separar los grupos. Sólo las 2.916
filas de ajuste reciben, además del original, una única copia fija.
Excluir los grupos 0, 7, 14, 21, 28 y 35, las 324 ondas de diagnóstico
y cualquier otra evaluación. Nada se vuelve a sortear por época.

La función pura recibe exclusivamente los bytes originales mono S16LE
a 16 kHz y el entero global. Exigir de 12.800 a 112.000 muestras inclusive
(límites de polarity_corpus), pares de bytes completos e índice válido
sin aceptar booleanos. Rechazar si la RMS sin componente continua de la
entrada es menor de 8 unidades S16. Un fallo detiene el ensayo, sin
sustituciones ni eliminación selectiva. Devolver sólo bytes S16LE, con
la longitud original exacta. Conservar alineaciones y etiquetas. No
añadir ni cortar muestras del camino directo ni mover el origen. El
relleno derecho que precise el frente de WN3 se hace **después**.

## Receta cerrada por fila

Usar NumPy del ajuste y un generador local Generator(PCG64([2026121704,
index])). Todos los intervalos de sorteo son uniformes enteros inclusivos,
con integers(inferior, superior + 1) y tipo predeterminado. Para cada
coeficiente con signo, sortear primero la magnitud y luego un bit, 0
negativo y 1 positivo. Usar float64 en unidades S16 y este orden.

1. Ganancia en dB entre −12 y 3. Coeficiente de micrófono a con signo,
   magnitud de 4 a 20 centésimas. Para las muestras x calcular
   y[t] = (1−a) x[t] + a x[t−1], con historia anterior nula.
2. Sortear retardo d1 de 80 a 320 muestras y coeficiente c1 con signo
   de 8 a 22 centésimas, luego d2 de 400 a 960 y c2 con signo de 4 a
   12 centésimas. Calcular z[t] = y[t] + c1 y[t−d1] + c2 y[t−d2].
   Reflejar siempre y, sin realimentación, sin envolver y sin prolongar
   el final. La llegada directa conserva el mayor coeficiente.
3. Sortear SNR de 12 a 28 dB. Generar N enteros uniformes de −32.768
   a 32.767 en un solo vector int32. Filtrar en float64 con FIR causal
   [16, 12, 9, 7, 5, 4, 3, 2, 1], historia nula y salida hasta N.
   Restar la media del ruido filtrado para obtener r. Sea D la desviación
   poblacional (RMS sin continua). Calcular
   m = (z + r × (D(z) / D(r) × 10^(−SNR/20))) × 10^(ganancia/20).
   El SNR mide ruido añadido frente a la señal filtrada completa, que
   incluye el fondo original. Estas medidas globales se usan sólo al
   fabricar la copia de ajuste. El clasificador mantiene su frente causal.
4. Si max(abs(m)) excede 31.129, multiplicar toda la mezcla por
   31.129 / max(abs(m)). No elevar picos menores. Redondear con rint
   (empates al par) y convertir a S16LE. Rechazar energías no utilizables,
   resultados no finitos, constantes o fuera de ±31.129.

## Comprobación previa al uso

* Verificar con impulsos sintéticos la llegada directa, los dos reflejos
  y el corte final. Contrastar con una implementación de referencia y
  comprobar longitud, extremos, entradas nulas o inválidas y alineación
  cuando N no es múltiplo de 1.280.
* En señal sintética de margen amplio, comprobar el SNR añadido a
  ±0,05 dB tras cuantizar y autocorrelación del ruido a un paso entre
  0,70 y 0,80. Verificar la cota de pico en señales a plena escala.
* Exigir bytes idénticos al repetir por índice en otro orden y en procesos
  nuevos con la misma versión de NumPy, sin estado aleatorio compartido.
  Procesar una sola fila por llamada, sin caché de ondas ni escritura,
  con menos de 200 MiB temporales al tamaño máximo.

Una prueba unitaria favorable sólo valida la transformación. El efecto
sobre detecciones y errores exige el contraste separado del detector.
