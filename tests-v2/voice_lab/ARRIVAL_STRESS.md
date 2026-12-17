# PR8-B · Límites de llegada, polaridad y relojes

**Propuesto sólo para laboratorio sobre `8549f3d8`.** Contraste nuevo
motivado por la revisión del código de [PR8-A](ARRAY_ARRIVAL.md). Mantener
intactos su protocolo, mezcla, estimador y resultados. No leer su banco,
sus informes, capturas de personas, archivos de audio ni datos de la casa.
Se generan aquí señales matemáticas sin contenido lingüístico. Ninguna
cifra permite conceder autoridad ni sustituir el árbitro.

## Estimación ciega

Comparar el `arrival_estimate.estimate` del árbol de partida con una sola
alternativa. Ambos reciben cuatro vectores F32 mono a 16 kHz sin etiquetas.
El segundo conserva el sentido canónico numérico de cada pareja, la FFT
y la banda del primero. Exigir los mismos seis retardos antes del veto.
El intervalo de búsqueda incluye −800 y 800. Sus extremos se rechazan.
Mantener la comparación de máximos positivos locales, el rival fuera de
±8, las seis parejas, los triángulos y el margen de 64 sin recalibrar.

El único cambio es un veto por pareja previamente aceptada. En el periodo
completo de la correlación inversa, si algún pico positivo con distancia
circular a cero mayor de 800 iguala o supera al elegido, anular la pareja.
Anularla también si la magnitud del mínimo negativo global supera al
positivo elegido. Registrar ambos motivos, sin convertir un mínimo en
retardo válido. La alternativa sólo puede quitar evidencia. El desacuerdo
en una pareja, procedencia del ganador o decisión antes del veto invalida
la medición.

## Muestra fija de 140 escenas

Usar el orden de roles 0, 1, 2 y 3. Cada escena con origen conocido tiene
como origen físico el rol 0. El orden de entrada cambia después de mezclar.
En las señales cortas usar 4.096 muestras, un impulso en 512 más cada
retardo y amplitudes 0,25 / 1 / 0,125 / 0,75.

* **12 bordes.** Retardos (0, 64, 799, d), con d de 795 a 805 inclusive
  y 1.280. Registrar el error del par 0–3 incluso si el origen final es
  correcto. Las permutaciones invierten también el signo de ese par.
* **32 polaridades.** Retardos (0, 112, 272, 432). Invertir sucesivamente
  los 16 subconjuntos de canales, primero sin eco y luego con réplica una
  muestra después, de amplitud relativa rol/256 y mismo signo. Distinguir
  inversión común de canales con polaridades opuestas.
* **6 controles.** Silencio, cuatro ruidos independientes PCG64 semilla
  71 con enteros de −8.192 a 8.192 divididos por 32.768, un canal 3 mudo
  con los retardos de polaridad, y (0, m, 272, 432) con m en 0, 63, 64.
  Silencio y ruido independiente carecen de origen y de primera llegada.
* **90 relojes.** Dos fuentes artificiales con (periodo, semilla) (113,17)
  y (149,29), cada una con desplazamiento inicial q de −192, −128, −64,
  0, 64, 96, 112, 128 o 192 muestras y pendiente p de −1.000, −100, 0,
  100 o 1.000 ppm. Es una exploración de sensibilidad, sin estimar el
  desfase ni las derivas físicas de ningún USB.

En relojes generar 30.001 muestras de fuente, t de 0 a 30.000. Sumar
`96 × (t módulo periodo) − 48 × (periodo − 1)` a ruido entero uniforme
PCG64 de −3.072 a 3.072 inclusive. Silenciar [9000,10600) y [19500,21100).
Usar 32.768 muestras por canal. La posición de la señal directa es
`1024 + D[r] + t`, D = (0,112,272,432), más `q + p × t / 1000000` sólo
para r = 0. Invertir linealmente ese reloj, interpolar entre enteros de
la fuente con extensión por ceros y dividir por 32.768. Reutilizar sólo
las constantes de ganancia (0,55 / 1,95 / 1,10 / 1) y escala (1 / 0,47 /
0,27 / 0,15) del contraste directo de PR8-A. En F32 aplicar ganancia ×
(escala × señal + ruido). Tras generar la fuente, usar el mismo PCG64 para
signos independientes de amplitud 0,002 por rol y muestra. Todos los
sorteos usan enteros i64 y se repiten con la misma semilla por condición.

## Métricas, límites y verificación

Ejecutar todas las 24 permutaciones por escena en orden lexicográfico.
Alternar A/B y B/A según la paridad de índice de escena más índice de
permutación, ambos desde cero. Al deshacer la permutación, exigir identidad
de ganador, motivo, seis retardos con signo, residuo y motivos de veto.
Contar una sola vez cada escena. Medir el coste de pared en ns de cada
estimación completa con reloj monotónico, fuera de mezcla y comparación.
Resumir mediana, p95 por rango superior, máximo y total. Los tiempos son
observaciones de este proceso, sin extrapolar a una sala en servicio.

Distinguir acierto del origen físico, primera llegada teórica inicial y
final. Para las dos últimas usar el mínimo único del camino directo en
los extremos de la fuente, antes de interpolar. Informar aciertos, errores,
abstenciones, indicaciones sin etiqueta y cambios de líder. Registrar también
los votos con un par fuera del intervalo abierto, inversión parcial,
silencio, ruido independiente, canal mudo, empate o margen insuficiente en
los controles. Son diagnósticos de soporte distintos de un error de sala.
Separar desplazamiento fijo de deriva y registrar los casos emparejados.
Un solo error de origen, voto sin soporte o pérdida de cobertura impide
recomendar esta regla. Un acierto de llegada con reloj común no certifica
proximidad física.

Sellar el protocolo, versión, estimadores, plan, entorno e identidades de
las señales. Conservar sólo parámetros sintéticos, huellas y resultados.
La verificación exige el SHA-256 externo, regenera todos los canales y
decisiones y valida los tiempos originales sin volver a cronometrar.
Desde un checkout limpio, con salida absoluta nueva externa a Git.

```sh
P=tests-v2/voice_lab/arrival_stress.py
python -B "$P" "$L/rc50pr8b.json" --preflight
SHA=$(python -B "$P" "$L/rc50pr8b.json")
python -B "$P" "$L/rc50pr8b.json" --verify "$SHA"
```
