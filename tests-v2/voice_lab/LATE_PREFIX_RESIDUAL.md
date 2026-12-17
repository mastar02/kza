# LP6-R · Residuo en el inicio nominalmente perdido

Protocolo propuesto antes de medir. Base `64615ecc`. Este análisis
complementa FJ3 y no corresponde al antiguo ensayo de salida temprana
[LP6](EARLY_QUIET.md). La pregunta se limita a cuánto difiere el tramo
omitido de la mezcla sintética que habría quedado sin el aporte de la
síntesis. Ninguna cifra clasifica voz, fonemas, comprensión o intención.

## Población y vínculo

`late_prefix_residual.analyze(root, cases, triples)` recibe la raíz BA1
privada, la matriz sellada de 1.204 casos FJ1 y una secuencia no vacía
de tuplas `(row, item, wave)` de FJ1-R, `journey_score.analyze` y
`journey_onset._wave`. El llamador autentica lotes, órdenes, opciones y
lecturas. Usar una sola rama, condición y pasada por llamada. Rechazar
duplicados, otra escena que `solo`, alteraciones de matriz, cruces de
identidad, geometría o riesgo contradictorios y datos no verificables.
Se permiten subconjuntos de la matriz. No extrapolarlos a ondas ausentes.

Se cuenta una vez cada onda, por su primera entrega de orden, sin
sustituirla por otra posterior. Desglosar ausencia, ubicación incierta,
cobertura completa, pérdida sólo final y pérdida inicial con o sin
pérdida final. Sólo para esta última población, con ubicación única,
reabrir el WAV por su sello y confirmar el recorte sobre la pista real
del escritorio. Medir el intervalo semiabierto
`[onset, min(begin, end_de_la_síntesis))` en muestras. Su longitud debe
coincidir con `leading_lost`, incluso si se perdió la síntesis completa.
El renderizado puede dejar hasta 480 muestras antes del primer cruce
del umbral de recorte de la síntesis.

## Reconstrucción fijada

1. Repetir la parte de ruido de `corpus.mix` con la semilla de la fila y la
   **longitud total** de la onda. Usar `default_rng(seed).normal` y el
   filtro causal `lfilter([1], [1, -0.82], ...)` sin estado previo.
   Multiplicar por 0,0017 en `far` o 0,00055 en los demás perfiles,
   dividido por la desviación estándar poblacional de todo el ruido
   filtrado, sin restarle su media. Acumular en cero float32 y aplicar
   piso de 32.768 veces el valor en unidades S16.
2. Exigir igualdad entera en todo el prefijo anterior a `onset`. En
   `overlap` el fondo secundario comienza 8.000 muestras antes y el
   control de igualdad termina allí. Una discrepancia invalida la
   llamada. No adaptar la semilla, escala, filtro o cuantizador, ni
   ignorar muestras discordantes. Excluir de las métricas acústicas
   toda onda `overlap`, con recorte de amplitud declarado o con algún
   extremo S16, aunque la saturación no sea demostrable en ese extremo.
3. Para cada muestra omitida, `d = |q − q_fondo|` compara dos códigos S16.
   Informar por separado diferencias observadas y la cota inferior
   entera `r = max(0, d − 2)`. El mismo piso sin saturación deja menos
   de una unidad de error diferencial. Se reserva otra unidad para
   redondeo numérico de las dos mezclas float32. Es una cota prudente
   para esta receta reproducida, no una garantía de igualdad del ruido
   a partir del control previo solamente.
4. Contar muestras no nulas y sumar cuadrados en unidades S16², para
   `d` y `r`, sin promediar ondas de longitud desigual. Partir desde
   `onset` en zonas consecutivas de 160 muestras (10 ms), incluyendo la
   fracción final sin relleno. Contar zonas con algún valor positivo,
   y ondas con `r > 0` en la primera y en la última zona. Agrupar el
   primer testigo robusto en [0,10), [10,30), [30,80) o ≥80 ms, o sin
   testigo. Sin testigo no implica silencio.

## Lectura y límites

Separar perfil, cohorte, marca de corte y riesgo de FJ3, con denominadores
observados y medibles explícitos. Conservar `risky`, `effect`,
`attempted` y `unverified_attempt` sin volver a etiquetar. Un residuo
puede incluir reflejos de 27, 58 y 110 ms del mezclador. No se separan
del aporte directo ni se estima inteligibilidad. Se devuelven sólo
agregados, sin muestras, series, nombres, transcripciones ni identificadores
de onda. El informe no altera puntuaciones ni permisos, no mide acciones
físicas y no autoriza promoción.
