# Ensayo preregistrado de contraste acústico para Nexa

**Estado experimental.** Hipótesis fijada antes de generar voces o medir la
candidata. Una cabeza de 12 pasos entrenada con pares fonéticamente cercanos
puede reducir las activaciones espurias de P12 sin sacrificar detección.
El ensayo solo usa síntesis y evalúa una señal acústica. Ningún resultado
concede permiso doméstico ni cambia el detector instalado.

## Protocolo fijado

1. Usar exclusivamente las tres voces Piper de ajuste con pesos y
   configuraciones verificados. Generar textos de entrenamiento propios con
   nombres rivales aislados, pares que comparten la misma continuación y
   frases ambientales. Cambiar puntuación, ritmo, distancia, ruido y ecos.
   Incluir menciones de Nexa precedidas de otras palabras. Un inicio con
   Nexa sigue contando como nombre incluso si aparece una negación después.
2. Extraer las representaciones OWW por bloques causales de 80 ms. Reiniciar
   solapamiento e historial en cada síntesis. El único contrato de la cabeza
   será una ventana de 12 × 96 y un puntaje escalar. Conservar P12 intacto
   para la comparación, sin usar sus puntajes ni pesos para entrenar.
3. Ajustar por separado tres modelos, cada uno con dos hablantes. Excluir
   al tercero de todo el ajuste del pliegue, incluida la normalización y la
   búsqueda de ejemplos difíciles. Usar dos regresiones logísticas por
   modelo, una inicial y otra centrada en el pico de cada positivo con mayor
   peso en los picos negativos. Promediar sus logits. Solo se usarán tiempos
   de síntesis para localizar los ejemplos de entrenamiento.
4. Elegir un único corte en los picos positivos de los hablantes excluidos.
   Tomar el mayor corte compatible con al menos 97 % en conjunto y 94 % por
   hablante. Son metas de calibración. Registrar además los cruces de los
   controles excluidos. Ajustar con los tres hablantes y trasladar el corte
   al intercepto para usar siempre 0,90. Congelar el ONNX y la huella del
   informe antes de abrir cualquier banco de evaluación.
5. Comparar la cabeza congelada y P12 a 0,90 sobre cada WAV completo. Ambas
   reciben las mismas ventanas causales. Medir primer cruce, posición y valor
   del máximo, solicitudes acertadas, menciones dirigidas sin orden, cruces
   sin nombre inicial y cambios pareados. Los límites anotados sirven para
   medir retraso y anticipaciones, nunca para escoger la ventana del detector.
6. Bloquear si en ajuste hay menos de 98 aciertos de 102, si baja el total
   de solicitudes detectadas respecto de P12 o si aumentan cruces sin nombre
   inicial o antes del comienzo de una solicitud. Examinar las reservas
   únicamente tras pasar ajuste con el mismo modelo congelado. Exigir en
   `guard` menos activaciones sin nombre que P12 y menos de 15 sobre 288.
   En `holdout` exigir al menos los aciertos de P12 sin aumentar cruces sin
   nombre ni anticipaciones. Rechazar cualquier intento de cambiar la cabeza
   o el umbral entre etapas. La segunda reserva permanece cerrada.

Las voces de ajuste también aparecen en entrenamiento. Los pliegues sirven
para calibrar el modelo y comparten textos entre sí. Las reservas miden la
transferencia a otros hablantes. Los conteos de los ensayos previos de P12
son antecedentes públicos del laboratorio. Una comparación favorable exigiría
todavía evaluar las consecuencias sobre captura, transcripción y acciones
simuladas con los mismos parámetros. No hay promoción automática.

## Ejecución

Desde un checkout limpio, usá el Python 3.13 del laboratorio con NumPy,
SciPy, piper-tts, scikit-learn con el parámetro `alpha` de regresión
logística, ONNX y ONNX Runtime CPU. El programa limita BLAS a dos hilos y
cada sesión ONNX a uno. `LAB` y `D` son directorios privados existentes
fuera de Git. Los tres modelos Piper de ajuste y sus JSON deben estar en
`$LAB/assets/voices`. El espectrograma, la proyección y el P12 original
están en `$LAB/assets/models/wakeword`. Se validan archivos regulares y
huellas conocidas. No se necesitan grabaciones ni voces externas.

```sh
umask 077
RUNNER=tests-v2/voice_lab/wake_contrast.py
FIT="$D/contrast-fit"
TUNE="$D/contrast-tune"
python "$RUNNER" fit "$LAB/assets" "$FIT"
FIT_SHA=$(sha256sum "$FIT/run.json" | cut -d' ' -f1)
```

El ajuste no admite una ruta de banco. Se generan 172 textos por voz. Son
64 comienzos con Nexa, 64 rivales con la misma continuación, 12 nombres
parecidos aislados, 12 menciones posteriores y 20 controles cotidianos.
Cada síntesis se varía en tres perfiles y da un total de 1.548 señales.
Los miembros de cada par comparten ritmo, posición, ruido y reverberación.
El inicio se estima en la síntesis limpia con potencia de 10 ms y soporte
de al menos dos bloques cercanos. La región positiva inicial va de 560 a
1.040 ms ajustados por el factor temporal. La segunda pasada refuerza el
pico de esa región y sus dos vecinos, además del máximo de cada negativo.
Cada normalización se entrena dentro del pliegue. La penalización es
`alpha = 0.015 * suma_de_pesos`. Las dos proyecciones se promedian tras
deshacer cada normalización.

La salida conserva `run.json`, `wake-contrast.onnx` y las dos dependencias
ONNX contiguas necesarias para el ensayo nativo. No guarda señales ni
vectores. El informe incluye huellas, versiones, ejemplos por pasada,
tasas de calibración fuera de hablante y tiempos. La exportación se contrasta
con el cálculo de doble precisión en tres ventanas por síntesis aumentada.
La tolerancia absoluta es 0,00001. Guardá la huella de `run.json` del ajuste.
Usá las huellas de manifiesto que registraste al generar cada banco.

```sh
python "$RUNNER" compare "$LAB/assets" "$TUNE" \
  --fit "$FIT/run.json" "$FIT_SHA" --bank "$LAB/tune" "$TUNE_MANIFEST_SHA"
```

Solo si la comparación anterior devuelve 0, congelá también su huella y
ejecutá ambas reservas con la misma cabeza y el mismo criterio.

```sh
TUNE_SHA=$(sha256sum "$TUNE/run.json" | cut -d' ' -f1)
python "$RUNNER" compare "$LAB/assets" "$D/contrast-guard" \
  --fit "$FIT/run.json" "$FIT_SHA" --qualified "$TUNE/run.json" "$TUNE_SHA" \
  --bank "$LAB/guard" "$GUARD_MANIFEST_SHA"
python "$RUNNER" compare "$LAB/assets" "$D/contrast-holdout" \
  --fit "$FIT/run.json" "$FIT_SHA" --qualified "$TUNE/run.json" "$TUNE_SHA" \
  --bank "$LAB/holdout" "$HOLDOUT_MANIFEST_SHA"
```

## Interpretación

El código 2 indica una medición inválida y el 3 un bloqueo experimental.
El 0 describe exclusivamente la etapa que se acaba de ejecutar. Los tres
informes deben superar sus respectivos criterios para justificar otro ensayo.
La prueba no suma ni combina puntajes. Las dos cabezas ven cada WAV desde
el mismo reinicio sin relleno extra, incluida la espera anterior al habla.
El primer puntaje válido llega al completar 12 tramas. Se usa el umbral
inclusivo en float32, al igual que en Rust. El pico conserva la primera
posición en caso de empate.

`metrics.requests`, `unnamed` y `named_nonorders` presentan tasas y listas
pareadas. `gained` significa que la candidata cruzó donde P12 no lo hizo.
En `unnamed` esos cruces son errores. `timing.premature` cuenta solicitudes
con primer cruce anterior o simultáneo al inicio. `paired_first_delta_ms`
mide el desplazamiento respecto de P12 en solicitudes detectadas por ambas.
`head_only_ms_per_wav` excluye el procesamiento compartido y alterna el
orden de las cabezas por WAV. Los tiempos del sistema de sala, efectos
físicos y tasa por hora en una vivienda quedan fuera de este experimento.
