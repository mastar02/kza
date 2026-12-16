# VQ2 · Duración desde Piper hasta la onda directa de EA2

## Protocolo propuesto el 16 de diciembre de 2026 UTC

Diagnóstico posterior a VQ1. La voz 0 de EA2 mostró más tiempo activo
y más intervalos de baja energía. Separar duración nativa, símbolos,
segmentación de Piper, remuestreo y recortes. Las intervenciones siguientes
son contrastes de mecanismo sin selección de voz, ajuste de umbral ni
cambios en las calificaciones anteriores.

### Entradas y tratamientos

Verificar antes y después los cuatro modelos y sus configuraciones con
`boundary_bank._inputs` y `fresh_bank.freeze_inputs` desde
`ROOT/assets/voices`. Conservar el orden 0–3 de [EA2](BOUNDARY_BANK.md)
y las 15 partes diferentes en orden de primera aparición por voz. No
abrir bancos de audio ni otras voces. Cada parte se sintetiza sola sin
insertar pausas. La primera parte es el nombre solo. Las seis segundas
partes de los pedidos forman el subconjunto de cuerpos de pedido.

Usar el proveedor CPU de un hilo de `wake_contrast.session`. Cargar
Piper con la configuración local como en `off_contrast_bank.voice`.
Conservar hablante solicitado 0, normalización y volumen por defecto y
el silencio predeterminado de cero entre oraciones. Verificar la entrada
efectiva a ONNX sin modificarla. Las escalas de ruido positivas provienen
del JSON de cada voz. Generar ocho recorridos de los 15 textos para cada
voz, 480 síntesis en total.

| Condición | Duración | Ruido latente | Ruido de duración | Semilla ORT |
| --- | ---: | ---: | ---: | ---: |
| historical | 1,05 / 0,92 / 1,00 / 1,05 | 0 | 0 | sin intervenir |
| unit | 1,00 | 0 | 0 | 20261216 |
| short | 0,80 | 0 | 0 | 20261216 |
| long | 1,20 | 0 | 0 | 20261216 |
| latent | 1,00 | noise_scale | 0 | 20261216 |
| duration_a | 1,00 | 0 | noise_w | 20261216 |
| duration_b | 1,00 | 0 | noise_w | 20261217 |
| duration_c | 1,00 | 0 | noise_w | 20261218 |

Ejecutar primero las cuatro históricas. Para cada voz y condición crear
una sesión nueva, fijando la semilla antes de abrirla cuando corresponda.
No presuponer control efectivo del azar de cada operador. Medir entre las
tres últimas condiciones por parte el rango y desviación poblacional de
duración nativa y coincidencias exactas de las muestras tras Piper.

### Mediciones

- Observar cada llamada de inferencia y cada bloque de Piper. Contrastar
  largo de entrada con cantidad de identificadores, coincidencia de los
  símbolos entregados, dimensiones, tasas de muestreo, presencia de
  identificador de hablante, escalas solicitadas y efectivas en orden
  ruido latente, duración y ruido de duración. Un modelo con sólo un
  hablante normalmente omite el identificador. Contar fonemas, símbolos
  enviados y fonemas sin entrada en el mapa. Comparar secuencias fonéticas
  y de identificadores entre voces para la misma parte. No imprimirlas.
- Medir duración del audio generado según su tasa configurada, duración
  por símbolo, duración de los bloques de Piper y número de bloques. Sumar
  el final silencioso de cada bloque y el comienzo silencioso del siguiente
  usando magnitud de hasta 0,002. No contar los extremos de la frase como
  silencios entre bloques. Si hay un solo bloque ese término es cero.
- Ejecutar `corpus.render` y el recorte y ajuste de `boundary_bank._part`
  sobre la misma síntesis. Calcular la duración teórica completa a 16 kHz
  redondeando la cantidad de muestras hacia arriba. Separar lo retirado
  por ambos recortes. En la parte directa informar energía activa,
  silencio interno y bordes a −60 y −48 dBFS según [VQ1](VOICE_DURATION.md).
  Las escalas de amplitud y los umbrales de borde afectan estas medidas.
- Medir la mediana de cada indicador en las 15 partes y en los seis cuerpos
  de pedido. Informar aparte el nombre solo. Comparar con `unit` por la
  misma voz y parte, y la voz 0 con las otras bajo los mismos tratamientos.
  Contrastar por separado longitud, cambio de fonemas, duración por
  identificador y sensibilidad al ruido de duración. No adjudicar una
  palabra a un tramo sin alineación ni considerar independientes las
  condiciones de una misma voz.

Reconstruir en memoria las 1.296 mezclas históricas a partir de los
60 fragmentos ya observados sin repetir inferencia. Comparar la huella del
manifiesto calculado con
`3c7843af9034d703beec3a9002f87f2566b193e9f6c20e833568a149a2603ba4`.
Una discrepancia invalida la transferencia directa de conclusiones a EA2.
El resultado puede localizar la etapa donde surge la diferencia, sin
demostrar por sí mismo un defecto del modelo o un habla incorrecta.

### Reproducción

Desde un checkout limpio ejecutar en CPU
`python -B tests-v2/voice_lab/voice_synthesis.py ROOT` con
`OPENBLAS_NUM_THREADS=1` y `OMP_NUM_THREADS=1` en un proceso independiente.
Repetir en un nuevo proceso para evaluar reproducibilidad, conservando
las mismas versiones. La única salida prevista es un JSON de métricas
agregadas, parámetros y sellos de procedencia. Sin textos, secuencias,
audio ni pesos guardados. No autoriza producción ni acciones.
