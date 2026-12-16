# Sentido del pedido a partir del codificador de Turbo

## Protocolo VP1 · 16 de diciembre de 2026 UTC

Estado propuesto. Una lectura puede conservar el nombre y el objeto pero
perder o sustituir el verbo. Se mide si la representación acústica utilizada
por Turbo retiene por sí sola información sobre encender y apagar. No es
un motor independiente de Turbo. No identifica al hablante ni decide
permisos. Nunca se va a entregar una etiqueta a Nexa ni a una casa.

### Datos y separación

Entrenar exclusivamente en las 2.160 formas de onda sintéticas de
[VP1-D](POLARITY_CORPUS.md), bajo protocolo `d61f91e9`. Usar el banco
verificado por su lector y SHA-256 externo. Balance de tres clases por
destino, forma, voz y perfil. No se permite descartar entradas por falta
de energía, por reconocimiento ni por dificultad. Mantener separados el
entrenamiento y los bancos de observación. Rechazar texto de prueba usado
como ejemplo íntegro y PCM duplicado entre entrenamiento y observación.

Las observaciones son las 977 entradas de [PHASE_REPEAT](PHASE_REPEAT.md)
en orden de inventario. Fijar las huellas originales con
`phase_repeat_inputs.reference`. Separar las 112 publicaciones de ajuste,
185 de controles, 152 de primera reserva y 528 contrastes completos y
parciales. Algunas entradas contienen exactamente la misma señal porque
se quitó un contexto, por diseño. Exigir la misma salida para esas copias.
Las voces de entrenamiento son las de ajuste y de los 528 contrastes.
Nunca usar esta comparación como validación ciega. La primera reserva y
los controles de 185 entradas tienen otras voces y ya se examinaron en
otros ensayos. No abrir la segunda reserva ni audio de la instalación.

### Única receta antes de medir

1. Construir la misma entrada del codificador que la primera ventana de
   Faster Whisper 1.2.1 con Turbo FP16 en GPU 0. Usar 16 kHz, señal F32
   original, Mel de 128 bandas del modelo, ancho efectivo igual al número
   de cuadros sin el último de relleno. Completar con ceros hasta 3.000
   cuadros de mel. Verificar la salida de tamaño 1 × 1.500 × 1.280. Solo
   un recorte a la vez. Sin VAD ni pistas, decodificación, texto, duración
   esperada, etiquetas, posición, sala o referencia en la entrada.
2. Conservar para cálculo los primeros ⌈cuadros efectivos / 2⌉ vectores
   del codificador. Dividirlos en tres partes consecutivas de tamaño tan
   parecido como sea posible, los sobrantes en las primeras. Concatenar
   tres medias y la desviación típica poblacional de toda la sección
   útil, por dimensión. Calcular en F64 y almacenar 5.120 valores F32
   por entrada. Rechazar entradas no finitas y geometría inválida. Reservar
   una sola extracción por huella F32LE. Solo material sintético, sin salida
   de audio. Medir carga, preparación más codificación y resumen, tiempo de
   proceso, memoria y máximo de GPU muestreado. Excluir dos calentamientos.
3. Ajustar media y desviación de cada columna solo sobre el entrenamiento
   de cada corrida. Piso 1e−6 para el divisor. Estandarizar en F64 y
   recortar a ±6. Regresión logística multinomial de scikit-learn 1.10.0,
   L2, alpha 100, intercepto, sin pesos, LBFGS, tolerancia 1e−6, hasta
   500 iteraciones. Una advertencia de convergencia invalida la corrida.
   Un hilo de BLAS. No calibrar sobre los bancos de observación.
4. Como diagnósticos de generalización del propio entrenamiento, repetir
   por exclusión completa de cada una de las tres voces y por exclusión de
   tres grupos de cuatro destinos (índice módulo tres). Publicar las
   seis matrices, incluidos los rechazos. Entrenar luego con las tres voces
   y todos los destinos. Usar el mismo ajuste para todos los bancos.
   Conservar huellas y métricas. No publicar pesos ni representaciones.
5. Aplicar [VP1-S](POLARITY_SCORE.md), protocolo `89f95d95`, sin cambiar
   el corte de 0,90. Informar por separado abstenciones, confusiones entre
   direcciones, omisiones, apariciones en negativos y pérdidas frente al
   texto neutral. Una nueva inversión, una exposición adicional en un
   control o pedido ajeno, una pérdida o una hipótesis sobre un corte de
   inicio bloquean el candidato. Para justificar más evaluación se exige
   ganar al menos un apagado de lámpara en la primera publicación de ajuste
   y en la primera reserva. No combinarlo con la orden de escritorio. Las
   repeticiones de una plantilla y las publicaciones múltiples de una onda
   no representan observaciones independientes.

### Integridad y límites

Revisar antes y después fuente, versiones, pesos e inventarios. En cada
etapa requerir la huella publicada de la etapa anterior. Una comprobación
en CPU debe reconstruir el emparejamiento, la normalización, los ajustes,
los estados de abstención y el informe. La repetición desde características
selladas no prueba el origen de una inferencia de GPU ni reproduce tiempos.
Un diagnóstico en esta grilla nunca autoriza actuar con un verbo ausente,
grabar audio fuera de consentimiento, obtener una voz de referencia
personal o atribuir la acción a un dispositivo particular.

## Reproducción

Protocolo del clasificador en `eb0cb81e`, del generador en `d61f91e9`
y de la medición en `89f95d95`. Trabajar con el mismo commit limpio y
entorno de laboratorio en las tres etapas. En Linux como usuario de
desarrollo, `L` es la raíz local de los cuatro bancos sintéticos con
las rutas y pesos de [DT1](DECODER_TIME.md). Crear antes `BANK` y obtener
`BANK_SHA` de [VP1-D](POLARITY_CORPUS.md). Conservar por separado cada
SHA-256 impreso. Usar destinos nuevos, absolutos y externos a Git.

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=tests-v2/voice_lab/polarity_probe.py
BASE=("$L" "$BANK" "$BANK_SHA" "$L/vp1-enc")
python -B "$P" check "${BASE[@]}"
CUDA_VISIBLE_DEVICES=0 python -B "$P" extract "${BASE[@]}"
FEAT_SHA=$(sha256sum "$L/vp1-enc/run.json" | cut -c1-64)
PAIR=("${BASE[@]}" "$FEAT_SHA" "$L/vp1-eval")
python -B "$P" score "${PAIR[@]}"
SCORE_SHA=$(sha256sum "$L/vp1-eval/run.json" | cut -c1-64)
python -B "$P" verify "${PAIR[@]}" "$SCORE_SHA"
```

Solo `extract` inicia una inferencia de GPU. No correr otra campaña
de GPU en paralelo. Para una auditoría posterior usar los valores originales
de `BANK_SHA`, `FEAT_SHA` y `SCORE_SHA`. El informe de características
incluye el índice de reutilización de PCM idénticos y el resumen de costes
de las extracciones únicas. El de puntuaciones se vuelve a calcular
en CPU. Los resultados y las características se mantienen fuera de Git.
Las pruebas del estimador requieren el entorno de ML con la versión fijada
de scikit-learn.
