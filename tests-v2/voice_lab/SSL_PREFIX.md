# KS817 · Cómo reconocer una llamada cuando no hay activación ordinaria

Experimento local de laboratorio del 23 de diciembre de 2026 UTC. Este
protocolo se fija después de comprobar pesos, longitudes y compatibilidad
con tonos artificiales y antes de extraer vectores o ajustar clasificadores
con las frases. No hay audios domésticos ni autorización para actuar.

## Hipótesis

En la repetición sintética GP821, la captura ordinaria con umbral 0,40
no publicó 90 de 222 pedidos. La guarda estricta perdió tres más. En 84
de los 90 faltantes el máximo del primer lector fue menor que 0,40 y
el del segundo fue menor que 0,55. Un cambio en la prioridad entre
lectores tiene escaso margen allí. Se mide si un codificador aprendido
sobre habla, con un ajuste pequeño e independiente de la identidad,
permite recuperar el inicio. Una llamada también puede preceder una
negación o una cancelación. Reconocerla nunca autoriza a operar la casa.

Se comparan por separado tres codificadores congelados. La hipótesis
principal es MH. DH estima el coste y la precisión de un modelo compacto.
WB estima el margen de una red de mayor tamaño. No se elige una capa
nueva, una combinación ni un corte sobre las reservas.

| Clave | Fuente pública fijada | Última capa usada | Ancho |
| --- | --- | ---: | ---: |
| MH | [mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147/tree/7ad3fc0bc5106c58c9c13526abccad527150d135) | 9 de 12 | 768 |
| DH | [DistilHuBERT](https://huggingface.co/ntu-spml/distilhubert/tree/fa87d96265d6b7af66e112faff6ff44df419cec9) | 2 de 2 | 768 |
| WB | [Wav2Vec2-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0/tree/da985ba0987f70aaeb84a80f2851cfac8c697a7b) | 12 de 24 | 1024 |

Se leen pesos locales en safetensors y configuraciones fijadas por
SHA-256. Se conservan las fichas de modelo en KZA con los pesos.
No se distribuyen pesos, ajustes, vectores ni ejemplos. No se ejecuta
código del repositorio del modelo. El proceso de medición es local en
CPU, sin acceso a servicios de inferencia. No se modifican la cadena
en servicio, sus permisos o sus fuentes de audio.

## Qué información se permite

Usar sólo la ventana de KS818. El primer bloque completo de 512 muestras
cuyo Silero frío llegue a 0,35 fija el cuadro f, numerado desde cero.
Se dispone de 16 cuadros de 80 ms desde f−3 hasta f+12 inclusive. Se
completa con ceros a la izquierda si falta comienzo. El instante de la
decisión es f+13, contado en cuadros consumidos. Sin cruce o sin cierre
se conserva la ausencia. No se completa a la derecha. En ajuste se
descarta la última fracción de cuadro. El clasificador recibe 20.480
muestras mono de 16 kHz, sin metadatos, marcas de referencia ni texto.

Usar el preprocesador fijado por cada modelo en float32 y atención
explícita en CPU con cuatro hilos. Validar las 63 posiciones y la salida
de la capa contra el modelo entero mediante tonos deterministas antes de
usar sólo el prefijo de capas. Partir las posiciones cronológicas con
`numpy.array_split` en seis tramos, promediar cada tramo en float64 y
redondear una vez a float32. No se escogen ventanas según el resultado.

## Ajuste y reservas

Usar las 2.916 entradas de ajuste validadas en
[DT751](TEMPLATE_PREFIX.md) y los mismos nueve cruces de voz y familia.
El ajuste de cada cruce deja fuera toda la voz y toda la familia de prueba.
Quedan 1.296 ejemplos para ajustar y 324 para puntuar en cada cruce. Cada
posición recibe exactamente una predicción fuera de muestra. Los 972
controles sin invocación inicial abarcan nombre rival, ausencia y cita.
Las otras 1.944 posiciones empiezan por la invocación. Si falta alguna
ventana de ajuste se interrumpe la evaluación del modelo.

Restar la media por coordenada del subconjunto de ajuste y normalizar
cada fila por su norma euclídea en float64. Usar regresión ridge con
etiqueta −1 y peso 2 para los controles y etiqueta +1 y peso 1 para el
resto. Resolver `(Z Zᵀ + diag(0.25 / peso)) a = y` y usar como coeficientes
`Zᵀ a`. Sin término independiente adicional. Exigir que la puntuación
supere estrictamente el máximo entre cero y el mayor valor de los
controles fuera de muestra. Se informa además un corte diagnóstico con
el décimo mayor control, sin habilitarlo para decisiones de producción.
Ajustar los coeficientes finales con los 2.916 ejemplos, fijar las
huellas del ajuste y de los cortes antes de leer las ondas de evaluación.

Conservar los 1.204 casos de BA1, 512 de HF2 y 384 de WN4-V2, con las
huellas de PCM y los cruces de P12 comprobados en DT751. Verificar que
no se repite audio de ajuste. Son bancos de transferencia conocidos.
No constituyen una validación independiente en la casa.

## Decisión prevista

Puntuar cada codificador por sí solo y la unión por primer cruce con
P12. Mantener los vetos de [NV712](JOINT_WEAK.md) para la unión,
incluidos adelantos inseguros, falta de mejora en pedidos y apagados,
exposiciones nuevas y degradaciones en las reservas. Aparte, contrastar
los avisos de BA1 contra las capturas GP789 con cero, tres y nueve
rechazos previos. Distinguir avisos oportunos en ausencias de la ruta
ordinaria, pérdida del principio, audio aún pendiente y nuevas
exposiciones sin nombre. Para considerar otra etapa exigir también un
aporte oportuno en pedidos ausentes de Normal y Strict, sin avisos
adicionales en controles sin nombre ausentes. Mantener las negaciones y
cancelaciones separadas en el análisis. Ninguna votación implica que se
haya publicado, admitido o ejecutado una orden.

Repetir con procesos nuevos, invirtiendo bancos y ondas de evaluación.
Exigir paridad de modelos, vectores, avisos, decisiones y agregados por
onda. Evaluar cada onda de prueba sin lotes. Informar por separado
el coste inicial, el tiempo de señal, el cálculo de CPU, memoria máxima
y p50, p95 y p99 de pared. Vetar uso en línea si el p95 de cálculo supera
80 ms en algún banco. La comparación con tono del modelo completo
se contabiliza en la preparación. Medir por separado una primera ventana
del modelo recortado. No restar la espera de cierre ni extrapolar a
falsas activaciones por hora a partir de estos bancos.
