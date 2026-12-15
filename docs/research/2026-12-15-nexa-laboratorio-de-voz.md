# Nexa en KZA · mediciones del 15 de diciembre de 2026

## Alcance del ensayo

El punto de partida es la versión instalada 2.5.20 y el commit
`8b70abb78d5d09f8404ca94404cee705f2e9d012`. Los archivos de aquella
release coincidieron con su inventario y sus sumas. Los resultados de otra
prueba histórica (66 de 102 detecciones y 33 de 66 acciones) sirven de
antecedente. Sin sus ondas originales no se puede calcular un cambio pareado.

El [laboratorio](../../tests-v2/voice_lab/README.md) conserva por ejecución
las huellas, configuración, compilación, medidas, diferencias y motivos de
bloqueo. La rama contiene el generador y las pruebas. El audio, los datos de la
casa, los resultados por muestra y los modelos quedan fuera de Git. Las cifras
de esta sección son **sintéticas**, incluso cuando se usan los motores de la
instalación. Las acciones van a dispositivos simulados.

| Banco | Casos | Uso | SHA-256 del manifiesto |
| --- | ---: | --- | --- |
| `tune` | 348 | Ajuste y comparación exploratoria | `c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da` |
| `guard` | 576 | Órdenes negadas, citas, nombres similares, charla y otros controles | `c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07` |
| `holdout` | 280 | Evaluación reservada con otras frases y otras voces | `ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140` |

El ajuste usa tres voces Piper, incluidas las de Argentina y México, dos
perfiles acústicos y 17 solicitudes diferentes. Hay 66 acciones de luz,
36 preguntas, 12 controles dirigidos al asistente y 234 ejemplos sin
invocación inicial. El banco negativo adicional incluye 288 ejemplos
dirigidos a Nexa y 288 sin destinatario inicial. Una respuesta conversacional
a una pregunta dirigida a Nexa puede contar como admisión en un control sin
que eso implique una acción. Se contabilizan por separado.

En la [referencia reproducible](../../tests-v2/voice_lab/reference-2.5.20.sh)
se verifica el árbol completo `561842f41438c1abfe43582f497d36553eb9dd52`.
Cada worktree usa su propio `target`. Se descartó una corrida que compartía
artefactos generados de otro protocolo y se repitió desde cero. Las etiquetas
no intervienen en la captura. Para analizar transcripción por separado sí se
recorta cada muestra según límites conocidos, con 320 ms a cada lado.

## Medición inicial de la cadena

El simulador entrega a la captura los WAV mono de 16 kHz en bloques de
80 ms. Recorre los modelos locales, arbitraje de una sala, transcripción,
ruta del cerebro y HTTP local simulado. No inyecta señal en un micrófono físico.
El mismo simulador y los mismos identificadores permiten cotejar las
solicitudes recuperadas y perdidas incluso cuando cambia la segmentación.

| Métrica de 2.5.20 | Resultado |
| --- | ---: |
| Solicitudes entregadas | 62/102 |
| Solicitudes perdidas antes de transcribir | 40/102 |
| Detección en casos con nombre inicial, incluidos controles | 71/114 |
| Activaciones en casos sin invocación inicial | 2 en 0,595 h sintéticas |
| Texto normalizado exacto entre las entregadas | 45/62 |
| WER entre las entregadas | 9,69 % (31/320 palabras) |
| WER contando eliminaciones por solicitudes perdidas | 44,64 % (233/522) |
| Plan completo confirmado en el primer intento | 24/66 |
| Pregunta contestada correctamente | 8/36 |
| Resultados completos | 32/102 |
| Efectos indebidos en `guard` | 7/576 |
| Activaciones sin invocación inicial en `guard` | 22 en 0,890 h sintéticas |

Las siete acciones indebidas del simulador corresponden a variantes de una
cita. Al recortar la introducción, el texto que quedaba sonaba como un pedido
directo. Se agregó una prueba de actividad previa al recorte y un veto que
también se aplica con coincidencia de los dos reconocedores. El guardián
guarda 35 bits de actividad y 35 de actividad audible, sin extender el
búfer de PCM. Las tasas por hora de estos bancos dependen de la densidad
artificial de ejemplos difíciles.

## Motores con límites de frase conocidos

Se usan los mismos 348 WAV. La WER y los aciertos se calculan sobre los 102
pedidos. La demora de la primera lectura considera también los controles y
excluye la carga inicial del modelo. Se normalizan tildes, puntuación, caja y
la escritura del 40 %. Los consumos son máximos muestreados por proceso en
MiB. La CPU es un Threadripper PRO 7965WX con 48 procesadores lógicos y la
GPU de ensayo una RTX 3070 de 8 GiB. No se usa la GPU del enrutador local.

| Motor | WER % | Texto exacto | Nombre inicial | p50 / p95 / p99 en ms | RAM / VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo FP16 | 14,75 | 62 | 78 | 187 / 197 / 201 | 501 / 2252 |
| Turbo FP16 con vocabulario | 8,05 | 80 | 102 | 187 / 197 / 202 | 509 / 2252 |
| Turbo FP16 con contexto «Nexa.» | 11,11 | 68 | 93 | 189 / 200 / 364 | 501 / 2252 |
| Turbo INT8 con FP16 | 14,75 | 63 | 79 | 172 / 180 / 184 | 1248 / 1228 |
| Large v3 INT8 con FP16 | 14,94 | 62 | 82 | 259 / 306 / 318 | 2017 / 2060 |
| Parakeet TDT v3 CPU | 20,50 | 52 | 77 | 346 / 500 / 579 | sin muestra / CPU |
| Qwen3 ASR 0,6B CPU | 18,58 | 52 | 74 | 574 / 777 / 862 | 1604 / CPU |
| Nemotron 3.5 ASR CPU, bloques de 160 ms | 30,08 | 28 | 47 | 948 / 1462 / 1694 | 998 / CPU |
| Vosk CPU, gramática cerrada | 36,97 | 0 | 0 | 33 / 50 / 59 | 156 / CPU |
| Vosk CPU, libre | 41,57 | 0 | 0 | 199 / 290 / 358 | 190 / CPU |

En estos ensayos Whisper usa [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
1.2.1 y CTranslate2 4.9.1 con haz de cinco hipótesis. Se detuvo Large v3 en
FP16 tras 31 casos por falta de margen de VRAM. No se extrapolaron sus
resultados. Los dos métodos de contexto agregaron el nombre inicial una vez
cada uno en los 234 ejemplos sin invocación inicial. Una prueba adicional
con frases completas llegó a invertir el sentido de dos órdenes de apagado.
Quedan descartados como prueba de destinatario o de polaridad. El mayor
acierto de texto en este ensayo aislado no alcanza para promover un motor.

Para revisar la configuración consultá las fichas de
[Turbo](https://huggingface.co/openai/whisper-large-v3-turbo),
[Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
[Qwen3 ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B),
[Nemotron](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
y [Vosk](https://alphacephei.com/vosk/models).
Los números de la tabla provienen de las ejecuciones locales.

## Activación y final de frase

**Estado** `proposed` para cualquier uso que pueda habilitar un comando.
Se entrenó una cabeza logística de 12 pasos sobre las representaciones de
[openWakeWord](https://github.com/dscripka/openWakeWord). El entrenamiento
sintético contiene 14.814 ejemplos de ventana, 972 de ellos positivos,
con 98 frases y tres voces compartidas con ajuste. Regularización C de
0,004. El archivo experimental pesa 4.837 bytes y tiene SHA-256
`9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184`.
No se entrenó con audios del hogar.

| Umbral experimental | Pedidos detectados / 102 | Activaciones sin nombre inicial / 234 | Ídem en negativos / 288 |
| --- | ---: | ---: | ---: |
| 0,90 | 98 | 0 | 15 |
| 0,80 | 99 | 1 | 25 |
| 0,70 | 101 | 4 | 30 |
| 0,50 | 102 | 9 | 49 |

Con 0,90 y la segmentación original el simulador alcanzó 43/66 acciones
y 20/36 consultas. También cortó una corrección verbal antes de tiempo y
ejecutó una acción indebida en `guard`. Se probó exigir silencio desde el
último bloque con actividad de voz o nivel fuerte, una vez reunida voz
suficiente. Con 800 y 880 ms desapareció ese efecto en este banco. La espera
adicional también puede producir frases incompletas. Con 800 ms hubo 26
incompletas en los controles frente a 4 antes. La mediana aumentó 160 ms y
el p95 aumentó 240 ms. No se cambió la segmentación de la casa con este
piloto.

La primera versión del comparador calculaba el espectrograma en bloque.
Cambió la posición del pico en 84 y 74 muestras, respectivamente. Con la
misma ventana por bloque de 80 ms que en el servicio, los 348 ejemplos
coincidieron en la posición para ambos modelos y en el cruce de sus
umbrales. El error máximo absoluto fue 0,000000209 en el actual y cero en el
experimental. La mediana del cálculo conjunto bajó de 279 a 164 ms en CPU.
`replay_parity.py` reproduce la prueba. Solo verifica concordancia numérica.

## Límites estadísticos

Una frase repetida a diferentes distancias no representa varias personas
independientes. Las proporciones, intervalos de Wilson y comparaciones por pares
son descriptivas. La simulación no mide la sala, la ejecución física, el
sonido del parlante ni la tasa doméstica de falsos positivos. Si se usaron
fallos de un conjunto para tomar decisiones, ese conjunto ya no es una
validación ciega de la nueva versión. Hacen falta otras voces, otras frases
y pedidos reales identificados de forma independiente del propio detector.
