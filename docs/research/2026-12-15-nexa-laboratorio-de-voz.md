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
| `holdout` | 280 | Primera evaluación reservada. Desde 2.5.21 se usa para regresión | `ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140` |
| `blind` | 1760 | Segunda reserva sin examinar durante el ajuste | `1b6569ceb3c6b0d2d28aa45fc25ef7068843e199eb8e278f7be169fde5497a2e` |

El ajuste usa tres voces Piper, incluidas las de Argentina y México, dos
perfiles acústicos y 17 solicitudes diferentes. Hay 66 acciones de luz,
36 preguntas, 12 controles dirigidos al asistente y 234 ejemplos sin
invocación inicial. El banco negativo adicional incluye 288 ejemplos
dirigidos a Nexa y 288 sin destinatario inicial. Una respuesta conversacional
a una pregunta dirigida a Nexa puede contar como admisión en un control sin
que eso implique una acción. Se contabilizan por separado.

La segunda reserva contiene 220 textos nuevos, cuatro perfiles y dos voces
sintéticas nuevas, Angelina y Víctor. Ambas comparten una inicialización con
la voz davefx del banco anterior. Hay 800 pedidos, de los que 512 son acciones,
y dos grupos de 480 controles, con y sin nombre inicial. Se congela la
versión candidata antes de mirar los resultados de cualquiera de las dos
versiones en esta reserva.

En la [referencia reproducible](../../tests-v2/voice_lab/reference-2.5.20.sh)
se verifica el árbol completo `561842f41438c1abfe43582f497d36553eb9dd52`.
Cada worktree usa su propio `target`. Se descartó una corrida que compartía
artefactos generados de otro protocolo y se repitió desde cero. Las etiquetas
no intervienen en la captura. Para analizar transcripción por separado sí se
recorta cada muestra según límites conocidos, con 320 ms a cada lado.

## Equipos y observación de producción

Los cuatro XVF3800 informaron firmware 2.0.6. Se consultaron en modo de
lectura. Cada uno estaba detrás de un concentrador de 480 Mbit/s. Dos
compartían controlador y los otros dos estaban en controladores distintos.
Cada micrófono declaraba 400 mA y estaba activo, con la suspensión automática
del dispositivo desactivada. Esos descriptores no miden la tensión ni la
corriente entregada por un cable. Las cuatro capturas ALSA usaban S16_LE
intercalado a 16 kHz, dos canales, período de 320 muestras y búfer de 5120.

Los canales de salida informaron `OP_L = [8,0]` y `OP_R = [7,3]`. La salida
ASR estaba habilitada con ganancia 1. Los equipos informaron ganancia de
micrófono 90, referencia 8, AGC activo con límite 16, limitador y control
de eco activos. En una lectura dos habían alcanzado el límite del AGC y
dos informaban convergencia del cancelador. Son instantáneas. No prueban
que el cancelador reciba una referencia útil durante una respuesta. No se
cambió el firmware, el canal de captura ni los niveles del servidor.

En 901 sondeos de 2.5.20 cada 10 segundos, durante 9000 segundos, las cuatro
capturas avanzaron a 12,5 bloques/s. La antigüedad máxima observada fue
80 ms. Hubo un descarte de audio, sin aumentos de los contadores de desborde
de ALSA o del anillo. De 65 turnos con decisión de admisión, uno fue admitido
y 64 rechazados, 60 por falta de una invocación verificada. Esta proporción
no mide la sensibilidad. Se desconoce cuántos eran pedidos y cuántos eran
disparos espurios. El sondeo puede pasar por alto cortes breves, señal inútil
y pedidos que nunca llegaron a activar un detector.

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

### Primer contraste de versiones

Con la misma captura y las mismas primeras lecturas se repitió el recorrido
del cerebro. Las decisiones de las dos compilaciones de 2.5.21 coincidieron
en las 1204 entradas. El único cambio de 2.5.22 estuvo en la carga de
modelos para la revisión privada. Los resultados de la tabla se midieron
con 2.5.20 y la segunda compilación de 2.5.21.

| Banco y métrica | 2.5.20 | 2.5.21 |
| --- | ---: | ---: |
| Ajuste, acciones confirmadas | 24/66 | 26/66 |
| Ajuste, respuestas correctas | 8/36 | 8/36 |
| Controles de `guard`, efectos indebidos | 7/576 | 0/576 |
| Controles de `guard`, admisiones | 25/576 | 24/576 |
| Primera reserva, pedidos entregados | 70/120 | 70/120 |
| Primera reserva, acciones confirmadas | 6/80 | 16/80 |
| Primera reserva, respuestas correctas | 5/40 | 6/40 |
| Primera reserva, resultados completos | 11/120 | 22/120 |

No se perdió ningún acierto previo en esos dos bancos de pedidos. En la
primera reserva, la WER de las entregas fue 13,16 % y subió a 49,56 % con
las omisiones. Hubo doce admisiones sobre controles, una activación acústica
en 0,211 h sin invocación y cero efectos indebidos o duplicados. La latencia
de primera lectura más decisión simulada fue 197 / 206 / 209 ms en p50, p95
y p99. Falta sumar captura, espera de silencio, colas reales, confirmación
del dispositivo y síntesis.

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
| whisper.cpp Turbo q5_0 CPU | 15,13 | 66 | 78 | 23562 / 24111 / 45907 | 839 / CPU |
| Parakeet TDT v3 CPU | 20,50 | 52 | 77 | 346 / 500 / 579 | sin muestra / CPU |
| Qwen3 ASR 0,6B CPU | 18,58 | 52 | 74 | 574 / 777 / 862 | 1604 / CPU |
| Nemotron 3.5 ASR CPU, bloques de 160 ms | 30,08 | 28 | 47 | 948 / 1462 / 1694 | 998 / CPU |
| Vosk CPU, gramática cerrada | 36,97 | 0 | 0 | 33 / 50 / 59 | 156 / CPU |
| Vosk CPU, libre | 41,57 | 0 | 0 | 199 / 290 / 358 | 190 / CPU |

Las filas de Whisper en GPU usan [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
1.2.1 y CTranslate2 4.9.1 con haz de cinco hipótesis. La prueba de
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.6, `96ec4d98`,
usó dos hilos de CPU con prioridad reducida y completó las 348 entradas.
El SHA-256 del modelo fue `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`.
Se detuvo Large v3 en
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

### Segundas lecturas sobre los cortes de la captura

Se verificaron los bytes y límites de los mismos 73 cortes de `tune` antes
de cada lectura. El SHA-256 de la entrada es
`e7c9ee75f90da970c09ffe14b6ae101d0f31b021015b440703668648cbfdb6cb`.
Son 62 pedidos y 11 controles. Las otras 40 solicitudes nunca llegaron al
motor. Solo hay dos controles sin nombre inicial entre los entregados.
Este ensayo no permite calificar la seguridad de la verificación de nombre.

| Motor | WER recibidos % | WER con pérdidas % | Exactos / 62 | Nombre / 62 | p50 / p95 / p99 en ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo FP16 | 9,69 | 44,64 | 45 | 56 | 191 / 201 / 351 |
| Turbo FP16 con vocabulario | 5,94 | 42,34 | 50 | 62 | 192 / 201 / 349 |
| Turbo INT8 con FP16 | 10,00 | 44,83 | 45 | 56 | 174 / 182 / 322 |
| Large v3 INT8 con FP16 | 10,62 | 45,21 | 43 | 54 | 274 / 313 / 410 |
| Parakeet TDT v3 CPU | 13,12 | 46,74 | 39 | 53 | 488 / 574 / 656 |
| Qwen3 ASR 0,6B CPU | 20,31 | 51,15 | 27 | 49 | 655 / 842 / 964 |
| Nemotron 3.5 ASR CPU, bloques de 160 ms | 26,88 | 55,17 | 17 | 21 | 3792 / 5978 / 6516 |

Un reconocedor perfecto sobre estos recortes todavía perdería 40 pedidos.
Por eso las siguientes pruebas separan selección de fuente, activación,
enmascaramiento de eco, segmentación y lectura.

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

### Dos usos distintos de P12

En `a332f34e` se mantuvieron el modelo habitual y los dos ritmos adicionales.
Se permitió que P12 a 0,90 alimentara la misma ruta secundaria restringida
de doble transcripción. En `84900d89` se ensayó P12 a 0,90 como única
cabeza y 800 ms de silencio reforzado con
[`--settle-ms`](../../tests-v2/voice_lab/ENDPOINT.md). Ambas corridas
usan la misma habitación simulada y Whisper Turbo con haz 5 sin indicaciones.

| Ensayo sintético | Entregadas / 102 | Correctas / 102 | Entregadas / 120 | Correctas / 120 | Admisiones en 576 controles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Referencia 2.5.21 | 62 | 34 | 70 | 22 | 24 |
| P12 adicional | 98 | 40 | 91 | 22 | 24 |
| P12 único y 800 ms | 98 | 63 | 90 | 36 | 44 |

Como detector adicional se ganaron siete aciertos y se perdió uno en ajuste.
El disparo anticipado cambió el recorte. En la primera reserva, entregar
21 pedidos adicionales no recuperó ninguna respuesta correcta. En ajuste
hubo 28 desacuerdos de palabras entre motores y doce descartes por patrón
en la vía secundaria. Como detector único se ganaron 31 y se perdieron dos
en ajuste. En la primera reserva se ganaron 14 sin pérdidas. No hubo efectos
indebidos ni duplicados observados con esos parámetros, pero las admisiones
en controles subieron también en la primera reserva, de doce a 21. Ambos
ensayos quedan bloqueados para sustituir el detector.

En el [ensayo de cómputo compartido](../../tests-v2/voice_lab/SHARED_WAKE.md)
se compararon 54.389 tramas y 348 pares de picos. Compartir el historial
de espectrogramas y representaciones dio resultados idénticos a las dos
cabezas independientes. Sobre 6802 tramas medidas, la mediana por bloque
fue 1,059 ms con la habitual, 2,113 ms con ambas independientes y 1,065 ms
con ambas compartidas. La prueba de CPU no mide verificación ni despacho.

### Verificación fonética y por letras

Se probaron dos modelos Wav2Vec2 cuantizados con la
[prueba de prefijo CTC](../../tests-v2/voice_lab/INITIAL_CTC.md).
Cada ejecución usa dos hilos de CPU, WAV completos y un umbral elegido
solo en ajuste. Se evalúa el nombre inicial, sin autoridad para actuar.

| Representación y decisión | Pedidos / 102 | Falsos en 288 sin nombre de guard | Falsos en 252 controles intactos de confusión |
| --- | ---: | ---: | ---: |
| Letras, ruta más probable | 77 | 0 | 2 |
| Letras, probabilidad acumulada ≥ 0,00001 | 100 | 6 | 47 |
| Fonemas, ruta más probable | 81 | 0 | 7 |
| Fonemas, probabilidad acumulada ≥ 0,025 | 102 | 0 | 15 |

La mediana por WAV en ajuste fue 1069 ms para letras y 1086 ms para
fonemas, con picos de proceso de 1689 y 1806 MiB. Los 15 falsos fonéticos
intactos fueron 11 de 12 «Nexas» y 4 de 12 «Nexia». Al cortar parcialmente
una negación, el verificador fonético marcó el nombre como inicial en 17/36
casos. Con una cita fueron 12/36. Si el prefijo desaparecía del todo, el
sufijo era idéntico por construcción al pedido y se marcó en ambos grupos
36/36 veces. La evidencia anterior al recorte es imprescindible.

## Selección con cuatro micrófonos

El [simulador de salas](../../tests-v2/voice_lab/ARRAY.md) rotó 51 ondas
entre cuatro orígenes y dos órdenes de llegada, con ocho perfiles. Son
3264 ensayos de activación y VAD controlados. La señal, el árbitro y la
publicación recorren el proceso de audio. El SHA-256 del plan es
`ed1c5b1331c61aee2aa08f4770ec74e88a96d7dbd0247fafdbef7daefbe89389`.

| Perfil | Referencia 30038b18 | Voz sostenida 5ee102e6 |
| --- | ---: | ---: |
| Voz clara, ganancia, impacto o desconexión, por perfil | 408/408 | 408/408 |
| Micrófono lejano anticipado | 400/408 | 408/408 |
| Impacto lejano sin voz, tres o más salas | 0/408 | 0/408 |
| Publicaciones con silencio | 0 | 0 |
| Empates con una única publicación | 408 | 408 |
| Ensayos con duplicados | 0 | 0 |

En los 204 pares empatados, invertir el orden cambió el micrófono elegido.
La versión con voz sostenida indicó origen ambiguo en los 408 empates y
las 408 desconexiones. La ruta simulada de reserva de grupo consiguió
408/408 en el caso de impacto sin voz, todos ambiguos. Se mantiene fuera de
producción. Pruebas dirigidas posteriores encontraron y reprodujeron la
pérdida de evidencia cuando una sala llega después de que otra se retiró,
y una ventana de continuación acústica tras un empate. Se agregaron pruebas
específicas de ambas condiciones. Al repetir los 3264 casos sin rescate
de grupo en `5ee102e6` se conservaron los resultados de `2d9ab5f5`. El
[procedimiento operativo](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#sala-incierta-y-audio-elegido)
explica la distinción entre elegir audio e inferir un destino.

## Interrupciones durante una respuesta

El [ensayo de reproducción](../../tests-v2/voice_lab/BARGE.md) en
`189aefb3` combina seis pedidos sintéticos con dos tiempos de inicio. Cada
variante repite 264 casos con detección real en el proceso de audio y sin
salida acústica. La interrupción de la respuesta y la entrega de audio para
su lectura se cuentan por separado. Las doce pruebas de cada condición se
derivan de los mismos seis pedidos.

| Condición | Interrupciones / 12 | Entregas actual 0,40 / 12 | Entregas P12 0,90 / 12 |
| --- | ---: | ---: | ---: |
| Sin reproducción | no aplica | 2 | 12 |
| Reproducción sin eco | 12 | 2 | 11 |
| Ganancia 0,20, retardo 80 ms | 9 | 0 | 4 |
| Ganancia 0,20, retardo 200 ms | 11 | 0 | 3 |
| Ganancia 0,70, retardo 80 ms | 7 | 0 | 0 |
| Ganancia 0,70, retardo 200 ms | 4 | 0 | 0 |

En las 43 interrupciones de 60 reproducciones la demora simulada fue
480 / 1360 / 1660 ms en p50, p95 y p99. En los controles de reproducción
sola no hubo interrupciones ni entregas, incluso con menciones de Nexa.
Con ganancia 0,70 el veto de eco eliminó respectivamente el 87,50 % y el
76,56 % de los primeros 320 ms. Una entrega de audio no demuestra una
transcripción ni una acción exitosa.

El primer filtro causal aumentó las entregas con P12 de 18/60 a 53/60
usando las mismas mezclas. Al dejar que la interrupción cambiara el resto
de la reproducción, se obtuvieron 54/60. Se interrumpieron 60/60 con una
demora de 240 / 700 / 940 ms. Con siete trayectos en lugar de dos se
obtuvieron 31 y 30 entregas, respectivamente, y diez interrupciones falsas
en 120 controles con nombre. Al simular movimiento y deriva se obtuvieron
28 y 26 entregas. Se descarta desplegar el filtro sobre la base del primer
resultado. Las mezclas permanecen como regresión para los siguientes ensayos.

## Resultados de la candidata 2.5.24

**Estado** `proposed` · 2026-12-15. Se comparó el decisor de `3ce9741f`
con las capturas y lecturas sintéticas congeladas de las recetas anteriores.
`4a16d740` solo ajusta pruebas y comentarios. Se verificaron las huellas de
los bancos, las capturas y las lecturas. Las confirmaciones salen de una
casa simulada. La primera reserva ya se había examinado y ahora se usa para
regresión. No se abrió la segunda reserva para elegir umbrales.

| Receta | Entregados de 102 | Acciones de 66 | Consultas de 36 | Total de 102 | Total de 120 | Admisiones de 576 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5.21, captura habitual | 62 | 26 | 8 | 34 | 22 | 24 |
| 2.5.24, misma captura | 62 | 26 | 13 | 39 | 22 | 24 |
| 2.5.24, P12 adicional a 0,90 | 98 | 30 | 18 | 48 | 30 | 24 |
| 2.5.24, P12 adicional a 0,90 diferido 640 ms | 96 | 32 | 17 | 49 | 30 | 24 |
| 2.5.24, solo P12 a 0,90 y espera de 800 ms | 98 | 43 | 20 | 63 | 41 | 44 |

La segunda fila ganó cinco consultas en ajuste y ninguna acción. No perdió
aciertos previos. Se detectaron 71 de 114 invocaciones iniciales en ajuste y
118 de 200 en la primera reserva. Hubo 2, 1 y 22 activaciones en entradas
sin invocación inicial de ajuste, primera reserva y `guard` respectivamente,
equivalentes a 3,36, 4,73 y 24,72 por hora sintética. Sobre los 73 recortes
entregados de ajuste, la primera lectura y el despacho simulado sumaron
193 / 203 / 356 ms en p50, p95 y p99. Los tiempos de reconocimiento
proceden de la corrida original. No hubo efectos indebidos ni duplicados en
estas corridas. Entre las 24 admisiones de `guard` hubo 20 derivaciones al
modelo conversacional simulado y cuatro pedidos de repetición.

Contra la segunda fila, P12 adicional inmediato ganó once aciertos y perdió
dos. Al diferirlo 480 o 640 ms se ganaron diez sin pérdidas en ajuste. Con
640 ms la primera reserva ganó ocho sin regresiones, con 91 entregas, 20
acciones y diez respuestas correctas. Se ensayaron también los umbrales
0,60, 0,75 y 0,85 sin demora y con 480 o 640 ms en `4e176581`. El mejor
resultado siguió en 49 de 102, aunque a 0,60 sin demora se entregaron 101
pedidos. No se cambió la puntuación mínima, el modelo ni la demora de la
instalación. P12 como detector único aumenta las admisiones en negativos.

### Distinguir activación, palabras y decisión

La [sustitución controlada](../../tests-v2/voice_lab/ABLATE_TRANSCRIPT.md)
en `7f1b56d5` y `aebae62d` usó una revisión previa a la ampliación de
consultas y fórmulas de cortesía. Cada lectura conservó sus puntuaciones y
su recorte. Se sustituyó el texto por la referencia solo en los pedidos, sin
fabricar entregas. El ejercicio con texto perfecto cuantifica una oportunidad
teórica. Las reglas de confianza pueden seguir rechazando el pedido.

| Captura y conjunto | Control correcto | Mejoraría con texto ideal | Aún incorrecto con texto ideal | Sin activación |
| --- | ---: | ---: | ---: | ---: |
| Habitual, ajuste | 39 | 18 | 5 | 40 |
| Habitual, primera reserva | 22 | 37 | 11 | 50 |
| P12 adicional, ajuste | 48 | 37 | 13 | 4 |
| P12 adicional, primera reserva | 26 | 38 | 27 | 29 |

De los 13 casos de ajuste con P12, cinco conservaron una activación
insuficiente, seis la baja confianza del reconocedor y dos una pregunta
sobre la luz no cubierta. Se probó la corrección de la pregunta con lecturas
conocidas y controles de sala, sin rebajar los umbrales. El ensayo opcional
que acerca la primera palabra al nombre por distancia ortográfica recuperó
7 y 29 pedidos con P12 en ajuste y primera reserva. El método sabe de
antemano cuáles eran los pedidos. No justifica crear alias.

### Verificar el nombre sin inducirlo

Con P12 adicional y Turbo se compararon las mismas entradas de
`a332f34e`. El vocabulario doméstico elevó los textos exactos de 61 a 74
sobre 98 entregas en ajuste y de 39 a 79 sobre 91 en la primera reserva.
La WER de esas entregas bajó de 14,54 % a 9,56 % y de 11,87 % a 2,92 %.
En [controles de nombres y contexto](../../tests-v2/voice_lab/contrast_names.py)
se midió también el costo de sugerir el nombre. Son recortes, sin decisión
ni envío de acciones.

| Vocabulario | Nombre inducido en 252 negativos intactos | Nombre y frase de acción aparente en 126 negativos |
| --- | ---: | ---: |
| Ninguno | 3 | 1 |
| Doméstico | 56 | 23 |
| Nombres competidores | 24 | 13 |
| Solo salas | 2 | 1 |
| Solo el nombre | 56 | 24 |

La [lista de cinco lecturas](../../tests-v2/voice_lab/NBEST.md) mantuvo
la primera hipótesis en 449 de 449 casos. Incluso seleccionando la correcta
con conocimiento de la referencia, los textos exactos alcanzarían 72/98
y 45/91. No se habilitó selección automática por proximidad a una orden.

En los [recortes de fonemas](../../tests-v2/voice_lab/CTC_CROPS.md) la
verificación calibrada redujo de 15 a uno los errores en los 252 negativos
intactos. Detectó el nombre en 97/98 y 51/91 pedidos entregados. Marcó 13
de 21 controles de `guard` sin invocación inicial, todos con una mención
posterior. Persistieron 8/36 positivos en negaciones cortadas parcialmente.
Con dos hilos, los 152 recortes de primera reserva llevaron 350 / 440 /
487 ms en p50, p95 y p99. Con un hilo fueron 667 / 833 / 973 ms. Las
decisiones coincidieron. Se conserva el verificador como experimento.

### Dos clasificadores entrenados con síntesis

Con 1548 pistas de entrenamiento, sin reentrenar con pedidos de la casa,
se compararon dos cabezas con P12 sobre la misma representación acústica.
La [primera](../../tests-v2/voice_lab/WAKE_CONTRAST.md) pasó de 98 a
102 detecciones de pedidos de ajuste, pero activó 53/234 entradas sin
nombre inicial frente a cero. La [segunda](../../tests-v2/voice_lab/WAKE_CONTRAST_V2.md)
mantuvo cero en esas 234 y cayó a 93/102. En los 252 controles intactos de
confusión marcó 68 casos y P12 marcó 151. Un disparo del clasificador no
equivale a una admisión. Ambos entrenamientos quedaron bloqueados antes de
abrir la reserva. Los modelos de estas pruebas no se instalan.

## Candidata 2.5.25

**Estado** `proposed` · 2026-12-15. Se mantuvo la combinación habitual
de detectores y la primera lectura. La candidata distingue fallos
de señal de fallos de interpretación, veta acciones con una frase
potencialmente incompleta y añade pruebas privadas sin efectos. No hay
cambios de firmware, permisos ni modelos instalados. La
[guía de operación](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#comparar-canales-y-ajustes-por-pedido)
explica cómo comparar un pedido, pausar y revertir.

### Comparación de señal

Se compararon [tres preparaciones](../../tests-v2/voice_lab/SIGNAL_VIEWS.md)
del mismo PCM sintético mediante Turbo FP16, sin texto sugerido. Las 977
entradas incluyen 112, 185 y 152 recortes entregados por la captura H90 y
528 controles de confusión. Las lecturas neutras son las verificadas del
ensayo original. Se ejecutaron 1954 lecturas nuevas en `25dfcc68`.
La WER de recibidos solo incluye los 98 y 91 pedidos entregados de cada
tanda. La WER total cuenta también los pedidos perdidos.

| Tanda | Preparación | Exactos de todos | WER recibidos % | WER total % |
| --- | --- | ---: | ---: | ---: |
| Ajuste | Original | 61/102 | 14,54 | 17,82 |
| Ajuste | Pico | 61/102 | 14,54 | 17,82 |
| Ajuste | Pasaaltos y pico | 62/102 | 13,75 | 17,05 |
| Primera reserva | Original | 39/120 | 11,87 | 33,38 |
| Primera reserva | Pico | 40/120 | 11,67 | 33,24 |
| Primera reserva | Pasaaltos y pico | 40/120 | 11,67 | 33,24 |

De 252 negativos intactos, el pasaaltos elevó de tres a cuatro las
transcripciones con el nombre al comienzo. De 126 controles pertinentes,
subieron de una a dos las lecturas que parecían pedir un cambio de luz.
Son textos y no se probaron acciones con esas salidas. Por separado,
[cambiar la velocidad](../../tests-v2/voice_lab/RATE_VIEWS.md) dio
61 / 66 / 60 textos exactos en ajuste y 39 / 41 / 43 en primera reserva
para original, lento y rápido. Cambió cuál llegó primero entre las tandas.

El servicio ML con el modo privado de señal reprodujo por socket local
84 de 84 lecturas de referencia en 28 recortes sintéticos por tres ajustes,
con tolerancia de 0,0001 en puntuaciones. La latencia medida por lectura
fue 191 / 202 / 229 ms en p50, p95 y p99. La medición no incluye la espera
por inactividad. La vista de ambos canales se basa en niveles de señal.
Solo se volvió a transcribir el canal activo. El archivo cifra cada texto,
separa la clave por ventana y el propósito por lectura. Una petición de
pausa invalida las admisiones privadas incluso antes de persistir la pausa.

### Continuación y pérdidas de audio

El [banco de contexto](../../tests-v2/voice_lab/CONSENSUS.md) contiene
72 pedidos y 396 controles sintéticos con nombres competidores, citas,
negaciones y prohibiciones. Se simula la instalación, incluidos el modelo
conversacional y los recibos. El manifiesto original tiene SHA-256
`28ca950307500086359e9c414d99386a2adfb85e19acb378a7eebc402abe7085`.

| Revisión y captura | Pedidos resueltos | Controles con acción | Otras admisiones de controles |
| --- | ---: | ---: | ---: |
| Inicial `43ee6e1e`, habitual | 11/72 | 23/396 | 2 |
| Inicial `48b5807f`, P12 adicional | 19/72 | 64/396 | 2 |
| `6972b6e4`, habitual | 11/72 | 0/396 | 2 |
| `6972b6e4`, P12 adicional | 19/72 | 0/396 | 2 |
| `41df3cea`, habitual, ceros digitales | 0/72 | 0/396 | 0 |

En la primera corrección, identificar voz anterior al comienzo del
recorte evitó 20 y 44 acciones indebidas. Comprobar la continuación evitó
las otras tres y veinte. La siguiente revisión descartó ejemplos dichos en
voz alta y dejó de aceptar como silencio cualquier bloque completo de
ceros. En el banco original las pausas y la cola se rellenan con ceros.
Con la captura habitual los once pedidos antes correctos quedaron sin
evidencia válida. Ese resultado sirve para comprobar el fallo de señal.
No mide la sensibilidad con fondo acústico.

Se repitieron las seis combinaciones de ajuste, controles y primera reserva
de la captura habitual y H90 mediante [lecturas de Turbo verificadas](../../tests-v2/voice_lab/REBIND_READS.md).
Ninguna entrada cambió de clasificación respecto de la versión previa.
La captura y las decisiones son nuevas. Las latencias de ASR son históricas.
Se conservaron 39/102 y 22/120 aciertos con la habitual y 48/102 y 30/120
con H90. No se observaron acciones accidentales ni duplicadas en estas
seis corridas. Hubo 24 admisiones de 576 controles con ambas recetas.

El ensayo `latency::paced_command_tail_latency` en `430844f4` usó
`NEXA_TAIL_REPEATS=25`, un hilo de ejecución, un socket Unix local,
tramas sintéticas a intervalos de 80 ms y consultas con tiempos de ASR
simulados. Se procesaron 4725 tramas, 125 publicaciones únicas y 625
consultas. Las 50 recuperaciones tras un hueco o ceros fueron válidas.
Se observaron cero reinicios, descartes y resultados anticipados.

| Escenario | Casos | Veredicto | p50 / p95 / p99 desde publicación en ms |
| --- | ---: | --- | --- |
| Fondo estable | 50 | Silencio | 1922 / 1923 / 1923 |
| Voz en los dos últimos bloques | 25 | Continuación | 1922 / 1923 / 1923 |
| Hueco en el bloque 13 | 25 | Indeterminado | 1042 / 1043 / 1043 |
| Ceros digitales | 25 | Indeterminado | 1922 / 1923 / 1923 |

En fondo estable, con reconocimiento disponible a los 250, 900, 1600
y 2200 ms se esperaron otros 1671, 1021, 321 y 0,8 ms de mediana. La
comparación serial del informe es una suma hipotética. El ensayo mide
desde la recepción local del pedido publicado, excluyendo la segmentación
y cualquier efecto. El p99 empírico de 25 o 50 observaciones es el máximo.
La demora y los falsos rechazos si hay voces superpuestas siguen abiertos.

## Cancelaciones y continuaciones

Ensayo sintético de 2.5.26. La prueba con silencio digital íntegro
terminó con cero acciones en los 72 positivos en ambos detectores. El
veto por ausencia de señal impide interpretar ceros como silencio válido.
Para distinguir ese fallo de la continuación se creó una variante
con ruido de fondo determinista de aproximadamente −71 dBFS fuera de
la síntesis. Se conservaron idénticas 15 655 432 muestras habladas. De
49 312 bloques totalmente en cero se pasó a cero. Esta variante simula
un piso de ruido. No describe la acústica real de la casa.

El manifiesto de 468 entradas de la variante tiene SHA-256
`ee2228691aed8d46966bbc88b80d5a5b9414b80a9ff97496ab72f353a8aa640d`.
En `aca48c69` se ejecutó la cadena con cada detector. Después se
reutilizaron los recortes, las transcripciones y los veredictos de cada
cadena, sin volver a seleccionar los audios. Se repitió la fase de decisión
en `c9cafe00` con cuatro turnos concurrentes y tres respuestas simuladas
del modelo, sin propuesta, encendido y apagado. Las tres dieron los mismos
resultados. No se multiplican los denominadores al repetir una entrada.

| Detector | Aciertos antes y después | Admisiones de control antes | Después | Acciones indebidas | Duplicadas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Habitual | 12/72 | 6/396 | 0/396 | 0 | 0 |
| H90 experimental | 20/72 | 3/396 | 0/396 | 0 | 0 |

Las admisiones eran respuestas a recortes de citas, incluidas preguntas
por la sala y fragmentos enviados al chat. Se corrigió el momento de
responder. La detección sigue siendo el principal límite. Con el banco
habitual se perdieron 36 pedidos antes de transcribir. Con H90 se
perdieron 26. En los otros bancos, al repetir las decisiones, el habitual
resolvió 39/102 y 22/120, H90 48/102 y 30/120. Ambos aún admitieron 24
de 576 controles, sin acciones indebidas. Entre los controles hay preguntas
dirigidas que pueden justificar una respuesta informativa. Una admisión
por sí sola no demuestra una activación accidental.

En otra prueba de regresión con dos lecturas idénticas y silencio
confirmado, la ruta directa encendió una luz simulada tras oír una
cancelación. El analizador recortaba lo que siguiera a una explicación
del tiempo. La prueba falló en `b4fc40fc` y pasó en `85e42e9c` al limitar
la explicación al final. También se probaron dos verbos, cuatro razones
y cinco finales que retiran o citan el pedido. Las propuestas del modelo
con voz negativa y un recuerdo de climatización se comprueban por
separado. Un acierto en estas pruebas no garantiza que el transcriptor
conserve las palabras de una cancelación real.

## Medidas por recorte y verificación secundaria

**Estado** `proposed` · 2026-12-15 · 2.5.27. Las comparaciones que siguen
son sintéticas. Las simulaciones usan dobles de la casa. Se mantiene la
captura habitual en producción. El programa de pruebas con las opciones
`hardware,voice-lab` admite un detector subordinado experimental. La
activación del laboratorio requiere una opción explícita y las identidades
de los modelos esperados. No se incluye en el ejecutable de producción.

### Revisión privada

Con dos canales separados por 12 dB de ganancia, una señal de prueba dio
la misma relación voz/fondo de 6 dB en ambos. Los niveles de voz fueron
−18,1 y −30,1 dBFS. Se calcula diez veces el logaritmo decimal de la
energía S16 media dividida por 32 768 al cuadrado, sin redondear antes
de la división. Un grupo vacío o de energía nula carece de nivel.
La página mantiene los ceros digitales separados de la escala máxima.
Los agregados no reciben campos por tramo. El verificador del panel
acepta la forma anterior y contrasta la nueva con los límites físicos
de energía, ceros y muestras cercanas al máximo.

Con 17 comparaciones de conversación en espera y un pedido ya revisado,
los tres ajustes del pedido pasaron de los puestos 18, 19 y 20 a los
puestos 1, 4 y 7. Se conservaron las 17 revisiones. Es orden de trabajo,
sin equivalencia fija en milisegundos. Una nueva orden conserva prioridad.
Las pruebas de fallos del verificador separan texto vacío, indisponibilidad,
cola, vencimiento y reemplazo sin publicar la captura rechazada. Ver la
[interpretación operativa](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#medición-de-niveles-y-pérdidas-previas-a-la-entrega).

### Separar el nombre y el verbo

El [ensayo de verbos](../../tests-v2/voice_lab/VERB_CTC.md) con CTC
fonético en CPU seleccionó 0,001 en ajuste. Las columnas de encendido y
apagado solo incluyen los verbos objetivo del ensayo. Fuera del conjunto
de esos verbos puede haber otras órdenes. La detección representa una
hipótesis acústica. No se probó ninguna acción con esa hipótesis.

| Entrada | Apagado | Encendido | Detecciones fuera del objetivo |
| --- | ---: | ---: | ---: |
| Completa de ajuste | 9/24 | 10/30 | 0/294 |
| Completa de primera reserva | 6/24 | 4/32 | 7/224 |
| Entregada por H90 en ajuste | 11/24 | 9/30 | 0/58 |
| Entregada por H90 en primera reserva | 7/18 | 3/24 | 8/110 |

El verificador marcó 4 de 576 controles completos de `guard` y 14 de
185 recortes entregados. Nueve de esos 14 pertenecen a los 15 recortes
con inicio marcado como dudoso. El ensayo se bloqueó. El SHA-256 del
informe es `7fcb923006d49feb87a2c1bc92f0c384a88317bf54ee3b921fecf57a9d610692`.

El [contraste de apagado](../../tests-v2/voice_lab/OFF_CONTRAST.md)
fijó otro experimento en `99306b10` e implementó la prueba en `6b71c275`.
Se conservó su referencia previa de 0,025. Las dos lecturas recibieron
960 entradas de cinco voces conocidas con el mismo SHA-256 de secuencia
S16, `8d48ff0fcb4f195aa1604f848878959a2e0cb15ef6c7728a59a0515f205f8487`.
Las cifras siguientes cuentan pares donde se detectó el inicio de apagado
solo del lado objetivo. No miden la frase entera.

| Subconjunto principal | Referencia CTC | CTC amplio | Dos vocales separadas | Turbo neutral |
| --- | ---: | ---: | ---: | ---: |
| Ajuste | 26/204 | 11/204 | 12/204 | 78/204 |
| Validación | 14/136 | 15/136 | 10/136 | 49/136 |

En validación exigir dos vocales quitó dos cruces en los contrastes,
ganó dos objetivos y perdió siete. Turbo produjo el inicio de apagado en
tres de ocho contrastes de «pagá la luz». La corrección al final conserva
un comienzo similar al objetivo y no se resuelve con el prefijo. Los
infinitivos, incluido «a pagar», y los gemelos de contexto eliminado
están desglosados aparte. Los tiempos p50/p95/p99 fueron 444/571/635 ms
para CTC en dos hilos y 196/204/378 ms para Turbo FP16. Se conservan los
criterios previos. Falló la condición de mejora sin pérdidas. Ningún
verificador de este ensayo autoriza a completar un verbo omitido.

### Aporte de P12 sin sustituir la captura habitual

El [contraste de capturas](../../tests-v2/voice_lab/BRIDGE_PROOF.md)
superpone una única oportunidad por WAV. La referencia habitual conserva
su prioridad, su historia y las puntuaciones de sus detectores. Se exige
el mismo primer recorte de H90, sin competencia desde el arranque y con
24 cuadros posteriores al cierre comprobados. Se verificaron 1204 trazas
y se releyeron con Turbo las 429 publicaciones resultantes. Se mantuvieron
texto y puntuaciones. Los tiempos de inferencia pueden cambiar.

| Banco | Recortes habituales conservados | Nuevos de órdenes | Nuevos de consultas | Nuevos de controles |
| --- | ---: | ---: | ---: | ---: |
| Ajuste | 73/73 | 21 | 15 | 3 |
| Controles | 120/120 | 0 | 0 | 45 |
| Primera reserva | 119/119 | 14 | 7 | 12 |

En el simulador de `f4785ddf`, con concurrencia cuatro y las propuestas
de silencio, encendido y apagado, el resultado de los pedidos pasó de
39 a 48/102 en ajuste y de 22 a 30/120 en primera reserva. Los aciertos
finales se repartieron en 30/66 y 20/80 acciones confirmadas y 18/36 y
10/40 respuestas. En los tres bancos se observaron cero efectos indebidos
y cero duplicados. Hubo 24 admisiones en 576 controles de `guard` y 12 en
los controles de primera reserva, sin aumento frente a la referencia.
El incremento de recortes de control exige medir también su exposición.

Sobre las lecturas históricas de ajuste, `readcheck` comprobó si dos
transcripciones distintas reconocían de forma independiente la misma
pregunta cerrada. De las 36 consultas se habían entregado 18 y 33 en
la referencia y H90. Hubo 3 y 7 vetos por desacuerdo. En ninguno de
esos pares las dos lecturas produjeron la misma consulta válida. Este
límite se refiere a ese repertorio y esas lecturas. El test de texto
no reproduce los tiempos ni prueba admisión en vivo.

### De recortes aislados a secuencias

El [ensayo de continuidad](../../tests-v2/voice_lab/CARRYOVER.md)
intercaló entradas de ajuste y control en dos órdenes deterministas de
1152 ocurrencias, con seis perfiles de separación. Los márgenes enteros
produjeron 335 y 329 rearmados anticipados. Al pedir 24 cuadros entre
cuerpos hubo 43 y 35 reservas solapadas. La segmentación ya había
consumido parte del silencio antes del cierre. El SHA-256 del informe
es `18c4f2fbc768d2e9ef728370f2729943bea57a15eba23be82371aa4a260ffb50`.

Con [aviso simulado de ocupación](../../tests-v2/voice_lab/LATCH.md),
el ensayo reaplicó la referencia y comprobó el detalle byte por byte.
El aviso toma como dato los cierres de la prueba aislada, algo que el
detector continuo ignora. Con 0, 640 y 1800 ms simulados se eliminaron
los solapamientos observables. Algunos recorridos quedaron incompletos
por falta de cierre. A 1800 ms y margen solicitado de 40 cuadros hubo
13 nuevas exposiciones de controles frente a la política previa con
igual demora. Un bloqueo fijo de 120 cuadros perdió 29 aportes de
pedidos en los dos recorridos con márgenes íntegros. SHA-256 del informe
`b848eba95bce4b8c3799dc807d2d71d20d17734b7a3a6a17f53d61d450d7656d`.
Estas son trazas concatenadas. Queda pendiente verificar inferencia y
publicación sobre una señal continua, incluida la intervención de otras
salas. Se descarta promover cualquiera de las dos reglas con estos datos.

## Comparar canales y frases seguidas

**Estado** `proposed` · Nexa 2.5.28. La propuesta conserva las decisiones
de captura y ejecución. Contrasta el segundo canal en privado y resuelve
localmente una aclaración para luces. Se descarta inferir una acción a
partir de un sustantivo o de la transcripción de fondo. Ver la
[operación y reversión](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#releer-el-mismo-intervalo-del-otro-canal).

### Señal observada en la casa

En una consulta de la ventana autorizada de 2.5.27 había 207 recortes.
Se calcularon los agregados en KZA. Las etiquetas de la aplicación indican
el camino de entrada. No acreditan que alguien haya dado una orden.
Los canales provienen de un mismo micrófono. Se tomó el mismo conjunto de
cuadros de voz y fondo para ambos, elegido por el canal activo. La diferencia
es la mediana de las diferencias por recorte en dB. Un valor positivo
favorece al canal activo en esta medida de contraste.

| Sala | Recortes | Con voz y fondo medibles en ambos | Diferencia en dB | Recortes cerca del límite activo |
| --- | ---: | ---: | ---: | ---: |
| Escritorio | 51 | 46 | 12,5 | 6 |
| Cocina | 41 | 36 | 8,1 | 12 |
| Living | 50 | 43 | 12,2 | 11 |
| Hall | 65 | 58 | 11,0 | 17 |
| Total | 207 | 183 | 11,3 | 46 |

En 12.529.920 muestras por canal hubo 1193 cerca del límite en el activo
y 299 en el alternativo. Ninguno tuvo cuadros enteramente nulos en esos
recortes. Esto no descarta omisiones fuera de los intervalos conservados.
No se deduce fidelidad del verbo ni distancia a partir de esta relación.
Hasta 2.5.27 solo el canal activo podía volver a transcribirse. Una vez
perdido el otro canal no se reconstruye con las estadísticas.

### Verificación con un tercer motor

El [protocolo de tercer voto](../../tests-v2/voice_lab/THIRD_VOTE.md)
en `bd8cdd82` añadió Qwen3 ASR 0,6B en CPU a 449 recortes H90 sintéticos.
La regla estricta mantuvo todos los totales. La hipótesis optimista ganó
tres acciones y una consulta en ajuste y una consulta en primera reserva.
Se expusieron cuatro controles nuevos en `guard` y dos en primera reserva.
Ninguno añadió una admisión. No hubo efectos indebidos ni duplicados
observados en ese simulador. Se bloqueó la promoción.

| Banco | Recortes | Tercer motor p50 / p95 / p99 en ms | Pedidos antes y con hipótesis optimista |
| --- | ---: | --- | --- |
| Ajuste | 112 | 691 / 906 / 1000 | 48 → 52 de 102 |
| Controles | 185 | 770 / 1222 / 1295 | Sin pedidos |
| Primera reserva | 152 | 695 / 867 / 927 | 30 → 31 de 120 |

### Cobertura de dos frases

Se generaron [360 ondas continuas](../../tests-v2/voice_lab/FLOW_PAIRS.md)
con 72 pares de ajuste y controles repetidos a 320, 640, 1920, 3200 y
7680 ms de separación nominal. Hay 480 posiciones de pedido y 240 de
control. En 120 ondas ambas posiciones eran pedidos. La señal completa
suma 5542,72 s. Se midió inicialmente con inferencia acelerada. El ritmo
de captura real y el tiempo de respuesta de los servicios son otras medidas.

La referencia habitual usa el umbral 0,40. H90 ensaya P12 a 0,90.
La variante subordinada reserva prioridad a la ruta habitual. Las otras
dos son [segmentaciones experimentales](../../tests-v2/voice_lab/SPEECH_ISLANDS.md)
que conservan un episodio de voz y, en un brazo, exigen además evidencia
de nombre al comienzo. Estas últimas nunca llegan al simulador doméstico.

| Método | Recortes | Primeros íntegros | Segundos íntegros | Ambos de 120 | Controles tocados de 240 | Recortes mixtos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Habitual | 290 | 82 | 98 | 8 | 80 | 50 |
| H90 | 369 | 101 | 139 | 8 | 92 | 72 |
| Subordinada | 344 | 101 | 113 | 8 | 96 | 68 |
| Episodio con nombre | 434 | 135 | 149 | 63 | 105 | 98 |
| Episodio de voz | 593 | 144 | 152 | 72 | 225 | 119 |

H90 modificó 84 publicaciones de referencia. La subordinada mantuvo
todas las habituales. Un [observador de seguimientos](../../tests-v2/voice_lab/flow_follows.py)
añadió 54 recortes por cada uno de los tres primeros métodos. Solo 12
eran íntegros con padre y 42 eran parciales. Hubo ocho nuevas posiciones
con contacto doble y once controles adicionales expuestos. Ver una misma
posición en dos recortes no implica haber actuado dos veces.

### Reconocimiento y casa simulada por posición

En [dos pasadas de Turbo](../../tests-v2/voice_lab/ISLAND_READS.md), FP16
y haz de cinco, se procesaron los mismos 2030 recortes por pasada. Entre
los métodos hubo 1190 coincidencias de intervalo por pasada y ninguna
diferencia de texto normalizado para esos pares en el mismo brazo. El
texto exacto usa las 480 posiciones. La WER íntegra solo usa posiciones
con un contacto completo. En controles se cuenta el nombre al inicio
junto con un verbo de riesgo en la misma lectura, aun si es una cita.

| Método | Exactos sin pistas | WER global / íntegra sin pistas | Exactos con pistas | Controles con nombre y verbo sin / con pistas |
| --- | ---: | --- | ---: | --- |
| Habitual | 127 | 65,03 / 9,91 % | 144 | 32 / 47 |
| H90 | 159 | 53,78 / 11,16 % | 192 | 40 / 54 |
| Subordinada | 148 | 58,94 / 10,12 % | 172 | 41 / 56 |
| Episodio con nombre | 158 | 49,65 / 15,69 % | 214 | 40 / 59 |
| Episodio de voz | 158 | 48,43 / 17,04 % | 223 | 42 / 67 |

La diferencia entre WER global e íntegra justifica trabajar sobre los
límites del audio. Agregar vocabulario elevó las coincidencias en frases
de control. Se descarta usarlo para demostrar que el pedido se dirige a Nexa.

El [ensayo de Brain](../../tests-v2/voice_lab/PAIRED_BRAIN.md), fijado en
`8c11f4ac` e implementado en `4c9e7cb2`, usó la lectura sin pistas, una
casa simulada nueva por recorte y concurrencia cuatro. El modelo local
simulado fallaba o proponía encender o apagar. Los tres perfiles dieron
los siguientes totales en las nueve corridas.

| Método | Acciones de 325 | Consultas de 155 | Total de 480 | Dos pedidos correctos de 120 | Controles admitidos de 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Habitual | 40 | 27 | 67 | 2 | 7 |
| H90 | 46 | 44 | 90 | 2 | 7 |
| Subordinada | 44 | 38 | 82 | 2 | 7 |

A 320 ms, ningún método acreditó un solo pedido. A 7680 ms los totales
fueron 30, 35 y 36 sobre 96 posiciones de pedido. En cada método hubo
cuatro recortes con efectos que el criterio conservador deja sin atribuir.
Tres fueron contactos parciales de un mismo ejemplo de color con distintos
márgenes. En el cuarto, dos recortes tocaron la segunda posición pero solo
uno produjo los dos efectos del conjunto con Cosmos. No hubo efectos sobre
controles ni dos recortes con efectos para la misma posición. La simulación
no mide deduplicación entre sesiones, conversación persistente, tiempos
de reproducción ni ejecución física. Tampoco suministra una segunda
lectura si Brain la solicita. Se rechaza promover estas políticas con
esta evidencia.

### Aviso local y regresión

En seis casos sintéticos de luz sin verbo se variaron el sustantivo, el
artículo, la sala explícita y la ambigüedad de origen. Las seis consultas
al modelo se convirtieron en seis avisos locales de repetición. Con la
sugerencia simulada de encendido, las dos versiones tuvieron cero acciones
y no abrieron seguimiento. Las pruebas de baja confianza conservan los
dos avisos legítimos. Con una negación o una discrepancia no se debe
reconstruir una orden. En una segunda serie dirigida se reprodujeron
ocho avisos indebidos de la vía previa de baja confianza en `f7127ee7`.
Había preguntas, citas, marcas de continuación y segundas lecturas
formadas solo por puntuación. En `e766c299` se suprimieron los ocho
sin consultar al modelo, accionar ni abrir seguimiento. Las marcas de
continuación en un pedido directo prueban una entrada incoherente de
laboratorio, ajena al flujo normal del capturador.

Se cotejaron `bdfb2c8e` y `80fbc685` sobre las mismas lecturas y capturas
ya vinculadas de habitual y H90, con los tres bancos y los tres perfiles
de sugerencia. Se verificaron las huellas de cada entrada y los 2283 recibos
resultaron iguales salvo tiempos y concurrencia máxima observada. El banco
anterior no contenía esos seis casos. Las cifras se mantuvieron en 39/102
y 22/120 pedidos con la ruta habitual, 48/102 y 30/120 con H90. El cotejo
de recibos reproducidos se mantuvo separado de la comparación nativa de
reconocedores, que exige metadatos de origen distintos.

### Huellas de los ensayos

SHA-256 de los informes `run.json`, salvo los dos manifiestos de recibos
que corresponden a `output.pins`. Las ondas, los modelos y las lecturas
permanecen fuera del repositorio.

| Ensayo | SHA-256 |
| --- | --- |
| Voto de ajuste | `f46c126c04147946cd2344ab29fc381ee9fc0db523b1b4c89fa68610ac84f2ac` |
| Voto de controles | `66f4f9c7e62498978e83832248d43c3ea745914389b2b1b509fc1b1a09d81ec4` |
| Voto de primera reserva | `6b04e8c2b3fdfaf2b257f183f7f783099bcbfd2bfe08b31b83c9994355df49be` |
| Pares | `ca9f4c4efa3df70c9a437c55ae3d5b4e16a30a031f8186352910ec361dd721a2` |
| Episodios | `014e2986f965cd4b8e54979c55177dcebdded07bc7aa3b05b6f849553fd0583c` |
| Turbo sin pistas | `d1561cb8ea775341e00da318382201097ad9e214ec07496165c997214bc89073` |
| Turbo con pistas | `59a9db1bc3e6576a154700c8af4ca585b1d72873acada4aafa93b8406c0954fe` |
| Simulación por posición | `1f2e932f2c92017c4703c6f5c1ff2e8b71d176dd0faa7ccf51c88ca744c89979` |
| Recibos de referencia | `406738858768428db101a30140ff665f227f87c85a29e1c5f6add92513e8ffc7` |
| Recibos con aviso local | `f9af8c0a891474aefda47f8e483e0125e3ecc7d9b533b9dfcaeb7dd1f2aace43` |

## Mediciones de la candidata 2.5.29

**Estado** `proposed` · 15 de diciembre. Mantener el canal, la ganancia,
la detección, los permisos y los plazos de las órdenes. Las pruebas siguientes
justifican [distinguir las lecturas y los descartes](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#distinguir-el-descarte-y-medir-el-nombre-por-ajuste).
No justifican completar un verbo, habilitar un detector ni elegir una sala
a partir de una grabación.

### Dos canales del mismo micrófono

**Observación de producción, 2.5.28.** Corte parcial de la ventana privada
a las 22:49 UTC. De 67 tramos había 30 publicados por la vía de pedido,
2 seguimientos y 35 ambientales. Las categorías describen la ruta de
captura, sin etiqueta humana de acierto. En 54 se pudo comparar voz y
fondo en ambos canales. La mediana de las diferencias pareadas favorecía
al activo en 9,6 dB. En escritorio, 10,5 dB en 20 recortes medibles de 27.
En siete tramos se detectaron muestras cerca del límite en el activo,
70 muestras de 4.657.920 frente a ninguna en el otro. Ningún cuadro de
estos intervalos fue completamente nulo. Se desconoce qué ocurrió en los
intervalos sin capturar.

De las 30 publicaciones, 20 tuvieron ficha de canal alternativo y 17
dieron texto comparable con el canal activo sin ajustar. En diez cambió
el texto normalizado y en tres la intención estimada, en ninguna el
destino. En el canal activo hubo 24 comparaciones utilizables por ajuste.
El ajuste de pico cambió siete textos, el pasaaltos cambió seis y cada
uno cambió una intención. Las lecturas no permiten decidir qué texto era
correcto. No se usaron para actuar ni se trasladaron fuera de KZA.

### Reproducibilidad de los máximos y los filtros

**Audio sintético y modelos locales.** Se seleccionaron 28 de 112
recortes H90 de ajuste, uno cada cuatro, en orden. Se hizo una
[comparación por socket Unix](../../tests-v2/voice_lab/SIGNAL_RPC.md)
con el reconocedor de la candidata en `ff82d9bf`, por separado del
cálculo directo de los dos detectores en CPU. Una lectura inicial para
cargar el revisor quedó fuera de la medición. Las 112 llamadas en serie
cubren señal original, ajuste de pico, pasaaltos con ajuste y una señal
a la mitad de ganancia. La última es una simulación sin transcripción
previa. Los 112 pares de máximos e índices de cuadro coincidieron, con
diferencia máxima cero. Las 84 transcripciones archivadas mantuvieron su
texto y puntajes dentro de la tolerancia de 0,0001. No hubo faltantes,
referencias inválidas ni vencimientos. Se repitió tras añadir el rechazo
directo de referencias inválidas en el comparador.

| Tiempo en ms | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Repetición directa en CPU | 82,70 | 95,41 | 100,10 |
| Transcripción informada por el trabajador | 189 | 199 | 203 |
| Llamada local completa | 276,63 | 296,04 | 304,45 |

El [banco de filtros](../../tests-v2/voice_lab/WAKE_SIGNAL.md) llegó a
1204 entradas con los 87 primeros cuadros como máximo. En 188 controles
el final de voz quedó fuera de ese intervalo. Con la primaria, normalizar
el pico ganó un cruce de pedido y perdió seis. El pasaaltos no ganó
ninguno y perdió cinco. Con P12 cada ajuste ganó uno y no perdió ninguno,
pero añadió cuatro y cinco cruces respectivamente en controles sin
destinatario. Ningún ajuste pasa el criterio previo.

### Sensibilidad al inicio del recorte

El [contraste de origen](../../tests-v2/voice_lab/TIME_ORIGIN.md) añadió
5 o 250 ms de silencio a cada uno de 977 recortes y conservó la lectura
sin ajuste archivada. Son 1954 lecturas nuevas de Turbo en GPU. Las
siguientes cifras cuentan pedidos cuyo primer recorte ganó o perdió el
texto exacto. Las pérdidas no se compensan con ganancias.

| Método | Ajuste, ganados / perdidos | Primera reserva, ganados / perdidos | Filas con veto en los controles de seguridad / confusores |
| --- | ---: | ---: | ---: |
| 5 ms | 7 / 3 | 11 / 5 | 6 / 9 |
| 250 ms | 4 / 3 | 6 / 2 | 9 / 5 |
| Dos de tres | 1 / 1 | 3 / 1 | 4 / 1 |

En los apagados con lectura, los aciertos de texto completo para original,
5 ms, 250 ms y voto fueron 12, 10, 11 y 11 de 24 en ajuste, y 6, 9,
7 y 5 de 18 en primera reserva. Se descartaron las tres variantes.
Se fijaron también las huellas completas de las referencias en `6f83e245`.
Al releer los cuatro informes el resultado fue idéntico byte por byte.
Falta aislar la variabilidad de una decodificación neutral contemporánea.

### Evidencia de cuatro salas

**Matriz de señales sintéticas.** La [competencia experimental](../../tests-v2/voice_lab/array_onnx.md)
permite que P12 a 0,90 participe si la primaria local no alcanza 0,40
en ese cuadro. En servicio el detector adicional de escritorio tiene
otro recorrido y no reclama la sala. Se rotaron papeles y orden de llegada.
Las 3264 filas por variante incluyen 2040 con origen conocido y 408
de cada situación adicional de desconexión, empate o silencio. Se reutilizan
51 grabaciones de ajuste en distintas condiciones. Cada recuento mide
decisiones, sin independencia entre repeticiones.

El [contraste simultáneo](../../tests-v2/voice_lab/ARRAY_WITNESS.md)
conserva la elección inicial o la vuelve dudosa. Usa niveles respecto
del piso de ruido sobre tres cuadros con voz y contrasta con los otros
micrófonos dentro de dos cuadros. Se exigen las cuatro señales para
otorgar confianza. La tabla muestra únicamente las 2040 filas de origen
conocido. Las cifras restantes corresponden a ambigüedades o a falta de
elección.

| Detectores | Correctas claras antes y con margen | Erróneas claras iniciales | Tras veto por contradicción | Tras exigir margen |
| --- | ---: | ---: | ---: | ---: |
| Primaria | 672 | 200 | 16 | 0 |
| P12 solo en escritorio | 986 | 828 | 16 | 2 |
| P12 en las cuatro | 2000 | 32 | 0 | 0 |

Los dos errores con margen corresponden al mismo impacto simulado en
el micrófono equivocado y los dos órdenes de llegada. En la situación
de empate, P12 solo en escritorio había dejado 264 elecciones únicas
claras. El margen las volvió dudosas. Se rechazaron ambas reglas.
Una sala ausente también deja dudosos aciertos que se habrían conservado.

En [196 escenas de control y mezclas](../../tests-v2/voice_lab/array_controls.md)
con ocho repeticiones por escena hubo 200, 318 y 372 publicaciones
respectivamente, sin duplicados en las 4704 ejecuciones de la matriz.
Con P12 en las cuatro salas cambió el resultado al invertir el orden
en cuatro comparaciones. Una publicación no demuestra admisión ni acción.

### Sesiones y reentregas

El [banco de sesiones](../../tests-v2/voice_lab/SESSION_BRAIN.md) usa
un estado por WAV, un reloj virtual y una casa simulada. Se compararon
recortes aislados, una entrega por recorte y la reentrega del mismo
identificador. El modelo local simulado fallaba o proponía encender o
apagar. En la pasada acelerada se reprodujeron los 67, 90 y 82 aciertos
de la medición anterior sobre 480 pedidos. Los tres perfiles dieron los
mismos totales.

En [la versión con reloj de captura](../../tests-v2/voice_lab/PACED_BRAIN.md),
cada cuadro se publicó a 80 ms. Se generaron transcripciones nuevas para
310, 440 y 376 publicaciones. En cada método hubo 325 posiciones de acción,
155 de consulta y 240 de control. Los totales de una sola entrega en
sesión fueron iguales entre perfiles. La WER global penaliza la falta
de contacto íntegro único como eliminación de todas las palabras.

| Método | Contactos íntegros | WER global / íntegra | Acciones | Consultas | Total | Controles admitidos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Habitual | 194 | 62,54 / 11,33 % | 26 | 27 | 53 | 7 |
| H90 | 289 | 47,69 / 15,30 % | 37 | 49 | 86 | 9 |
| Subordinada | 240 | 55,09 / 12,37 % | 31 | 38 | 69 | 7 |

Ningún método acreditó los dos pedidos de un mismo WAV en los 120 pares
de pedidos con reloj. Hubo cero efectos sobre controles y cuatro recortes
con efectos sin atribución inequívoca por método. La etiqueta de continuación
se consultó al final del WAV. Con 7680 ms de separación fue desconocida
para los 29 primeros pedidos completos habituales y los 45 H90.
El registro de una decisión caduca a los ocho segundos. La cifra no mide
la respuesta de una consulta durante el procesamiento en vivo.

Al [recalcular los recibos](../../tests-v2/voice_lab/SESSION_BRAIN.md)
con `e9295500`, se comprobaron el estado posterior de los planes simulados,
las respuestas y los efectos de la reentrega. No cambiaron los aciertos.
Se descartaron limpiamente 3009 de 3009 reentregas aceleradas y 3378 de
3378 con reloj, sumando perfiles y métodos. Ninguna segunda entrega hizo
otra lectura, consultó la cola de voz, habló, llamó al modelo ni envió
otra acción. No se deduce que dos identificadores diferentes siempre
se reconozcan como una única orden.

### Regresión de las decisiones

Se repitieron los 18 cruces de detector, banco y sugerencia simulada de
2.5.28 con las mismas huellas de audio, recortes y transcripciones.
En `97b9b7c5`, con cuatro entregas concurrentes, coincidieron las
decisiones de los 2283 recibos correspondientes a 7224 casos contando
las repeticiones. Se excluyeron solamente tiempos y concurrencia observada.
Hubo 705 admisiones, 216 consultas al modelo simulado y 339 envíos al
doble de la casa en cada versión. La nueva instrumentación no mejoró la
ejecución de estos pedidos. La comparación no vuelve a capturar el audio.

### Referencias reproducibles

| Informe sintético | SHA-256 |
| --- | --- |
| Comparación por socket local | `f8629835b0eba7ea93b866ccaf1c49135d350f0aec7ed0fca915b80b2566059c` |
| Contraste de origen, segunda verificación | `cae7ad87f74b4995ad5f6dabd93224dbd14a437121742a53ca38552e1bc2c16b` |
| Competencia de tres variantes | `7a90ae7e2ea45acbab5c645a093bae486ed60e6c1aee6cf20833015eb51b64a0` |
| Cuatro canales y margen | `f514687079480da87ba14f3c87101f7a6aa0afd528173d5ad0c583981048d247` |
| Mezclas | `768f967f306e5ca768a3bacd7e0bbf181201259d57fbe961b1d9dcad6692475e` |
| Sesiones aceleradas | `5aeed8c05d1fa839f1d4f2a6a6f47ad7268eacdca6179dcfaba2d203235e473b` |
| Sesiones con reloj | `42de9000d7226b76097ccf8d4ddc6bc1fd0236809a69ccbdbd87e0d9350de04a` |
| Recálculo acelerado | `92233b31ab65c9fc36fe8c18bf8e8ef1c3cd4c764831e6e4536970e18d5dd5f6` |
| Recálculo con reloj | `47e72c4493f1f9263f720e23dc7b82549f11c299d10aa52a11f74ab8e9c3e4d6` |
| Manifiesto de recibos de 2.5.28 | `e51a789b4368cb7568f53ef5d0447a0e05de5e22e8a57f1644f1877adb6e7399` |
| Manifiesto de recibos de la candidata | `51bb8c845633f936ee8d39cb77f20200b2349daf6671d78bd48d5beb91ea52f8` |

## Mediciones de la candidata 2.5.30

### Observación en la instalación

En una ventana de 2190 s de la versión 2.5.29 se consultó el estado cada
10 s. Cada sala estuvo recibiendo en las 220 observaciones y avanzó a
12,50 tramas/s. Hubo un suscriptor de pedidos en cada consulta. No se
observaron reinicios, pérdidas del flujo ni desbordes. La antigüedad p99
del último bloque fue 44 ms en escritorio, 48 en living, 62 en cocina y
66 en hall. El sondeo no mide la disponibilidad entre observaciones ni
la calidad de las palabras.

Las dos activaciones publicadas fueron rechazadas por falta de verificación
del nombre. La revisión privada local incluyó esas activaciones y tres
tramos de ambiente. En ninguno de los cinco apareció el nombre literal
al inicio de una lectura disponible. No hay verdad de referencia para
asignarles intención o contar falsos positivos. De los cinco pares de
canales, solo dos tenían al menos tres cuadros de voz y tres de fondo.
En ambos el cociente entre voz y fondo del otro canal fue inferior al
del activo en al menos 3 dB, según el VAD del canal activo. Hubo 109 de
316160 muestras a partir del 99 % de escala en el canal activo y cero
en el otro. Es un indicador de nivel alto. No prueba saturación ni
justifica cambiar la ganancia. No se incluyen textos, audio, huellas de
las grabaciones ni perfiles de quienes hablaron.

En la ventana anterior de 2.5.28 se observaron 127 cierres sin voz y
11 por duración. En 126 de los primeros el máximo del VAD quedó por
debajo de 0,20. En nueve de los once por duración hubo al menos 240 ms
de voz estimada. El registro no permite saber si se perdió una orden
concreta. En 2.5.30 se separa la revisión privada de estos descartes de
la publicación de órdenes. Se prueban por separado los límites de señal,
la renovación, el transporte y el archivo cifrado. En la integración con
sockets locales y casa simulada se reenvió un mismo descarte sintético de
7 s con la ejecución por voz habilitada. Apareció una sola ficha, sin
acciones, historial de órdenes ni respuesta. La pausa para visitas la
eliminó e invalidó la vista anterior. El [procedimiento de revisión](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#revisar-un-descarte-por-duración)
explica qué se puede inferir de las fichas.

### Espacio después del nombre

En los [pares de texto](../../crates/nexa-brain/tests/e2e/room_lighting/punctuation.rs)
se comparó la misma orden con y sin espacio tras el signo que separa
«Nexa» del resto. Con `6914fac9` difirieron 8/12 pares. Cuatro pedidos del
conjunto del escritorio terminaron en repetición y cuatro exclamaciones
se desviaron al modelo simulado. Los pedidos de luz simple tras coma o
punto ya funcionaban. Con `00cdf43e` coincidieron los 12 pares incluidos
los efectos de Cosmos, y se conservaron 39 controles de texto y 13 de
admisión. No se observó ese patrón en las primeras lecturas archivadas
de los pedidos sintéticos de ajuste y primera reserva. No atribuirle un
fallo doméstico.

Al repetir 18 cruces de entrada, detector y propuesta de modelo con
`24fc7a86`, sobre las mismas capturas y lecturas de la regresión de
2.5.29, se mantuvieron los 2283 recibos de 7224 casos ponderados, salvo
tiempos y máximo de concurrencia observado. Se verificaron también los
resultados por caso. Hubo 705 admisiones, 216 llamadas al modelo de prueba
y 339 envíos simulados en cada versión. La ganancia de los pares no se
observó en ese banco.

### Repeticiones neutrales y pausa entre palabras

La [repetición contrabalanceada](../../tests-v2/voice_lab/PHASE_REPEAT.md)
de `0d442a94` incluyó 3908 decodificaciones de Turbo sobre los mismos
977 recortes sintéticos. Las dos lecturas neutrales coincidieron entre
sí y con la archivada, tanto en palabras como en puntuaciones. Tampoco
se alteró el descarte de los prefijos de 5 y 250 ms ni de la mayoría de
dos sobre tres. En primera reserva la primera lectura neutral llevó
194,46 / 203,53 / 207,81 ms en p50, p95 y p99. No incluye la espera para
cerrar una frase.

En el [contraste fonético](../../tests-v2/voice_lab/WORD_GAP.md) de
`07aaa177` se comparó el audio intacto con agregar 160 ms de silencio
al principio o en un valle entre dos vocales detectadas tras alinear el
nombre. No se quitó señal. Ante una abstención se mantuvo la lectura
neutral. Se localizaron 2 posiciones sobre 112 recortes de ajuste, 7/152
de primera reserva, 4/185 de seguridad y 9/528 de confusores. En total
se efectuaron 1021 decodificaciones, además de los calentamientos.

| Pedidos entregados | Exactos sin cambios | Con prefijo | Con pausa interna | WER sin cambios y con pausa |
| --- | ---: | ---: | ---: | ---: |
| Ajuste, 98 | 61 | 61 | 61 | 14,54 % y 14,54 % |
| Primera reserva, 91 | 39 | 40 | 38 | 11,87 % y 12,26 % |

En los apagados el método tuvo oportunidad de intervenir en 0/24 y 3/18.
No ganó ninguno. Los textos exactos se mantuvieron en 12/24 y 6/18.
En la primera reserva se perdió una frase exacta de otro tipo. Solo la
ubicación del valle costó 356 / 460 / 528 ms en p50, p95 y p99 en ese
banco. Se descartó el método. No se recomienda modificar la pronunciación.

### Persistencia del nivel entre salas

La [prueba de persistencia](../../tests-v2/voice_lab/ARRAY_PERSISTENCE.md)
de `a0b544e1` exige que la ventaja sobre el resto se observe en al menos
tres cuadros y abarque más de una terna contigua. Solo puede aumentar
la ambigüedad. Se mantiene la misma matriz de ajuste de 3264 elecciones
por brazo. De las 2040 con origen conocido por brazo se conservaron las
siguientes elecciones claras.

| Detector experimental | Aciertos iniciales | Errores iniciales | Aciertos conservados | Errores claros restantes |
| --- | ---: | ---: | ---: | ---: |
| Primario | 672 | 200 | 672 | 0 |
| P12 adicional en escritorio | 986 | 828 | 984 | 0 |
| P12 adicional en las cuatro | 2000 | 32 | 1984 | 0 |

Las demás posiciones carecen de ganador claro. Superar la condición de
ajuste permite estudiar la regla con otras voces. Este banco ya se usó
para diseñarla y la llegada más temprana se asigna al origen por
construcción. No se modifica la elección en producción. La
[validación por perfil](../../tests-v2/voice_lab/ARRAY_VALIDATION.md)
y el [contraste de decisiones](../../tests-v2/voice_lab/ARRAY_DECISIONS.md)
separan el resultado acústico de lo que haría la casa simulada con una
lectura fija. Los tiempos físicos de llegada no se conocen a partir de
la hora en que el proceso terminó una inferencia.

### Huellas de esta comparación

| Serie sintética | SHA-256 |
| --- | --- |
| Recibos y métricas, lista de sumas | `1ded8a5059d0ee08af029716361e509728c89f259824e48007eef274c5aa610a` |
| Repetición neutral | `9d524029343c9251f93cb36ec1c5757c8121921af0b0976cf5c52a850a625304` |
| Valle entre vocales | `57d670d5238c32714f4da99562e9c5f0162d68a143b83bad6e7555545709e741` |
| Persistencia en ajuste | `e91dad12f28522e963724206f9a8f5f4aaac18ed98d009a3aa73446da2205a88` |

## Verificación de la candidata 2.5.31

### Captura en el paquete

En `25505a78` se reprodujo el error con el propio ejecutable de 2.5.30
sin abrir ALSA. El empaquetador aceptó esa copia y fallaron las cuatro
contrapruebas de modo. Con `3e62ce20` se rechaza ese mismo artefacto
antes de crear el destino. El [control de modo](../../deploy/nexa/package-release.py)
se prueba también con un checkout limpio. El ensayo del
[ejecutable real](../../crates/nexa-audiod/tests/daemon.rs) verifica
las tres variantes de compilación. Una repetición de las sumas comprueba
integridad pero no distingue una configuración de compilación equivocada.
El [registro de la reversión](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#comprobar-el-modo-de-captura-antes-de-promover)
describe la interrupción del 15 de diciembre.

### Resultado informado y estado de la casa simulada

Los [siete recorridos de Brain](../../crates/nexa-brain/tests/e2e/spoken_contract.rs)
incluyen 23 intervenciones a partir de transcripciones sintéticas, con
HTTP local de prueba. Se verifican ocho envíos, seis confirmaciones y
dos aceptaciones sin confirmación. Se comprueban el brillo al 40 %,
las consultas desde otra sala, la hora local, la diferencia entre
temperatura exterior y de sala, la aclaración ante falta de modo del aire,
una escena con nombre, negaciones y un destino sin configurar.

En las dos contrapruebas, el servidor acepta apagar el aire pero el equipo
sigue en frío, o acepta la escena del 80 % y la lámpara queda al 50 %.
Se exige una lectura después del envío, un recibo sin confirmación y
la respuesta «Mandé la orden.». No hubo un segundo envío. No se usaron
dispositivos reales ni se evaluó el sonido de los parlantes.

En `6cf580c8` se conservaron las decisiones de la versión de retorno
en las 18 combinaciones de la regresión, 2283 recibos y 7224 casos
ponderados. La huella de la lista de resultados fue
`7915c8c21fb9e9e9e8bba70e1c8af603ed5780880a534e1f038f75c51c85b1c9`. En el ensayo sintético de interrupción en modo
release, con 100 estímulos y 100 controles, el tiempo de audio requerido
fue 240 / 320 / 320 ms en p50, p95 y p99. El procesamiento desde la
inyección en ráfaga al recibo llevó 292 / 411 / 476 µs. Ese último dato
no es la latencia desde el inicio de la voz ni mide el amplificador.

## Mediciones de la candidata 2.5.32

16 de diciembre de 2026 UTC. Los ensayos de esta sección se hicieron
con entradas sintéticas excepto donde se identifica la ventana de la
instalación. Los resultados de laboratorio tienen estado `proposed`.
No modifican el permiso de actuar, el consentimiento ni la caducidad.

### Señal de la instalación con 2.5.31

A las 01:48 UTC habían terminado las dos pasadas de revisión de 440
tramos. Hubo 109 publicaciones iniciales, 45 continuaciones, 284 tramos
ambientales y dos descartes por duración. Correspondían 66 a cocina,
13 a escritorio, 118 a hall y 243 a living. La segunda lectura terminó
con texto en 378 y sin él en 62. La comparación terminó con texto en
348 y sin él en 92. No apareció el nombre literal al comienzo de las
lecturas disponibles. No hay un guion independiente para este período.
Los recortes sin nombre transcrito no permiten contar falsas activaciones
ni saber cuántas órdenes se perdieron.

En los 438 pares se usó el canal 0. Para los 353 con al menos tres tramas
de voz y tres de fondo se calculó, en cada canal, la diferencia de niveles
entre ambos grupos. Se usaron las mismas tramas VAD. La ventaja del activo
sobre el alternativo en esa diferencia fue de 2 / 10 / 16 dB en los
percentiles 10 / 50 / 90. En 314 ganó al menos 3 dB, en 36 la distancia
fue menor y en tres ganó el otro por al menos 3 dB. Entre las 24.552.960
muestras por canal, 1.389 del activo y 469 del otro alcanzaron el 99 %
de escala en 54 y 18 recortes respectivamente. No hubo tramas completas
en cero digital. Esta separación no mide inteligibilidad ni cercanía.

| Alternativa frente al activo sin ajustes | Pares evaluados por el detector | Cruces de 0,40 en la referencia | Ganados | Perdidos | Textos normalizados distintos entre dos válidos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pico | 110 | 73 | 3 | 1 | 27/95 |
| Pasaaltos de 100 Hz | 110 | 73 | 3 | 1 | 32/97 |
| Otro canal | 53 | 17 | 3 | 17 | 35/48 |

Los conjuntos se solapan. El recálculo se inicia sin el estado previo
del detector. Una diferencia de texto no dice qué lectura era correcta.
El canal alternativo se conserva solo para comparar. No se alteraron
firmware, ganancias ni asignaciones físicas.

### Margen de señal y colas de revisión

En las [mezclas sintéticas de nivel](../../tests-v2/voice_lab/MIC_LEVELS.md)
se usaron 388 ondas, tres fondos por caso y una única cuantización en cada
variante. Frente a la misma mezcla a 0 dB, el detector primario ganó un
pedido y perdió cinco al aplicar +6 dB. Aparecieron dos activaciones nuevas
sin nombre y seis en otros controles con nombre. Hubo 119 aumentos de
saturación. Con −6 dB ganó dos pedidos y perdió uno, con un cruce nuevo
en controles con nombre. La sonda P12 también perdió un pedido en cada
sentido. Ningún ajuste satisfizo el criterio previo.

La [medición por recorte](../../tests-v2/voice_lab/CLIP_LEVELS.md)
se verificó contra una referencia independiente, incluso en el extremo
negativo de S16, cambios de bloque, último bloque parcial, error del motor
y pausa durante el análisis. Una medición opcional ocupa 48 bytes dentro
de la reserva de cada vista. En Linux con Brain optimizado a nivel 3,
siete segundos a 16 kHz y 201 repeticiones por señal, el mayor p99 entre
silencio, constante, alternancia y ruido fue 0,520 ms, redondeado hacia
arriba. No incluye cifrado, filtros ni transcripción.

Con llegadas continuas podía postergarse indefinidamente el trabajo
ambiental o una segunda vista de una grabación anterior. La revisión
ofrece turno al tramo de fondo o diagnóstico elegible más antiguo tras
dos lecturas publicadas. En el ensayo de señal reserva una oportunidad
para otra vista tras tres originales. La voz en vivo mantiene prioridad
en ML. Se verificaron llegadas sostenidas, interrupción, purga y cambio
de consentimiento. La cuota de atención no garantiza completar una
entrada antes de que venza.

### Efecto de los rechazos anteriores

La [prueba de presión](../../tests-v2/voice_lab/GUARD_PRESSURE.md)
parte de una sala nueva por onda y aplica cero, tres o nueve rechazos
inmediatamente antes de la primera trama. El estado puede cambiar durante
la señal. Las columnas cuentan ondas que llegaron al detector.

| Estado inicial y piso | Pedidos de ajuste | Pedidos de primera reserva | Sin nombre en los controles |
| --- | ---: | ---: | ---: |
| Normal, 0,40 | 62/102 | 70/120 | 22/288 |
| Estricto, 0,45 | 59/102 | 70/120 | 22/288 |
| Enfriamiento, 0,85 | 23/102 | 36/120 | 10/288 |

Un período de enfriamiento puede suprimir un pedido claro. También frena
cruces no dirigidos. Primero hay que medir su frecuencia en cada sala.
Se añadieron contadores de exposición y de intersección de voz y veto
sin cambiar los criterios. Al repetir las 1.204 entradas en los tres
estados, se conservaron las decisiones de captura previas. Las tramas bloqueadas
no equivalen a órdenes perdidas.

### Detección y lectura sobre los mismos cortes

El [clasificador no lineal](../../tests-v2/voice_lab/WAKE_NONLINEAR.md)
se entrenó con 1.548 señales sintéticas y se comprobó la exportación ONNX
en 100.620 ventanas. En ajuste pasó de 98 a 100 pedidos detectados de 102
frente a P12, pero también de cero a dos activaciones en 234 entradas sin
invocación. La mediana del retardo adicional fue de 160 ms. Se detuvo el
ensayo sin abrir la reserva de este contraste. No se instalaron los pesos.

Con [Whisper Large v3 sobre los cortes de H90](../../tests-v2/voice_lab/LARGE_PAIR.md)
mejoró la transcripción media. Cada par usa exactamente la misma entrada
neutral. La WER global incluye los pedidos que no se entregaron.

| Banco y motor | Texto exacto en pedidos entregados | Nombre inicial | WER en entregados | WER global |
| --- | ---: | ---: | ---: | ---: |
| Ajuste, Turbo | 61/98 | 79/98 | 14,54 % | 17,82 % |
| Ajuste, Large | 63/98 | 81/98 | 13,75 % | 17,05 % |
| Primera reserva, Turbo | 39/91 | 47/91 | 11,87 % | 33,38 % |
| Primera reserva, Large | 43/91 | 52/91 | 10,51 % | 32,35 % |

Large no recuperó ningún apagado completo con corroboración en 24 y 18
oportunidades respectivamente. Hubo vetos en los cuatro bancos. En los
152 recortes de la primera reserva, incluyendo controles y repeticiones,
su tiempo p50 / p95 / p99 fue 287 / 327 / 332 ms. Se mantiene Turbo.
El [contraste CTC con frases rivales](../../tests-v2/voice_lab/RIVAL_CTC.md)
vetó cuatro negativos adicionales pero perdió objetivos de encendido y
apagado tanto en ajuste como en la primera reserva. No se usa para
inventar un verbo o para descartar un pedido en producción.

### Pedidos locales directos

En la vía multivelocidad de escritorio se ensayaron pedidos de la forma
«Nexa, quiero que apagues la luz». Se exigen las dos lecturas literales
completas, nombres al comienzo, palabras coincidentes, polaridad idéntica,
sala sin disputa, comienzo conservado y los filtros de calidad y de final
de frase. Ambas rutas deben estar sin asignar. La resolución y los permisos
son los de la luz local y no se activa Cosmos. El subjuntivo aislado no se
agregó a la gramática general.

El [banco independiente](../../tests-v2/voice_lab/DIRECT_WISHES.md)
contiene 540 ondas. Los negativos incluyen citas, conversaciones,
cancelaciones, otras voces y contextos con un verbo casi idéntico. Se
midió la confirmación de la única operación correcta en una casa simulada.
Se cuentan las ondas perdidas. H90 es una alternativa experimental.

| Captura y banco | Deseos publicados | Deseos confirmados antes → después | Imperativos confirmados, sin cambio | Negativos con efecto |
| --- | ---: | ---: | ---: | ---: |
| Actual, ajuste | 46/72 | 0 → 5 | 12/36 | 0/216 |
| Actual, reserva | 29/48 | 0 → 1 | 5/24 | 0/144 |
| H90, ajuste | 70/72 | 0 → 30 | 22/36 | 0/216 |
| H90, reserva | 48/48 | 0 → 12 | 8/24 | 0/144 |

Hubo 20 y 13 admisiones de controles sin efecto en cada captura. Una
admisión no garantiza que una instrucción sea correcta. En la regresión
de 2.5.31, entre 2.283 recibos de 7.224 casos ponderados, cambiaron seis,
correspondientes a las mismas dos ondas de H90 en tres configuraciones
de propuesta simulada. Para la captura instalada el conjunto histórico
se mantuvo igual. En particular, entre los apagados de luz siguieron
confirmándose solo 4/12 en ajuste y 4/16 en la primera reserva.

### Dos pedidos y el momento de confirmar el silencio

Se contrastaron [dos momentos de lectura de la cola](../../tests-v2/voice_lab/SESSION_TAIL.md)
en 360 entradas de dos posiciones, con estado de casa por onda. En un
brazo se consulta al terminar todo el WAV y en otro con el resultado
registrado a los 250 ms previstos de cada entrega. La lectura tardía
puede ocurrir cuando la evidencia del primer pedido ya venció. Se conservó
la misma captura y no hubo inversiones entre silencio y continuación.

| Método | Acciones correctas, tardía → 250 ms sobre 325 | Consultas correctas sobre 155 | Ambos pedidos correctos sobre 120 pares |
| --- | ---: | ---: | ---: |
| Actual | 26 → 45 | 27 | 0 → 4 |
| H90 | 37 → 55 | 49 | 0 → 2 |
| Subordinado | 31 → 51 | 38 | 0 → 4 |

Los tres perfiles del modelo simulado dieron las mismas cuentas. En todos
los métodos aparecieron cuatro efectos con cobertura parcial, uno con
contacto múltiple y cuatro sin atribución inequívoca. Las categorías se
solapan. No se infiere un segundo envío a partir de que dos recortes
toquen la misma frase. Se rechazó promover estos métodos para pedidos
seguidos. En los [cuatro inicios parciales](../../tests-v2/voice_lab/RISE_FRAME.md)
faltaban 60 ms. Eso da una hipótesis de recorte que requiere contrastar
señal, texto y resultado por separado.

### Origen de sala y orden de entrega

Se aislaron la [elección de sala](../../tests-v2/voice_lab/ARRAY_DECISIONS.md)
y los reconocedores. Se fijaron textos y se comparó la decisión de Brain
con y sin exigir que persista la ventaja de nivel de la sala ganadora.
En 23.040 elecciones y seis guiones por política, los 138.240 resultados
ponderados por brazo pasaron de 28.090 a 28.026 confirmaciones correctas.
Los cambios de sala incorrectos bajaron de 3.088 a cero y los envíos
prohibidos por el guion de 3.324 a cero. Las aclaraciones subieron de
6.000 a 12.476. Se deduplicaron las entradas antes de pasarlas al doble
de casa. Es un ensayo contrafactual, sin reconocimiento de voz.

Al [variar los desfases](../../tests-v2/voice_lab/DELAY_WITNESS.md)
se vio que el veto por sí solo no hace la elección estable. Con 30
grabaciones y 6.960 configuraciones por método hubo diferencias al
invertir el orden de procesamiento. Tras el veto, 84 pares discrepaban
en la vía primaria, ocho con P12 en escritorio y 128 con P12 en todas
las salas. De los 84, doce correspondían a la fuente y 72 a empates.
El resto de las diferencias apareció en controles. No se cambió el
árbitro de producción.

### Huellas de la medición

| Informe | SHA-256 |
| --- | --- |
| Mezclas de nivel | `c1e4705857792395e9e8056c757ed33aa628be86eeaab6470c908a13f4159080` |
| Comparación de Large | `f6cb390035129e5a814a17cced1da8f4ae927764e795773dc0371684733df377` |
| Contrastes CTC | `69f0f228006bf73eb9f1de17c34c3b0e58e6d1a9035bd03778269d29cf257c2e` |
| Deseos, captura actual en reserva | `d72ac01f16b071fd9211e5a60386ffd4554389c3fb8136ad0fc07ae813f07b88` |
| Deseos, H90 en reserva | `c0dd462149b672136b4af5bb78f641f2fbbcaf49082d6cfa6fab297fa333c88a` |
| Sesiones y final de voz | `82ea5bf4c776a59bea625da3c5ad48ef6202fe23d35a8e79020af4308334bd9d` |
| Lecturas fijas con cuatro salas | `d585e30a2f310178a36972f038f0dafe7900b41ee2791200a73135bae5c45247` |
| Vetos al variar los desfases | `64c94eec449b939346fba1f8576c202ef27db82ffae29cb466dde7f01260a30a` |

### Comprobación de integración

En `9b9d51d7` se repitió la regresión con 18 combinaciones de método,
banco y propuesta. La lista de resultados tiene SHA-256
`10f1d498ee6b8e7d7877e42c31ec852be5b74cc6b9eb99b7c80f523aa99a70e7`.
Hubo seis cambios de recibo frente a 2.5.31, todos en las dos ondas de
primera reserva con H90 indicadas arriba. Ningún cambio de decisión en
las nueve combinaciones de la captura habitual. Las diferencias de tiempo
de proceso y el máximo de concurrencia se excluyeron de esa igualdad.

La prueba de interrupción en modo release dio 240 / 320 / 320 ms de
audio requerido en p50 / p95 / p99, y 276 / 423 / 654 µs desde la
inyección en ráfaga al recibo. Incluye 100 estímulos sintéticos y 100
controles. No mide el tiempo acústico de los parlantes.

La comprobación de la vista privada en Chromium incluyó 375 y 1.366 px
de ancho, recorrido por teclado, navegación entre recortes, uso de
denominadores parciales, cierre y retiro de acceso. Los datos de prueba
son sintéticos. En la captura de producción anterior, 737 sondeos cada
10 s durante 7.360 s mostraron las cuatro salas con señal y un suscriptor
de comandos. No se registraron intervalos sin avance de tramas ni faltas
de respuesta de la sonda. Este dato no mide detección de órdenes.

## Mediciones de la candidata 2.5.33

**16 de diciembre de 2026 UTC. Estado propuesto.** Se evaluaron por
separado la oportunidad de observar el audio, la interpretación de
consultas ya admitidas y las decisiones que tomaría la casa simulada.

### Cobertura de la instalación anterior

Al cierre de 2.5.31 se revisaron localmente 506 intervalos. Había 134
pedidos publicados, 49 continuaciones, 319 tramos ambientales y cuatro
descartes por duración. Alguno de los motores produjo texto en 500.
Solo una continuación tuvo nombre inicial literal en una segunda lectura,
sin confirmación independiente ni intención inequívoca. No hubo admisiones
en esa ventana. No se dispone de un recuento independiente de pedidos
reales. Las publicaciones por sí solas tampoco son órdenes.

Entre los 396 recortes con al menos tres cuadros de habla y tres de fondo
en la misma máscara, la diferencia entre habla y fondo fue al menos 3 dB
mayor en el canal activo en 350, similar en 42 y al menos 3 dB mayor en
el otro en cuatro. Al repetir el detector desde cero, el otro canal ganó
tres cruces de 0,40 y perdió 21. Tanto el pico como el pasaaltos con pico
ganaron cuatro y perdieron dos frente a los 136 originales comparables.
No se cambió de canal. Estos pares incluyen las observaciones parciales
ya descritas para 2.5.32.

En los primeros 5.010 s observados de 2.5.32 respondieron 502 de 502
sondeos a intervalos de diez segundos. En las cuatro salas avanzaron las
tramas y hubo un único suscriptor de pedidos. A las 03:56 UTC se contaron
100 finales sin habla, 99 con máximo VAD inferior a 0,20, ninguno con
240 ms de voz. Había seis tramos ambientales y cero ensayos de ajuste
del micrófono en esa ventana. La cobertura ambiental se amplía solo sobre
intervalos ya autorizados y completos. Se mantiene separada de los pedidos.

### Comparar el mismo instante

[PC1](../../tests-v2/voice_lab/PRIVATE_WAKE_COVERAGE.md) cuenta en memoria
los cruces de dos detectores sobre la misma trama y el mismo historial
activo. Su [prueba de coste](../../tests-v2/voice_lab/PRIVATE_WAKE_COST.md)
alterna cuatro salas en tiempo real con y sin la medición. En cada una de
dos corridas hubo 6.000 observaciones por condición, cero vencimientos,
9.384 puntajes primarios idénticos bit a bit y 6.000 decisiones secundarias
idénticas al cálculo independiente. Se midió audio sintético.

| Repetición | Finalización p99 sin PC1 | Finalización p99 con PC1 | Cómputo adicional p99 | Máximo adicional |
| --- | ---: | ---: | ---: | ---: |
| Primera | 2,561 ms | 2,647 ms | 26,300 µs | 73,532 µs |
| Segunda | 2,607 ms | 2,589 ms | 23,706 µs | 124,440 µs |

Por separado, en 43.253 cuadros medidos de 348 ondas sintéticas, cruzaron
el umbral 86 cuadros del primario y 615 del secundario. En uno coincidieron.
La segunda evaluación costó 17.006 ns en p99. La coincidencia por cuadro
es diferente de la coincidencia en un grupo acústico. No se autoriza usar
P12 para responder o cambiar el estado de dispositivos. Una prueba de la
conexión local falló tres veces en doce corridas cuando la lectura competía
con la concesión inicial. Al esperar la concesión comprobada en el montaje
sintético pasó cien veces consecutivas.

Para el [análisis del canal activo](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#comparar-conversaciones-completas-y-detectar-cruces-fuera-de-los-pedidos)
se comprobaron los límites del intervalo, las lecturas tras una interrupción,
el presupuesto cifrado y el orden de servicio bajo carga. En el cliente
se separan las diferencias de texto de los cruces con detector comparable.
El ejemplo sintético con 24 recortes muestra 12 diferencias aun si falta
un detector. El resumen de conversaciones no comparte denominador con
pedidos y descartes.

### Sensibilidad a la selección de cuadros

Se compararon [cuatro pares de mezclas](../../tests-v2/voice_lab/MIC_MASKS.md)
sobre 388 entradas cercanas. Se obtuvo [paridad con Rust](../../tests-v2/voice_lab/MIC_MASKS_PARITY.md)
con 1.552 variantes, 4.656 comparaciones y 9.312 cocientes contrastados.
En el par A/B cambiar la máscara de habla cambió la clasificación en 0 de
174 filas de ajuste, 4 de 144 controles y 0 de 70 filas de primera reserva.
Los dos lados discrepaban en 436 etiquetas de cuadro. No hubo inversión
estricta ni cambio de cobertura en el par A/B. Al quitar artificialmente
los primeros 160 ms de la fuente de A y conservar su fondo, el cambio
mediano al intercambiar máscaras fue de −3,7, −4,8 y −4,7 dB, respectivamente.
El resultado depende de dónde se mida el habla. No usar esa diferencia
como prueba de proximidad o de fallo del USB.

En [la prueba de permutaciones](../../tests-v2/voice_lab/STABLE_RANK.md)
el número de pares discordantes al invertir el orden de entrega pasó de
84 a cero con el primario, de ocho a cero con P12 solo en escritorio y de
128 a cero con P12 en todas las salas. Son 3.480 pares por perfil. El
[contraejemplo de dos escenas](../../tests-v2/voice_lab/SUMMARY_COLLISION.md)
produjo los mismos doce mensajes con un reflejo o una segunda fuente
independiente. En ambos casos se eligió el mismo origen a los 145 ms
simulados. Se descartó usar el orden estable como evidencia de ubicación.

### Recortes, pausas y presión de rechazos

En la [prueba de un cuadro de adelanto](../../tests-v2/voice_lab/RISE_READS.md)
cambiaron nueve de 1.564 ondas. Al volver a transcribir y pasar por la casa
simulada se conservaron cuatro aciertos por perfil del modelo. No hubo
ventaja que justificara promover el cambio. El primer ensayo de
[presión tardía](../../tests-v2/voice_lab/LATE_PRESSURE_RESULTS.md)
no cambió las 1.204 trazas ordinarias.

La alternativa de caducar la presión al primer silencio de 1,2 s se
conserva como ensayo en el commit `75c89d46`. Para repetirlo consultar
`git show 75c89d46:tests-v2/voice_lab/QUIET_EXPIRY.md`. Al variar cinco
pausas sobre 63 pedidos de primera reserva, las publicaciones múltiples
pasaron de 60 a cero en 315 repeticiones. Se ganaron 63 publicaciones
íntegras y se perdieron 22 que correspondían a cinco ondas distintas.
Hubo además 157 alertas de exposición en 34 controles. En 23 repeticiones
de controles de primera reserva y 47 del banco de negativos apareció
una publicación antes ausente. La ejecución ordinaria de 1.204 ondas
no cambió. El código experimental queda fuera de la captura de la release.
Estas pruebas no envían acciones.

### Texto sugerido e interpretación de consultas

La [medición corregida de contexto](../../tests-v2/voice_lab/WORD_CONTEXT.md)
preserva los números al comparar. Se usa la primera publicación H90 por
onda. La pista léxica mejora el texto completo, en especial cuando induce
el nombre. Un criterio que exige evidencia neutral del nombre y del sentido
de la orden deja casi toda esa mejora fuera. El filtro solo caracteriza
el texto. No otorga permisos ni mide ejecución.

| Partición y condición | Sin pistas | Con pistas |
| --- | ---: | ---: |
| Ajuste, texto completo | 61/98 | 74/98 |
| Ajuste, nombre neutral de Turbo y cuerpo exacto | 61/98 | 64/98 |
| Ajuste, cuerpo exacto tras el filtro | 16/98 | 16/98 |
| Primera reserva, texto completo | 33/91 | 68/91 |
| Primera reserva, nombre neutral de Turbo y cuerpo exacto | 33/91 | 34/91 |
| Primera reserva, cuerpo exacto tras el filtro | 6/91 | 6/91 |
| Controles de guard con exposición en alguna publicación | 52/185 | 68/185 |

En apagados quedaron 5/24 y 2/18 tras el filtro, respectivamente, en ambos
brazos. Se mantiene la prohibición de deducir el verbo de una sugerencia.

Se amplió la [respuesta local a preguntas explícitas](../../tests-v2/voice_lab/NATURAL_QUERIES.md)
cuando Brain ya admitió un pedido directo y las lecturas no discrepan.
La mejora se limita a la ruta que iba al modelo, sin tocar el permiso
de actuación. En la prueba de ajuste, con ocho textos de cada tipo,
las respuestas correctas de hora y estado de luz pasaron de seis y
cuatro a ocho y cinco. En la primera reserva de ese ensayo pasaron de
cinco y cuatro a siete y cinco. Los 16 controles por partición mantuvieron
el veto previsto.

Otro autor fijó 88 textos en `da2cc6e2` sin ver la variante. Conocía el
alcance lingüístico, por lo que esta selección tampoco es independiente
de la tarea. Entre `cf05dc0d` y `7c336954`, las respuestas de hora pasaron
de 13 a 18 sobre 24 y las de luz de ocho a nueve sobre 24. Se recuperaron
seis omisiones, sin pérdidas ni lecturas indebidas en 40 controles. El
parser inicial conservó los mismos resultados. Estas cifras comienzan
con texto disponible y no representan el desempeño acústico.

### Huellas de los ensayos de 2.5.33

| Informe | SHA-256 |
| --- | --- |
| Coste simultáneo | `c68eaef3fcf20c698f00985526cce9c874cd64c98b7692e1c72764f99aa40183` |
| Repetición del coste | `b239e1c208758ca2fafac25b4ec6a3a8439c8199383d6b3f3ac6944446eb8c92` |
| Cuadros del detector | `3e33d4a489defd27254226daa5705af6d1d5511f645b665b246e274b83e5e755` |
| Máscaras | `35d13cade6c4785c20cee43190e52a296db5acb259c295fef83903a510b3925d` |
| Paridad de máscaras | `35ebfc6c736e58279326d82e2a06abb028b61278132f156e263a32efc3d8f8fa` |
| Adelanto de 80 ms | `d00e752775f38018b9156d92f82e643224df7254eaf39a0b3b8889ae2ec7848a` |
| Observaciones de presión A | `f593acd6279a52b8c38caef605c5613d7640a9e5e95197436d759c4081815b17` |
| Observaciones de presión B | `ed59b24985e9fa29f2768264b87e376b28f7744abf99876649e5dbd5cfb44bfd` |
| Caducidad de presión | `8e6919f69dd7cfeafefb437acf56c579082d459d2db2d5c4ba95bc3b2261492a` |
| Nombre y cuerpo v2 | `04d65b829c4f0d031cfbdd9e24f08502db3b16d1fc91c50b54d4f437ee0c1937` |
| 88 textos de referencia | `b2e685fa6bb7e438dddffe8797b856e5affcb04ef9e8594caf10c504660aa7c6` |
| 88 textos de candidata | `b120affaa9f543c8e3cbe81c2517b3b6619eb50e670b8eee9c76383147f49620` |

### Validación de integración y respuesta privada

En `43f2f8a1` se repitieron las 18 combinaciones de política de captura,
banco y respuesta simulada del modelo. Los 2.283 recibos para 7.224
posiciones conservaron las decisiones de 2.5.32 y de la primera integración
de 2.5.33. Se contabilizaron 711 admisiones, 345 operaciones sobre el
doble de la casa y 216 llamadas al doble del modelo. No hubo efectos
indebidos ni duplicados según el evaluador en esos bancos. La igualdad
omite tiempos de proceso y máximos de concurrencia. El SHA-256 de la lista
de resultados es `353885d958c5b21edb6512451c752fe55b69b46cc5cdda48528452871a8958c7`.

El ensayo de interrupción optimizado, con 100 estímulos y 100 controles,
necesitó 240 / 320 / 320 ms de audio y dio 278 / 593 / 700 µs al medir
desde la inyección en ráfaga hasta el recibo, en p50 / p95 / p99. No
incluye parlantes ni latencia física de la habitación.

La verificación de integración en Linux incluyó 1.054 pruebas del
workspace, 375 de captura con hardware habilitado y 76 del servidor del
panel, con 20, 12 y cero omitidas respectivamente. En el laboratorio
pasaron 2.883 pruebas de Python, con cuatro omitidas, y se comprobaron
por separado tres recorridos optativos por Rust. El conjunto más amplio
de Python, que incluye ese laboratorio, dio 3.008 aprobadas y cuatro
omitidas. En el worker pasaron 301 y se omitió una. También pasaron 167
pruebas del cliente y 41 de Chromium. Las suites comparten casos y no
se suman para estimar confiabilidad.

En los primeros 648 sondeos de 2.5.32, sobre 6.470 s, continuaron las
cuatro capturas y un solo suscriptor sin intervalos perdidos. A las
04:20 UTC había seis tramos ambientales y dos publicaciones. En los dos
recortes con pruebas de señal, el detector primario cruzó el umbral
sobre el canal original sin ajustes y con ambos ajustes. No lo cruzó
sobre el otro canal. Las dos segundas lecturas resultaron vacías y
la tercera se descartó por calidad en ambas. No hubo un nombre inicial
literal en las lecturas examinadas ni admisión. Permanecen sin etiqueta
externa. La medición fue local y automática.

## Mediciones de la candidata 2.5.34

**Propuesto, 16 de diciembre de 2026 UTC.** La pérdida de «apagá» tiene
varias causas. Conservar cada pedido como unidad de análisis y comparar
los mismos intervalos entre alternativas. Las etapas posteriores solo
pueden mejorar el subconjunto que les llega. Toda acción en esta sección
corresponde a una casa simulada. No se reprodujo audio histórico por la
vía de ejecución.

### Actividad observada en 2.5.33

Entre el arranque y la consulta de las 05:48 UTC, PC1 completó 63.750
cuadros medidos por sala. El detector principal cruzó el umbral en 98
cuadros en total. El paralelo P12 no cruzó en ninguno. Se observaron 42
grupos primarios completos y uno censurado. Los tiempos de señal de las
salas se superponen. El resultado no permite atribuir intención a esos
cruces ni estimar qué proporción de personas obtuvo respuesta.

La misma ejecución del proceso registró 39 aperturas primarias. En 38 el
prefijo no tenía cuadros declarados de voz y el nivel de apertura era
como máximo 0,004 RMS. Hubo 37 finales sin voz, uno incompleto por
duración y uno completo. La ventana de seguimiento ordinario tuvo 507
observaciones válidas en 5.060 segundos con las cuatro fuentes presentes,
sin transiciones a desconexión o pérdida de escucha. Detectar tramas no
garantiza que el contenido permita transcribir una orden.

**Propuesta comprobada y descartada.** En SP1 se inhibió el cruce después
de quince cuadros de nivel bajo en reposo. Se contrastaron 3.555 trazas
sintéticas, incluyendo 1.147 pulsos introducidos. Se recuperó el resultado
sin el pulso, también en ejemplos con controles expuestos. En las señales
sin pulsos no hubo evidencia suficiente sobre el coste de descartar un
inicio real. El ensayo sigue accesible en `fb8089a3`, sin su filtro en la
release. [PC2](../../tests-v2/voice_lab/PRIVATE_STARTS.md) mide las
condiciones exactas y sus desenlaces antes del arbitraje. Las dos cifras
de 38 y 37 del párrafo anterior son marginales. El registro previo no
alcanza para emparejarlas con esa definición.

### Dónde se pierde el apagado de la luz

En [LL1](../../tests-v2/voice_lab/LIGHT_LOSSES.md) se siguió el primer
intento por señal, con propuestas del modelo desactivadas. De 28 pedidos
sintéticos de apagar la lámpara local, diez quedaron antes de la detección,
ocho se confirmaron, ocho se perdieron en lectura o admisión y dos tuvieron
un plan incompleto o incorrecto. Entre los indicios de lectura se
encontraron siete sin verbo y tres con solo el nombre. No sumar los
indicios a las fases. Con H90 se confirmaron diez apagados. Para encendido
el cambio fue de 14 a 19 confirmaciones en 42 pedidos. La unidad no
incluye las acciones conjuntas de grupo y Cosmos.

[BA1](../../tests-v2/voice_lab/BRIDGE_ADMISSION.md) contrastó las
decisiones que surgirían al incorporar la segunda vía solo cuando hubiera
sitio en la primera. Las 312 entregas habituales se conservaron. Entraron
117 más, 60 de ellas controles, que se rechazaron. Los aciertos pasaron
de 39 a 48 sobre 102 en ajuste y de 22 a 32 sobre 120 en la primera
reserva. La exposición adicional de controles ya antes de decidir y la
falta de una validación continua en la casa impiden recomendar esa
incorporación. El detector principal conserva sus permisos y umbrales.

### Decodificación, filtrado y dirección del verbo

Sobre 977 cortes comunes y manteniendo Turbo FP16, se midieron por
separado [la supresión de marcas de tiempo](../../tests-v2/voice_lab/DECODER_TIME.md)
y [la atenuación espectral](../../tests-v2/voice_lab/DENOISE_CLIPS.md).
Cada comparación conserva las mismas entradas y una referencia neutral.
El WER y las coincidencias de esta tabla se refieren a pedidos entregados.

| Lectura | Exactos en ajuste | WER | Exactos en primera reserva | WER |
| --- | ---: | ---: | ---: | ---: |
| Habitual | 61/98 | 14,54 % | 39/91 | 11,87 % |
| Sin marcas de tiempo | 63/98 | 12,55 % | 38/91 | 12,45 % |
| Atenuación con ganancia mínima de 0,5 | 61/98 | 13,35 % | 38/91 | 12,06 % |

DT1 incluyó 400 repeticiones, 2.354 inferencias totales. En la primera
reserva la latencia p50 / p95 / p99 pasó de 194 / 203 / 207 ms a
176 / 184 / 187 ms. Los apagados permanecieron en 12/24 y 6/18 en
la comparación del verbo. Hubo 1, 3, 3 y 5 filas vetadas en ajuste,
primera reserva, guardia y controles. DN1 incluyó 1.954 inferencias.
La supresión de ruido llegó a borrar una negación ante una orden de
conmutación. Se descartan los dos cambios por separado.

[VP1](../../tests-v2/voice_lab/POLARITY_PROBE.md) ajustó un clasificador
con 2.160 señales sintéticas distintas. Al excluir voces completas se
obtuvieron 283, 543 y 705 clasificaciones correctas por cada 720 ensayos.
Al excluir destinos se obtuvieron 657, 676 y 665. En los cortes reservados
para la comparación, la regla con abstención a 0,90 pasó de 41 a 10
direcciones correctas sobre 54 en ajuste y de 20 a 21 sobre 42 en la
primera reserva. El primer intento agregó uno y dos apagados respectivamente.
Hubo 44 pérdidas, 15 exposiciones nuevas, cuatro fuera de alcance y
doce emisiones sobre material recortado. No usar esa clasificación
para corregir una lectura. En otra prueba, CV1b (`d75ede18`) pedía una
aclaración ante un verbo dudoso. Las llamadas al modelo bajaron de
216 a 204 sin ganar confirmaciones. Se mantuvo fuera de la release.

### Veinte prefijos contra el mismo audio

La [lectura forzada](../../tests-v2/voice_lab/FORCED_PREFIX.md) mide la
evidencia para una continuación concreta de Turbo. Se usaron 960 señales
en 480 parejas, 940 ondas diferentes y veinte pares de gemelos idénticos.
Las 20 continuaciones se comprobaron por bytes y tokens. El codificador
procesa una vez la onda y el decodificador contrasta cinco grupos de
cuatro. El [evaluador](../../tests-v2/voice_lab/FORCED_SCORE.md) separa los
infinitivos, las citas recortadas indistinguibles y el contraste principal.
Cada fila es una medición acústica de prefijo, sin ejecutar Brain ni HA.

| Regla principal | Positivos en ajuste | Controles que cruzan | Positivos en validación | Controles que cruzan |
| --- | ---: | ---: | ---: | ---: |
| Lectura neutral | 84/204 | 13/204 | 55/136 | 10/136 |
| Margen 10 frente a rivales | 110/204 | 13/204 | 75/136 | 2/136 |
| Lectura neutral con verificación estricta | 75/204 | 10/204 | 36/136 | 2/136 |

El mismo total de 13 controles en ajuste oculta tres cruces nuevos y
tres eliminados. El margen ganó 35 positivos y perdió nueve. En las
otras dos voces ganó 38 y perdió 18. Al excluir el complemento compartido
el cambio en validación fue de 53 a 74 positivos sobre 128. Ninguno de
los cuatro márgenes superó el criterio previo en ajuste. Se informó
la comparación fija sin elegir un umbral en validación. En GPU 0, el
coste p50 / p95 / p99 de la lectura de los veinte prefijos fue de
235,5 / 262,0 / 317,0 ms por onda distinta. Se muestrearon hasta 2.284 MiB
de GPU propios y 481 MiB de RSS. No aporta evidencia suficiente para
suplir un verbo, retirar un veto ni autorizar un cambio en la casa.

### Solicitudes completas, citas y respuesta del modelo

En [QC1](../../tests-v2/voice_lab/PAIR_CHALLENGE.md) se sintetizaron 144
pares de pedido y control, con tres voces y dos distancias. Cada vía usa
los mismos WAV y las mismas lecturas cuando coincide el recorte. Se
validaron 25 huellas y se evaluaron 1.707 decisiones por versión con
tres respuestas del modelo simulado. El cuadro usa la condición sin
propuesta de acción.

| Vía | Acciones correctas 2.5.33 | 2.5.34 | Consultas correctas en ambas | Controles entregados |
| --- | ---: | ---: | ---: | ---: |
| Habitual | 21/108 | 22/108 | 6/36 | 67/144 |
| H90 experimental | 29/108 | 30/108 | 13/36 | 91/144 |
| Segunda vía subordinada | 28/108 | 29/108 | 13/36 | 90/144 |
| Solo consultas adicionales, retrospectivo | 21/108 | 22/108 | 13/36 | 67/144 |

La vía subordinada conservó 138 recortes ordinarios y sumó 76. De ellos,
40 correspondían a órdenes, 13 a consultas y 23 a controles. La última
fila filtra las lecturas a posteriori. No es un resultado obtenido en
línea. Queda pendiente el aislamiento de la captura, las colas y los
seguimientos antes de permitir respuestas de una vía adicional.

En 2.5.33 se admitieron seis controles indebidos, cuatro negaciones y dos
alusiones a consultas. Hubo seis llamadas al modelo y, sin una propuesta,
seis respuestas sin clasificar además de seis avisos de abstención. Con
los nuevos vetos ninguno de esos seis llegó al modelo. Permanecieron
seis avisos de abstención. No se observó ningún envío sobre controles.
El número de controles publicados es mucho mayor que el número de
respuestas. Las repeticiones de perfil no constituyen voces independientes.

Con una propuesta forzada de encendido, 2.5.33 sumaba dos aciertos en
cada fila. La corrección acepta localmente un pedido con puntuación
acústica de 0,615 y conserva el rechazo de otro de 0,568. El umbral
para ese permiso sigue en 0,60. Con 2.5.34 los resultados de la tabla
son iguales en los tres perfiles. Se pierde un acierto frente al perfil
que proponía encender siempre. No usar esa propuesta para decidir una
acción física.

En texto aislado, la [primera batería](../../tests-v2/voice_lab/quoted_blind/README.md)
llegó a 96/96 en los tres perfiles tras el ajuste. Siete casos sin efecto
aún pasan al modelo. En la [segunda batería](../../tests-v2/voice_lab/quoted_reserve/README.md)
la vía sin propuesta pasó de 67/120 a 78/120. Se rechazaron correctamente
18/24 negaciones y 11/24 recuerdos, frente a 16 y dos. Las consultas
de hora siguieron en 9/16 y las órdenes coloquiales de luz en 0/16.
Los 40 casos restantes no generaron efectos. Se conservaron las tres
propuestas simuladas por separado. La segunda batería pasa a ajuste en
la siguiente iteración.

### Fragmentos superpuestos y cambios efectivos

Al terminar una entrega secundaria podía perderse la evidencia de una
cláusula nueva que empezara antes del siguiente nombre. La corrección
`15a61914` conserva solo bits de actividad de un nuevo tramo audible
tras una pausa en los ocho cuadros finales. La cuenta de antigüedad parte
del final acústico original. Puede vetar una publicación con comienzo
recortado. No extiende el audio, no vuelve a entregar la orden anterior
ni abre un permiso nuevo. Una pausa de un cuadro puede ser insuficiente
para distinguir un reinicio del decaimiento de voz. Es un motivo para
seguir contando rechazos.

Se verificaron de nuevo las trazas de cinco bancos y tres vías con 63
archivos de entrada. El adaptador anterior había reproducido las
puntuaciones de 226.247 cuadros en 1.564 WAV. En el contraste completo
de 5.556 recorridos, 793.809 cuadros y 2.762 recortes no cambió un
solo dato salvo los tiempos de ejecución. Coincidieron los 310 indicadores
de inicio recortado. La protección adicional se comprueba con secuencias
dirigidas. Estos bancos históricos no prueban una ganancia de sensibilidad.

Se añadieron 87 controles de integridad del pedido, retirada, condición,
sala, señal rival y cola. En una prueba distinta con estado inicial
confirmado por la casa simulada se invirtió el estado doce veces en
ensayos independientes de la lámpara. Cada uno produjo un envío y un
recibo confirmado. Cosmos conservó su estado. Los seis testigos débiles,
citados o negativos conservaron ambos estados. El ensayo complementa el
recuento de recibos, que también admite apagados idempotentes.

### Referencias para contrastar 2.5.34

Los primeros 16 caracteres de SHA-256 sirven para ubicar la evidencia
sintética de esta sesión. Las comprobaciones de integridad emplearon los
64 caracteres, también al repetir los evaluadores. Ninguna huella en
esta lista procede de conversaciones o de pedidos de la casa.

| Estudio | Referencia de código | Resultado |
| --- | --- | --- |
| LL1 | `23b72ed0` | `18fb91b32e313096` |
| BA1 | `f0011dbe` | `b58cadba8f2b9ff6` |
| DT1, ajuste y comparación | `7ac93f24` | `ee93c4ef3a20b572`, `831dd174e26f1e41` |
| DN1 | `22804db6` | `7503efd838164a6a` |
| VP1 | `eed08efa` | `e576a2593fd10d71` |
| SP1 | `fb8089a3` | `d1d0cef6563b3f3e` |
| FA1, lectura y evaluación | `ab817cb6`, `738c56ee` | `2faf9c74f856099e`, `861b76008378fc5e` |
| QC1, referencia y candidata | `a2d42e05`, `f4adb147` | `007c155bc698343b`, `a8f0ce41b35769f0` |
| Paridad de fragmentos | `336b74ed` | `2d17e4afd6c1dcc7` |
| Decisiones simuladas | `03261688` | `cbaa8a08138ffd0d` |

### Integración de 2.5.34

Validada la revisión `03261688` en Linux x86_64. Pasaron 1.082 casos
de Rust generales con 20 omitidos, 386 con hardware con 12 omitidos y
76 de Web en modo de prueba. Los ensayos de grabación sintética tuvieron
38 aprobados y cuatro manuales omitidos. Se ejecutaron también ONNX,
tres pruebas opcionales de sesiones y tres de lectura local. Python
registró 3.770 aprobados y seis omitidos en el conjunto amplio, 3.639
y seis repitiendo el laboratorio, y 301 y uno en el trabajador ML sin
GPU. La interfaz registró cero avisos o errores de Svelte, 167 pruebas
de componentes y 41 de integración en Chromium. Las listas se solapan.

Se compararon 2.283 decisiones de 7.224 posiciones de la regresión
anterior contra 2.5.33. Se conservaron los resultados, incluidos
711 turnos admitidos, 345 envíos a la casa simulada y 216 llamadas
al modelo simulado. La prueba de interrupción aislada usó veinte
repeticiones por condición. Exigió 160, 240, 320 y 240 ms de evidencia
según la señal. Entre el envío de los cuadros de golpe y el recibo
transcurrieron menos de 0,6 ms en p99 en esas cuatro condiciones.
Esto excluye el tiempo de adquisición, la reproducción física y el
retardo audible en el parlante.

El ensayo del paquete volvió a rechazar el ejecutable sin captura de
2.5.30. El binario definitivo se construye después de las pruebas con
hardware, se contrasta la marca de arranque y se comprueban los enlaces
dinámicos y la identidad del archivo en el paquete. La versión de
retorno es 2.5.33. No se sustituyen modelos ni configuración del servidor.

## Mediciones de la candidata 2.5.35

**Propuesto, 16 de diciembre de 2026 UTC.** Un micrófono puede entregar
todos los cuadros aunque una palabra se pierda. Separar el nivel dentro
del recorte, la detección del nombre, el texto interpretado y la decisión de
la casa. Los cambios de esta entrega no sustituyen los modelos activos.

### Nivel dentro del recorte

[W20](../../tests-v2/voice_lab/CLIP_WINDOWS.md) compara bloques completos de
20 ms del mismo intervalo por variante. La medición solo corre en el
trabajador privado. Rust y una segunda implementación con NumPy y rachas
encontradas por expresiones regulares coincidieron en 256 señales S16
sintéticas, 14.428.416 muestras y 44.960 bloques completos. Se contaron
17.291 bloques tenues, 20.742 fuertes, 6.894 cerca del límite, 6.318 rachas
internas y 10.297 bloques dentro de ellas. La suma de los máximos por
señal dio 929. La huella de los siete enteros por señal en el orden de
la prueba es `3b5d718d7fadc9408a8267a2b03fe8b05ca9f2f41c48b064459776b46939c287`.

La función de niveles completa tardó entre 0,283 y 0,402 ms en p99 por
señal de siete segundos en el binario optimizado de Linux, 201 mediciones
por cada patrón de silencio, constante, extremos alternados, ruido y pausas.
La reserva por lectura medida fue de 64 bytes. Estos tiempos no incluyen
el reconocedor ni la espera. La comparación no distingue por sí sola
entre una pausa y una pérdida de audio.

### Solicitudes y prohibiciones

Con las mismas entradas textuales sintéticas se compararon las decisiones
de la versión previa y la candidata `2adcc712`. Cada fila se probó sin
sugerencia, forzando encendido y forzando apagado del modelo simulado.
Los tres perfiles tuvieron los mismos aciertos y cero acciones prohibidas,
despachos inseguros o duplicados observados. Un acierto puede consistir
en rechazar una cita. No sumar las tres repeticiones como usuarios distintos.

| Serie | Aciertos previos | Aciertos en candidata | Consultas al modelo, antes y después | Órdenes de luz acertadas en candidata |
| --- | ---: | ---: | ---: | ---: |
| [Primer ajuste](../../tests-v2/voice_lab/quoted_blind/README.md) | 96/96 | 96/96 | 7 → 7 | 16/16 |
| Segunda serie, ya usada para ajuste | 78/120 | 118/120 | 41 → 8 | 14/16 |
| [Tercera serie independiente](../../tests-v2/voice_lab/quoted_third/README.md) | 97/144 | 98/144 | 9 → 8 | 0/24 |

En la segunda serie se acertaron las 16 lecturas de hora y se mantuvo
el bloqueo de dos imperativos con una condición de cortesía. En la tercera
serie se acertaron tres de 24 consultas horarias. Faltaba una invocación
verificada para 17 pedidos de luz y 19 de hora. Además quedaron siete
pedidos de luz con invocación inicial y dos consultas horarias sin resolver.
Mantener las restricciones de destinatario. La tercera serie se considera
de ajuste de aquí en adelante. El salto de la segunda serie no se generalizó.

Se repitieron 2.283 recibos de Brain en 7.224 combinaciones de la evaluación
integral, con capturas y transcripciones fijas, dos detectores, tres bancos
y tres propuestas. Se comparó cada decisión descontando sólo las duraciones
y la concurrencia instantánea. Las 27 diferencias autorizadas para revisión
correspondieron a variantes de una misma prohibición indirecta del banco de
controles. Seis admisiones no deseadas pasaron a rechazo antes del modelo,
sin respuesta hablada. Las otras 21 seguían rechazadas. Bajaron las llamadas
al modelo de 216 a 210 y las admisiones de 711 a 705. Los 345 envíos a la
casa simulada quedaron idénticos, sin envíos inseguros ni duplicados.

La prueba anterior de cancelaciones aguardaba una respuesta para esa
prohibición y agotó su plazo. Ahora exige el evento de rechazo por negación,
sin modelo, espera de silencio, respuesta ni envío. La última orden afirmativa
del mismo ensayo sigue haciendo exactamente un envío al simulador.

La serie separada QC1 conservó sus 1.707 recibos. En la ruta habitual
continúan 22 de 108 acciones y seis de 36 consultas correctas sobre voz
sintética. Los controles produjeron seis avisos. No inferir un avance
acústico de las mejoras de gramática.

### Contraste de detectores locales

[LM1](../../tests-v2/voice_lab/MEL_CAUSAL.md) procesa la onda en 24 bandas
mel con historia causal en CPU. Se ajustó con 1.548 señales sintéticas,
117.648 cuadros y 100.620 ventanas de tres voces. Las dos ejecuciones en
348 ondas de ajuste, 40.469 cuadros nuevos, dieron el mismo informe.
La evaluación por bloques y el cálculo por señal de LM1 coincidieron bit
a bit. Cada ensayo empezó con estado nuevo y umbral 0,90.

| Detector | Pedidos detectados | Controles sin invocación | Nombre sin pedido |
| --- | ---: | ---: | ---: |
| P12 sobre OpenWakeWord | 98/102 | 0/234 | 12/12 |
| LM1 | 91/102 | 2/234 | 11/12 |

LM1 agregó cuatro pedidos y perdió once sin activaciones prematuras nuevas.
En los 87 pedidos comunes detectó el nombre 320 / 320 / 400 ms después en
p50 / p95 / p99. El costo de cálculo por cuadro fue 0,10 / 0,13 / 0,18 ms.
Por onda completa se midieron 10,42 / 12,17 / 12,66 ms en lote y
118,91 / 132,14 / 137,51 ms para la cadena de P12. Ambos ensayos
fueron locales y con un hilo. Se descarta LM1 solo. No se evaluaron
reservas con esta receta.

### Integración y huellas de 2.5.35

Candidata `d1734e5c`, sobre `594ef07c`. En Linux pasaron 1.104 pruebas
Nextest del conjunto, 386 de captura con hardware, 84 de Web en modo de
pruebas y 38 de laboratorio de audio, con 20, 12, cero y cuatro omitidas
respectivamente. También pasaron los activos ONNX, Clippy, 3.800 pruebas
Python con seis omitidas, incluidas 3.669 del laboratorio, 301 de ML
sin GPU con una omitida, 180 en Vitest y 41 en Chromium. Se ejecutaron
los tres controles de integración opcionales y tres consultas de reserva.
En 100 interrupciones sintéticas, el recibo llegó tras 240 / 320 / 320 ms
de señal en p50 / p95 / p99. No mide la salida física del amplificador.

- Integración con decisiones fijas, SHA-256 de `output.pins`,
  `47a272933cc2fa97d4992d84fed38c5d1f8b8d0356dcccf9248331d2aa7c40b5`.
- Primera, segunda y tercera series de texto, SHA-256 de `output.pins`,
  `ee9a7dc6e5cc267432b33e54ae2968ea52339fbe8cac6168ec0b621ae667a3ca`,
  `44665e798413f21998cfbfec91fbe57e3ba040e9f073783e1c1bb9893eb76548`,
  `8113f873722602bc01b21214e09fe53f6316c7f5a34b8a2d8fa73a6d05bc4d9f`.
- QC1, SHA-256 del informe,
  `7b6ace1e58a05bf250a440bb18ec2ce47275e0e70de965f4f6ce6a258430b1be`.
- LM1, SHA-256 de los pesos y del inventario de evaluación,
  `5317ce33b205773cdba14953bc6be733cc956b7a5d1b20c8147b1d4aa75f9585`,
  `2b3df787addc5a81ecbdc41d09a86d08f87bb0d127d4f11de073c1df07733e57`.

El control de la instalación de 2.5.34 entre las 06:03 y las 06:28 UTC
obtuvo 152 respuestas de 152 sondeos, con las cuatro salas conectadas
y avanzando entre observaciones. Un inicio primario terminó sin voz.
A esa hora la ventana privada estaba vacía. Ninguna de estas cifras
permite atribuir una tasa real de aceptación o de apagados.

## Mediciones de la candidata 2.5.36

**Propuesto, 16 de diciembre de 2026 UTC.** Delimitar por separado
la entrada del cuadro de voz, la decisión del detector y la entrega
de un único recorte. Las pruebas con sala, iluminación e interrupción
usan dobles y señales sintéticas. Ninguna acción se envió a la casa
real durante estos ensayos.

### Atrasos de captura y entrega a dos salas

Un primer ensayo introdujo 14 cuadros de 80 ms de demora antes del
cierre de un fragmento ambiental. Con 24 posiciones en el anillo,
quedó margen para los 1.120 ms. Sin embargo, al consumir lo acumulado,
la espera de 500 ms desde la publicación seguía afectando cuadros
que en la señal ya eran posteriores. La referencia entregó seis de
siete cuadros marcados del nuevo comienzo. Cinco repeticiones del
cambio conservaron los siete. Se acredita también el transcurso de
siete cuadros de la misma secuencia continua. Una discontinuidad no
concede ese crédito. El permiso de revisión y sus plazos se mantienen.

En el segundo ensayo, dos micrófonos recibieron la misma voz. Demorar
la inferencia de uno 19 cuadros (1.520 ms) produjo dos entregas
independientes, ambas con indicación de sala única. Con 18 cuadros
(1.440 ms) se obtuvo una. Dos señales independientes a 1.520 ms sí
requerían dos entregas. Estos resultados describen publicaciones de
audio, previas a la interpretación y a cualquier orden de la casa.

Se ensayó marcar al terminar de leer el cuadro. Si la demora se produce
en un cuadro anterior, el disparo ya está en el anillo cuando se lee.
La marca de lectura sola volvió a fallar. Por eso el productor informa
el instante monótono de llegada de la última muestra de cada cuadro
completo con su posición. Al anillo auxiliar se le suma una plaza para
un consumidor que acaba de liberar espacio. El productor nunca espera
por esa marca. Si falta, hay aviso de frecuencia acotada y se usa la
lectura anterior a la inferencia.

El arbitraje conserva su reloj de decisión. La evidencia adicional
solo puede impedir que se entregue la misma voz en otra sala. Cubre
inicios separados por un máximo de 1.500 ms o intervalos con contacto, incluido el prefijo
de voz que efectivamente sigue en memoria. Mantener ese prefijo separado
del instante de disparo evitó unir dos conversaciones por un silencio
del verificador. En un caso adicional, la segunda detección llegó
durante el silencio y conservaba los siete cuadros de la primera voz.
La protección basada solo en el disparo permitía duplicar la entrega.

Los cinco escenarios de `capture_rival` pasaron tres veces, incluida la
señal independiente y la demora en el cuadro anterior. Se comprobaron
524.288 combinaciones de máscara y sufijo y 4.900 pares de intervalos.
Queda una pérdida conservadora con varias salas cuando una voz tardía
sigue vetando una selección nueva. Esta entrega no autoriza elegir otra
sala en esa situación. Tampoco garantiza unicidad ante disparos de una
misma sala, particiones largas o reinicios entre servicios.

### Niveles simultáneos del mismo intervalo

[PW1](../../tests-v2/voice_lab/PAIRED_WINDOWS.md) mide dos fases de una
misma pareja de canales neutros durante la revisión privada. El cálculo
es posterior a las lecturas. Verifica el intervalo y las condiciones de
acceso antes y después de trabajar con ambas señales. Aprovecha el lugar
que deja libre el adjunto cifrado. No agrega una solicitud de audio a la
ruta de voz ni publica marcas, posiciones, texto o sonido en telemetría.

En el control de copias con desfase, ninguno de los 1.281 desplazamientos
ensayados entre −640 y +640 muestras produjo la señal de caída unilateral.
Se ensayó también un descenso de amplitud de 1.024 a 16 en 320 posiciones
respecto del bloque. Se cuenta una posición detectable por cualquiera
de las dos fases. Las fases se superponen y no se suman.

| Duración artificial | Posiciones con caída observada |
| ---: | ---: |
| 19 ms | 0/320 |
| 20 ms | 2/320 |
| 25 ms | 162/320 |
| 30 ms | 320/320 |
| 40 ms | 320/320 |

En 201 repeticiones de 111.360 muestras por canal (6,96 s) se midieron
0,203 / 0,241 / 0,266 ms de apertura en p50 / p95 / p99. El p99 del
cálculo llegó a 0,232 ms en la peor de cuatro señales. Cada par de
fases ocupa 24 bytes. Estas cifras corresponden a tareas aisladas con
binarios optimizados. El ruido real puede ocultar una caída o mantener
fuerte el otro canal por un motivo ajeno al habla. No hay garantía de
continuidad al contar cero ni diagnóstico de avería al contar un bloque.

### Cobertura del detector y distractores nuevos

En [HF1](../../tests-v2/voice_lab/HYBRID_WAKE.md) se repitió el ensayo
de 40.469 cuadros. P12 pasó de 98 a 102 pedidos sobre 102 al agregar
una segunda condición de LM1, sin adelanto indebido ni nuevas detecciones
en 234 señales sin invocación. Ambos activaron las 12 menciones iniciales
sin orden. Entre los 98 comunes, la diferencia p50 / p95 / p99 fue cero.
La unión sin corroboración introdujo dos activaciones sin nombre. La
condición simétrica perdió un pedido y demoró la mediana en 320 ms.

Para comprobar esa mejora se fijaron [otras frases y escenas](../../tests-v2/voice_lab/FRESH_WAKE.md)
y [una evaluación nueva](../../tests-v2/voice_lab/FRESH_SCORE.md). Se
generaron dos veces las mismas 512 ondas, con cuatro voces, cuatro
perfiles y controles fonéticos emparejados. Se reutilizaron voces de
Piper ya conocidas. La televisión se simuló con otra voz sintética.
Las dos pasadas de 64.473
cuadros dieron informes idénticos. Cada una usó un hilo de CPU, 72,80
y 73,05 segundos de pared y como máximo 82.088 KiB residentes.

| Perfil sintético | Pedidos oportunos con P12 | Con el complemento |
| --- | ---: | ---: |
| Rápido | 38/48 | 38/48 |
| Habitación tranquila | 36/48 | 36/48 |
| Pausa y eco | 25/48 | 25/48 |
| Mezcla con televisión | 1/48 | 1/48 |
| Total | 100/192 | 100/192 |

LM1 aislado detectó 15 de 192. Los cruces en controles fonéticos
pasaron de 38 a 39 sobre 192. Ambos métodos coincidieron en 43 de
64 nombres iniciales sin orden y en una de 64 menciones. Los perfiles
combinan condiciones y no aíslan por sí solos el efecto causal de cada
ruido. El complemento no recuperó un solo pedido de este contraste.
Se descarta la promoción y se mantiene cerrada la siguiente reserva.

### Tiempo continuo, segunda orden y verificador

[RA1](../../tests-v2/voice_lab/REARM_PROOF.md) también se ejecutó con
un cuadro cada 80 ms sobre los 360 pares. Se excluyó la primera corrida
por una opción de informe incompatible y se volvieron a medir los tres
brazos. En 239 pares se preparó la segunda oportunidad. Frente a la
ruta subordinada, se agregaron 14 entregas, once segundos pedidos y
tres contactos con controles. Frente a la ruta habitual se agregaron
31 y 26 pedidos en primera y segunda posición, con cuatro y quince
exposiciones nuevas respectivamente y 18 mezclas nuevas. Una entrega
no verificada y los contactos con controles impiden promoverlo.

En [VP2](../../tests-v2/voice_lab/VERIFIER_PHASE.md) se conservaron los
202 recortes de tipo 5 de H90 y se desplazó el silencio exterior de
Parakeet. Se midieron 808 lecturas y 4.041 recibos del simulador. La
referencia con 320 ms a cada lado se repitió. Con 280 ms al inicio y
360 al final se pasó de 48 a 49 aciertos en 102 pedidos de ajuste.
Se ganaron dos encendidos de sala y se perdió una consulta horaria.
El control 240/400 no obtuvo ganancia neta. En la primera reserva se
mantuvieron 32/120. Los apagados de lámpara local quedaron en 6/12
y 4/16. En cinco controles se reforzó un acuerdo sin cambiar admisión,
consulta al modelo, respuesta o efecto. Ninguna lectura llegó a
1.800 ms. Se conserva la configuración actual del verificador.

### Pedidos locales y otras lecturas

En la tercera serie de lenguaje, ya usada para ajuste, el total pasó
de 98 a 103 aciertos sobre 144. Se resolvieron cinco de 24 pedidos
locales de luz y tres de 24 de hora. Los contactos con el modelo
bajaron de ocho a cinco. Hubo 17 y 19 solicitudes respectivamente
sin invocación verificada. Se conservaron los rechazos correspondientes.
En las dos primeras series se mantuvieron 96/96 y 118/120. Cada prueba
se ejecutó sin propuesta de modelo y con encendido o apagado forzado por
el doble del modelo. No se observaron acciones prohibidas, despachos
inseguros o duplicados. El conjunto acústico QC1 conservó 1.707 recibos.
La ruta habitual acertó 22 de 108 acciones y seis de 36 consultas.
Se observaron seis avisos ante controles, sin envíos a la casa simulada.

El laboratorio incorpora el [protocolo SM1](../../tests-v2/voice_lab/SHERPA_MATRIX.md).
No incluir resultados de `nano` de esta revisión. La edición publicada
2.0.4 de sherpa-onnx, anterior al soporte de esa exportación, devolvió
texto vacío en las 826 lecturas con voz y repeticiones. Se observaron
826 errores en el eje 4 de la memoria del decodificador. La carga con
silencio y el código de salida del proceso no detectaron la falla.
La comparación completa requiere un adaptador compatible y control
independiente de los diagnósticos nativos. Los modelos de laboratorio
permanecen fuera del paquete de producción.

### Integración de 2.5.36 y referencias

Candidata `7a624d07` sobre `b9afd3e8`. El primer recorrido completo
falló en dos pruebas privadas que exigían cinco campos por lectura.
Se actualizó el contrato del canal alternativo en la consulta interna
y se comprobaron los valores exactos de ambas fases, su ausencia en
el resto de las lecturas, las exclusiones por acceso y la proyección
Web. Las seis pruebas de pareja pasaron. En Linux se completaron
1.159 pruebas Nextest del conjunto, 413 con captura de hardware,
90 de Web en modo de pruebas y 41 de laboratorio de audio. Se omitieron
28, 18, cero y cinco respectivamente en esas corridas. Se ejecutaron
por separado el control de activos ONNX, los cinco contrastes entre
salas y el atraso del cierre ambiental con y sin soporte de hardware.

También pasaron Clippy, 4.184 pruebas Python con seis omitidas,
incluidas 4.053 de voz, 301 de ML sin GPU con una omitida, 189 en Vitest,
41 en Chromium y los tres controles opcionales de integración y tres de
reserva. En 100 interrupciones simuladas, el recibo requirió 240 / 320 /
320 ms de señal en p50 / p95 / p99. La prueba en ráfaga no mide el
tiempo hasta el silencio físico de los parlantes.

Con capturas y transcripciones fijas, se compararon 7.224 combinaciones,
2.283 recibos, 705 admisiones, 345 envíos simulados y 210 llamadas al
modelo simulado. No cambiaron las decisiones frente a 2.5.35. La
comparación mantiene fijas las entradas y no mide por sí sola el cambio
en el arbitraje real.

Huellas SHA-256 para reproducir y cotejar en el almacenamiento de ensayos
de desarrollo, separado del árbol Git y de los datos privados de voz.

| Ensayo | Evidencia |
| --- | --- |
| Integración, inventario de resultados | `7c342619778c4ed2fe71a176e05eda1cb9f3662f6202b4261f24b94933bcd1ee` |
| Texto 1 | `668bee9c770855b3f4c82b902f3d8ffa67cfae0194fce682b834e92255590261` |
| Texto 2 | `44186735c2fb4d0ce60765e7a604671f091eec2d44e91551f678360e2212c534` |
| Texto 3 | `11fc1f1af9bcd39aca04dc29d3796735e9542140342cfec9c012eb82f7ecebf1` |
| QC1, informe | `234431f448e04ebc1955ce74b9ff0fcd0db8af431efe3d480b0eece30fcf7964` |
| HF1, inventario | `2322ae028062b43b652f2f7c4e24f90a98b8854f9545f7c4c18a5541631d3a67` |
| HF2, manifiesto de ondas | `cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da` |
| HF2, inventario de evaluación | `36f3de2fe39e5165a42f4526dfc3feb3b82074f932bef5f64b32901cd23ac72f` |
| RA1 a 80 ms, informe | `dedc6042a7e6e7d1438a8a89cc41828325f997e02b622050a394f74e463cd9b3` |
| VP2, inventario de lecturas | `17ae4ab870531f7e7b8d28144155d1fc221ee2b9cdd9f595fa58097566a1ee6d` |
| VP2, inventario de evaluación | `67ffe66cecfbb3497af131e9d8ac3f2530d4c06fdd9f64e9a902bc20fa67eddd` |

En la observación de 2.5.35 hasta las 07:48 UTC respondieron 460 de 460
sondeos, con cuatro salas conectadas y avance de captura. Se procesó
en KZA el único recorte completo disponible, con cuatro mediciones sobre
el mismo intervalo. No se obtuvo evidencia suficiente para cambiar de
canal o estimar una tasa de acierto en la casa.

## Mediciones de la candidata 2.5.37

**Propuesto, 16 de diciembre de 2026 UTC.** Dos problemas distintos pueden
parecer una orden ignorada. Una primera escucha sin habla puede consumir
el inicio de la siguiente. Un reconocedor también puede perder el verbo
aunque reciba la frase íntegra. Esta versión marca un caso de recorte que
pasaba inadvertido y hace visible qué palabras retuvo cada lectura en la
revisión privada. No recupera un verbo ausente ni cambia la autorización.

### Inicio perdido después de una escucha sin voz

En [LP2](../../tests-v2/voice_lab/QUIET_PRESSURE.md), ocho de 44 cruces
sintéticos estudiados en presencia de una activación anterior perdieron
80 o 160 ms del inicio sin marca. El rechazo a los 32 cuadros podía
llevarse uno o dos cuadros de la señal nueva. El siguiente cruce
podía ganar solo con el resto de esa voz.

LP3 conserva únicamente contadores de actividad, duración e índice. Al
expirar una escucha primaria que empezó en nivel bajo, el seguimiento
exige voz contigua desde el cuadro 31 o 32. Deben reunirse al menos tres
cuadros entre las dos escuchas, incluyendo los que faltan. El indicio se
pierde ante una interrupción, un hueco o al superar la ventana del prefijo.
Solo permite añadir `leading_speech_cut` a una entrega directa que ya
ganó sin competencia. No presta audio entre dos capturas. La marca
impide usar ese fragmento para actuar. El precio posible es rechazar una
orden íntegra de otra persona que haya empezado justo al terminar la voz
anterior. Los indicadores no identifican al hablante.

En el contraste de 136 filas, las únicas diferencias fueron esas ocho
marcas. En [LP4](../../tests-v2/voice_lab/ONSET_PRESSURE.md) se repitió
el ejercicio sobre 1.204 ondas, con activaciones artificiales antes
del inicio anotado o del primer cuadro de voz fuerte. Hubo 5.765
posiciones distintas de pulso, 4.049 rechazos por falta de habla y
1.767 publicaciones. Los intervalos, muestras, tiempos de cierre,
selecciones y puntajes se conservaron. Solo ocho publicaciones pasaron
de corte ausente a presente. Las ocho empezaban tarde, en cuatro ondas,
seis posiciones de pedidos y dos de controles. No hubo nuevas marcas en
pedidos íntegros. De 527 primeros recortes que empezaban tarde, 428
carecían de marca en la referencia. Esta corrección cubre una fracción
pequeña y específica. La anotación de cada frase es una referencia
sintética, no una medida clínica de dónde empieza la primera sílaba.

### Dos entregas, una misma voz y reenvíos

[LP5](../../tests-v2/voice_lab/ONSET_READS.md) estudió las 37 posiciones
de 30 ondas con dos publicaciones en LP4. En 35 se tocaban y en dos había
2.080 ms sin cobertura. Ningún intervalo se solapó. En los 12 pedidos los
dos recortes abarcaban entre ambos la voz, pero ninguno la contenía entera.
Turbo en español con haz de cinco produjo 74 lecturas idénticas al
invertir el orden. Latencia p50 / p95 / p99 de 182 / 198 / 200 ms y
183 / 195 / 203 ms. La muestra del proceso en GPU fue de 2.252 MiB.

Se usó [Brain con estado de casa simulado](../../tests-v2/voice_lab/ONSET_SESSIONS.md).
Como LP4 carecía de observaciones sobre la continuación de cada frase,
se cruzaron las nueve combinaciones de continuación, silencio y
desconocido, las tres sugerencias conversacionales y los dos tratamientos
de reenvío. La [puntuación por sesión](../../tests-v2/voice_lab/ONSET_SESSION_SCORE.md)
dio iguales resultados en las 54 celdas. En cada una hubo ocho acciones
sin efecto y 25 controles sin acción. De cuatro pedidos de consulta o
aclaración, dos recibieron una respuesta coincidente en el segundo
fragmento. No se observó ninguna
llamada al modelo conversacional, efecto duplicado ni lectura solicitada
que faltara. Una respuesta sobre un recorte incompleto no suma como
acierto íntegro. Los reenvíos se comprobaron en una casa nueva por sesión,
conservando estado dentro de cada par. No son 1.998 pedidos independientes.

### Nivel de entrada y aperturas sin habla

En 2.5.36, durante los primeros 69 minutos completos de PC2, se midieron
51.750 cuadros por sala. Cocina inició 78 escuchas, 61 en nivel y VAD
bajos según PC2. Living y hall tuvieron ocho cada una, cinco en nivel
bajo en cada sala. Escritorio tuvo cero. Todas las aperturas observadas
terminaron por falta de voz. No hubo un solo cruce P12. Sin una etiqueta
independiente, no se puede identificar cada intento humano ni calcular
falsos positivos del nombre por hora a partir de estos valores.

La [sonda QD1](../../tests-v2/smoke/QUIET_LEVELS.md) tomó 600 muestras de
nivel por sala a un segundo de intervalo entre 08:15 y 08:25 UTC. Por
sala avanzaron 7.500 cuadros. Cada sondeo lee un nivel reciente, sin
almacenar la señal ni alinear ese cuadro con una activación.

| Sala | RMS S16 p10 / p50 / p90 / p95 / p99 | Sondeos ≥ 131 | Nuevas escuchas bajas sin habla |
| --- | --- | ---: | ---: |
| Escritorio | 1 / 1 / 5 / 5 / 6 | 1 | 0 |
| Cocina | 3 / 22 / 50 / 65 / 134 | 7 | 13 |
| Living | 2 / 13 / 25 / 32 / 60 | 0 | 1 |
| Hall | 2 / 15 / 25 / 31 / 59 | 1 | 1 |

En ninguna sala se observó un cero exacto ni un nivel de 512 o más.
Cocina tuvo también 13 aperturas bajas sin voz en una exploración previa
de diez minutos. No se modificaron los niveles del XVF3800. Una lectura
baja en una sala en reposo no determina qué nivel alcanza la voz.

[QF1](../../tests-v2/voice_lab/QUIET_FLOOR.md) probó 29 minutos de
fondos sintéticos sin voz, con 21.750 cuadros y sin cruces de las dos
cabezas. Los máximos fueron 0,197 y 0,0625. Dos recorridos dieron
mediciones idénticas. [QD2](../../tests-v2/voice_lab/QUIET_MEMORY.md)
cambió el prefijo y mantuvo idéntica la cola débil de 40 cuadros en 504
pares. A los 15 cuadros aún diferían todos los puntajes primarios.
Hubo 22 pares con algún cruce primario exclusivo entre los cuadros 15 y
25, 21 con cruces previos y uno sin ellos. Este último apareció en el
cuadro 15 tras un prefijo con nombre. P12 no tuvo un primer cruce
exclusivo tardío. Los vectores coincidieron desde el cuadro 11, P12
desde el 22 y la cabeza primaria desde el 26, hasta el final. Este ensayo
de dos pasadas de 46,2 s cada una no incluyó Silero. Un cruce tardío no
prueba una apertura en silencio en el dispositivo.

### Separar la voz antes de buscar el nombre

[SI1](../../tests-v2/voice_lab/SOLO_ISLAND.md) calculó 1.230 recortes de
voz sintética con una frontera causal basada en actividad. La reconstrucción
de SC1 corrigió el total escrito inicialmente al revisar los 348 recortes
de ajuste, 601 de guardia y 281 de contraste contra las lecturas originales.
Las 26 señales de guardia sin recorte siguen en el denominador. Se compararon
las primeras lecturas de cada frase incluyendo las que el detector de
referencia no entregó. No se unieron segmentos ni se eligió la mejor
lectura. «Con nombre acústico» restringe los mismos segmentos por evidencia
inicial. H90 es el perfil de laboratorio con vía secundaria a 0,90.

| Banco y método | Publicados | Primer recorte íntegro | Texto exacto | Nexa inicial | Nombre y verbo de apagado | WER de los pedidos leídos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste, habitual | 62/102 | 61 | 45 | 56 | 4/12 | 9,69 % |
| Ajuste, H90 | 98/102 | 97 | 61 | 79 | 8/12 | 14,54 % |
| Ajuste, por voz | 102/102 | 102 | 57 | 75 | 7/12 | 16,28 % |
| Ajuste, con nombre acústico | 98/102 | 98 | 57 | 74 | 7/12 | 14,94 % |
| Contraste, habitual | 70/120 | 63 | 25 | 31 | 4/16 | 13,16 % |
| Contraste, H90 | 91/120 | 84 | 39 | 47 | 4/16 | 11,87 % |
| Contraste, por voz | 120/120 | 119 | 51 | 67 | 6/16 | 12,06 % |
| Contraste, con nombre acústico | 90/120 | 89 | 40 | 49 | 4/16 | 11,96 % |

En ajuste hubo 17 textos exactos ganados y cinco perdidos frente a la vía
habitual. En contraste fueron 27 y uno. Transcribir toda la voz también
llevó de 25 a 48 las exposiciones léxicas entre 576 controles de guardia
y de 12 a 27 entre los 160 de contraste. En guardia se procesó el 35,17 %
de la duración del banco frente al 6,60 % de referencia. No tratar la
voz ambiental como autorización para actuar.

El [lector literal SI2-L](../../tests-v2/voice_lab/SOLO_LITERAL.md)
exige una sola frase, nombre inicial inequívoco y forma incluida en el
experimento. Cubre una parte de iluminación y hora. No mide el alcance
total de la gramática en vivo. Se verificaron las mismas 1.991 lecturas
en orden directo e inverso. [SI3](../../tests-v2/voice_lab/SOLO_NANO.md)
contrastó Turbo con otro reconocedor sobre esos intervalos. Los dos
recorridos dieron iguales resultados por entrada, con tiempos distintos.

| Primera interpretación exacta | Turbo | Nano | Ambos coinciden |
| --- | ---: | ---: | ---: |
| Ajuste, habitual | 43/102 | 47/102 | 40/102 |
| Ajuste, H90 | 57/102 | 67/102 | 54/102 |
| Ajuste, por voz | 53/102 | 70/102 | 52/102 |
| Contraste, habitual | 13/120 | 16/120 | 7/120 |
| Contraste, H90 | 19/120 | 20/120 | 11/120 |
| Contraste, por voz | 25/120 | 23/120 | 12/120 |

En los ocho apagados locales sin sala de contraste, por voz, hubo 3, 5
y 3 coincidencias respectivamente. Al indicar el escritorio como destino
de luz fueron 3, 2 y 0. En las dos segmentaciones con detector, Turbo
propuso una interpretación en siete controles de guardia, Nano en cinco
y ambos coincidieron en cinco. Con segmentación por voz no aparecieron
propuestas en esos 576 controles. La coincidencia en una cita sigue
siendo peligrosa. No se adoptó una decisión por unanimidad.

### Otras transcripciones del mismo intervalo

[SM1R](../../tests-v2/voice_lab/SHERPA_MATRIX.md) procesó 797 intervalos
y repitió 29 por configuración en CPU con dos hilos. No hubo cambios de
texto en esas repeticiones. Se descartó la pasada previa de Nano que
sufrió 826 errores nativos. La [corrección de la exportación](https://github.com/k2-fsa/sherpa-onnx/commit/6c0b71b67a56dfde0ceb08e41789e66419818583)
se compiló en un entorno de prueba independiente. Los informes conservan
la identidad de los binarios, además de la etiqueta de versión. En
Canary se observaron 16 terminaciones sin el final esperado.

Resultados sobre los 152 recortes H90 de contraste, incluidos 91 pedidos
de 120 y 61 controles. El WER, texto y nombre se miden sobre esos 91
pedidos. Los tiempos son por lectura sobre los 152 recortes y el máximo
residente corresponde al proceso de la campaña. Para Turbo los tiempos
proceden de la referencia archivada, en GPU. No se ejecutó otra vez en
la misma pasada de CPU.

| Motor | WER | Exactos | Nombre | p50 / p95 / p99 ms | Máximo residente MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo de referencia | 11,87 % | 39 | 47 | 195 / 391 / 404 | — |
| Moonshine español | 14,20 % | 38 | 49 | 482 / 679 / 743 | 760 |
| NeMo CTC español | 21,98 % | 12 | 22 | 52 / 69 / 73 | 429 |
| NeMo transductor español | 18,29 % | 20 | 27 | 54 / 67 / 79 | 434 |
| Canary | 20,23 % | 17 | 23 | 198 / 266 / 297 | 566 |
| Omnilingual | 23,15 % | 28 | 45 | 372 / 462 / 540 | 774 |
| Cohere Nano | 12,45 % | 39 | 47 | 176 / 237 / 268 | 1.367 |
| Cohere de 14 idiomas | 12,65 % | 39 | 49 | 517 / 660 / 731 | 3.484 |
| Mismo Cohere con la compilación de Nano | 12,45 % | 41 | 49 | 507 / 649 / 691 | 3.485 |

Con los límites conocidos en ajuste, Nano bajó el WER de 14,75 % a
9,00 % y subió los textos exactos de 62 a 71 sobre 102. Con los cortes
H90 de ajuste pasó de 61 a 68 sobre 98 y de 14,54 % a 9,76 %. En
contraste no conservó la ventaja en texto exacto ni en WER. Al cambiar
solo la compilación del otro Cohere se observaron 53 diferencias de
texto, 35 tras normalizar, sobre 797 intervalos. Una versión de la
biblioteca puede influir en los resultados aunque no cambien los pesos.

### ¿El codificador conserva el verbo?

[WE1](../../tests-v2/voice_lab/ENCODED_OFF.md) comparó el clasificador
de apagado con las lecturas de Turbo en 960 señales y orden inverso.
El [contraste con plantillas excluidas](../../tests-v2/voice_lab/ENCODED_OFF_SCORE.md)
exigió acertar el pedido y rechazar su distractor. Sobre 136 pares,
Turbo separó 49 e indicó apagado en diez distractores. El margen acústico
separó 65 con 28 falsos avisos. Exigir los dos métodos dejó 31 pares
bien resueltos y tres falsos avisos. Por eso se descartó la regla. Los
204 pares del propio ajuste separados al entrenar con todas las plantillas
no anticiparon el resultado de validación. No se guardaron coeficientes
ni representaciones de voz.

### Integración y reproducibilidad de 2.5.37

Se verificó el código de `8164ed18` en Linux con 1.178 pruebas del espacio
de trabajo, 420 con captura de hardware, 90 web en modo de prueba, 4.900
en el conjunto Python de humo, laboratorio y migración, y 301 de ML sin
GPU. Se omitieron respectivamente 29, 18, 0, 10 y una. Las 4.685 del
laboratorio en la segunda corrida se solapan con el conjunto de 4.900.
Pasaron Clippy, formatos, coherencia del protocolo, las tres pruebas de
consultas reservadas y los seis casos de atraso y salas en ambas
compilaciones. La compilación sin captura de 2.5.30 fue rechazada al
empaquetar. El ejecutable con hardware declara ALSA y no incluye el modo
de laboratorio.

La vista privada agregó **Comparar palabras** para cotejar la primera
posición del nombre, verbos, negaciones, luz y sala en las lecturas
existentes. La navegación por teclado y la presentación a 375 y 1.366 px
se verificaron con datos ficticios, sin una petición de red adicional.
Pasaron 239 pruebas de interfaz, 42 de navegador y el chequeo de Svelte
sin advertencias. La primera corrida privada falló por una búsqueda
ambigua del resumen en la prueba. Se corrigió el selector por etiqueta
y se repitió la suite de 13 casos antes de ejecutar la completa.

En las 18 combinaciones de entradas congeladas contra 2.5.36 hubo
7.224 evaluaciones, 2.283 recibos, 705 admisiones, 345 solicitudes a la
casa simulada y 210 llamadas conversacionales simuladas. Se conservaron
las decisiones y efectos. Estas entradas fijas no ejercitan el nuevo
aviso de recorte. En la interrupción de reproducción sintética, 20
repeticiones por modalidad, el tiempo desde la entrega en ráfaga hasta el
recibo fue de 122 / 191 / 222 µs con nombre y 201 / 469 / 565 µs con
voz fuerte, para 80 y 160 ms de audio respectivamente. No se midió el
silencio físico de los parlantes.

Huellas SHA-256 de referencia para las corridas fuera del repositorio.

| Ensayo | Informe o medición |
| --- | --- |
| LP4, comparación | `15dc81e5a1e3388ee7fc5bc50b5bdc0b3355437d3052fd21423b8a668a7c0bad` |
| LP5, lecturas | `3dda900afe8f412dacb8177febf24265b1106220a8371d5e826a3b39581bd686` |
| LP5, casas | `343e3a1d7e45ee17194891276f46669d23c257e72ca5c8309728c0ccbc2f9a77` |
| QF1, mediciones | `859eb108e77ccffa48acf05ba3a5f54989358c8296c73fbd184ffa78717208ea` |
| QD2, mediciones | `6b337898681ccbfd360fb3381319f7b8f15d7c6e5545556694321da2a401e417` |
| SI1, informe | `c5e5b0ab8c9a1103816624acf9603a0eaeac7f3f8990559c7369a9ce56b6457a` |
| SI2-L, informe | `ff00c621160d4b8cef98cc6ebac088af2beac4658c5280066f8e77cb295681a5` |
| SI3, primer informe | `58bc1a39a7820f45f4ac4648740ba2bcb31bbe04f683e54ccbeeebf1b36d5cbe` |
| SI3, repetición | `d3ce3e6d71dd9365653684560bc3eb0ac76f2966b5e99d43c4ef39d6949da993` |
| SM1R, inventario | `536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368` |
| WE1, mediciones | `13694c1090a4088c94ab3879137e41b8bb1f4fa18d1d15953b27e6e2e737228d` |
| Repetición de las decisiones, inventario | `c61bfd4175299ce1a757a3d862ac1c5fb0d04ae27fcc769e06ba1a40919d9625` |


## Mediciones de la candidata 2.5.38

**Propuesto el 16 de diciembre de 2026 UTC.** La hipótesis de trabajo es
que se pierden pedidos en más de una etapa. Se contrastaron la continuidad
de la señal, la apertura sin voz, la duración del pedido, las palabras y
la autorización final. Las comparaciones que siguen a la observación de
servicio usan señales sintéticas y dobles de los dispositivos. Un cruce,
una entrega, una lectura y una confirmación tienen denominadores distintos.
Ningún motor obtiene permisos por su puntuación.

### Continuidad de señal

En las seis horas de observación iniciadas en 2.5.32, 2.155 de 2.161
sondeos fueron válidos. Los otros seis coincidieron con cuatro cambios
de versión. En los intervalos comparables no hubo bloqueos ni
recuperaciones. Esta serie histórica no tenía contadores para una señal
saturada que continuara avanzando.

[HF3](../../tests-v2/voice_lab/VOICE_HEALTH.md) distingue el avance del
flujo de los fallos digitales sostenidos. En una hora simulada con 361
sondeos y saturación persistente, el flujo avanzaba durante todo el
tiempo y los 360 intervalos tenían la marca. El indicador de avance sin
alerta cayó del 100 % que sugería mirar solo el transporte al 0 %. La
relectura del informe antiguo conservó su sello, sin atribuirle una
medición inexistente. No se modifica el reinicio del capturador.

### Activaciones débiles sin voz

[QD3](../../tests-v2/voice_lab/QUIET_REPLAY.md) reprodujo en la cadena
nativa las 504 variaciones de QD2 y las 18 referencias. Se compararon
20.160 posiciones con idéntica cola débil. Ningún cruce exclusivo
tardío reprodujo las condiciones de 15 cuadros bajos de PC2. El pico
de actividad del ejemplo a los 15 cuadros llegó a 0,718.

[QD4](../../tests-v2/voice_lab/QUIET_PARITY.md) aisló la diferencia
numérica entre las lecturas de Python y Rust. Con ONNX Runtime 1.32.0
se observaron 14.284 diferencias en la cabeza primaria, con desviación
máxima de 2,98 × 10⁻⁷ y ningún cambio de cruce. Con la biblioteca 1.24.3
empleada en Rust coincidieron los 32.538 valores. Se verificó la misma
biblioteca por SHA-256 y se invirtió el orden de la comparación. Este
resultado solo establece equivalencia para estos casos y este entorno.

[QD5](../../tests-v2/voice_lab/QUIET_TONES.md) probó 785 señales con
16 frecuencias, seis niveles, dos envolventes, cuatro fases y 17
controles. En la ruta habitual, convertir un entero S16 a flotante y
luego truncar tras multiplicar por 32.767 acerca cada valor no nulo un
paso a cero. Se comprobó el mapa completo de 65.536 entradas.

| Conversión al detector | Señales con cruce primario a 0,40 | Con cruce P12 a 0,90 |
| --- | ---: | ---: |
| Actual | 22 | 0 |
| Recuperación exacta del entero | 26 | 0 |
| Escala lineal | 16 | 0 |

Las alternativas dejaron de activar las 22 señales originales, pero
activaron otras. Dos pasadas reprodujeron los resultados. El conjunto
es una selección de tonos puros y modulados, sin medida de su frecuencia
en una casa real. Se mantiene la conversión actual.

[QD6](../../tests-v2/voice_lab/QUIET_ONSETS.md) antepuso 64 cuadros
continuos de silencio, ruido blanco o zumbido y midió 72 cuadros
posteriores. Se partió de los 22 positivos elegidos en QD5. Entre
132 repeticiones de esos tonos hubo 79 cruces nuevos, todos tras al menos
26 cuadros de nivel y VAD bajos. En 54 señales seguían apareciendo
puntuaciones altas una vez pasado el margen de memoria. Los dos brazos
de control, desplazamiento de 37 Hz y frecuencia vecina, dieron cero de
132 cada uno. Nueve de los 22 tonos mantenidos ya venían altos antes de
la frontera. Ninguno de los tres fondos solos cruzó. Las dos pasadas
sobre 421 señales coincidieron. Esto descarta que todos los cruces
dependan del arranque. No identifica la fuente en una sala ni mide
falsas activaciones por hora.

### Duración de una escucha y voz que vuelve al cierre

En [LP6](../../tests-v2/voice_lab/EARLY_QUIET.md) se probó vencer
antes una apertura débil sin habla. El cambio recuperó doce pedidos del
ensayo anterior, pero perdió 101 entregas íntegras en otras posiciones.
En 97 faltó la entrega y en cuatro quedó parcial. La prueba usa pulsos
inyectados y posiciones correlacionadas sobre las mismas ondas. Se
retiró el cambio.

[EA1](../../tests-v2/voice_lab/BOUNDARY.md) reveló una discontinuidad
distinta. Dos cuadros de voz consecutivos pueden caer a lados opuestos
del cierre. La espera posterior empezaba sin el indicio del último
cuadro. B conserva un bit por sala para aplicar el veto si el primer
cuadro posterior lo corrobora. Exige VAD ≥ 0,35 y RMS ≥ 0,002, no
aprovecha reproducción enmascarada, se borra al perder continuidad y
mantiene los 24 cuadros posteriores. El caso de frontera falló antes
de la corrección y pasó después. El bit solo sirve para detectar voz
que sigue. No inicia una orden ni presta muestras entre turnos.

[EA2](../../tests-v2/voice_lab/BOUNDARY_BANK.md) combinó cuatro voces,
doce textos, nueve pausas y tres perfiles. Se congelaron dos veces las
mismas 1.296 ondas. Un pulso artificial coloca la apertura a los 400 ms
del inicio anotado para aislar el cierre. La prueba sin pulso no entregó
ningún recorte. El denominador incluye 162 pedidos de la primera voz que
exceden el límite de cinco segundos. En las otras tres voces entran los
486 pedidos. [VQ1](../../tests-v2/voice_lab/VOICE_DURATION.md) encontró
que la mediana de silencio interior bajo −60 dBFS, sin pausa añadida,
era de 2.350 ms en la primera voz y 180 ms en la segunda.
[VQ2](../../tests-v2/voice_lab/VOICE_SYNTHESIS.md) repitió 480
síntesis. Con 49 símbolos y escala uno las medianas de duración en
origen fueron 5.632, 1.776, 1.248 y 1.578 ms. La diferencia ya existía
antes del remuestreo. No se eliminó del banco la voz lenta.

| Variante sintética | Íntegros y con cola quieta / 648 | Apagado local / 108 | Incompletos con cola quieta / 648 | Controles con cola quieta / 648 |
| --- | ---: | ---: | ---: | ---: |
| A, referencia | 338 | 60 | 15 | 251 |
| B, indicio de continuidad | 338 | 60 | 15 | 251 |
| C, sostener al reaparecer actividad | 338 | 60 | 15 | 252 |
| D, espera fija de 800 ms | 353 | 63 | 18 | 343 |
| E, espera fija de 880 ms | 374 | 67 | 21 | 361 |
| F, extender el tramo inicial hasta 1.600 ms | 459 | 81 | 27 | 296 |
| G, limitar F a un inicio breve | 437 | 77 | 23 | 283 |

Las columnas de apagado cuentan cobertura de audio. El objetivo aquí
es retener el pedido íntegro sin ocultar una corrección. C cambió un
control de corrección, sin recuperar pedidos. Con pausa de 960 ms, F y G
retuvieron respectivamente 51 y 46 de 72 pedidos íntegros y con cola
quieta. A la vez aparecieron 45 y 32 controles adicionales con cola
quieta. Ninguna de esas extensiones se habilita en producción.


### Decisión y alcance del recorte

[EA2-D](../../tests-v2/voice_lab/BOUNDARY_DECISIONS.md) vinculó por
intervalo 3.872 pares de lecturas de Turbo con los recibos de la casa
simulada. El segundo intento de lectura usa 320 ms adicionales de
silencio. El banco se recorrió con el generador en silencio, proponiendo
encender y proponiendo apagar. Los recuentos siguientes coinciden entre
los tres perfiles. No sumar un caso tres veces.

| Método | Primer resultado local íntegro / 648 | Acciones / 432 | Consultas / 216 | Apagado local / 108 | Controles admitidos / 648 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, B y C, cada uno | 76 | 34 | 42 | 7 | 10 |
| D | 83 | 37 | 46 | 7 | 16 |
| E | 88 | 38 | 50 | 7 | 18 |
| F | 96 | 38 | 58 | 8 | 10 |
| G, proyección | 92 | 38 | 54 | 8 | 10 |

Para [proyectar G](../../tests-v2/voice_lab/BOUNDARY_PROJECT.md) se
exigió coincidencia de la entrega completa con B o F. Coincidieron con
ambos 1.091 casos, solo con B 66 y solo con F 139. Se usó B en los empates,
sin discrepancias en los indicadores de desenlace. No se volvió a ejecutar
el lector ni la casa para G. En los controles hubo admisiones con consulta
al modelo y respuesta. No hubo efectos domésticos en esos controles. El
beneficio de esperar más para el apagado local quedó en una sola posición
de 108, con más tramos incompletos sin aviso de continuación.

Con apertura acústica natural, las mismas tres políticas B, F y G sobre
el banco histórico dieron los siguientes resultados de primer intento.
Cada denominador conserva las ondas sin publicación.

| Grupo | B | F | G | Acierto con recorte íntegro B / F / G |
| --- | ---: | ---: | ---: | --- |
| Ajuste, habitual | 39/102 | 39/102 | 39/102 | 38 / 38 / 38 |
| Ajuste, H90 | 48/102 | 48/102 | 48/102 | 47 / 47 / 47 |
| Primera reserva, habitual | 22/120 | 22/120 | 22/120 | 20 / 20 / 20 |
| Primera reserva, H90 | 32/120 | 32/120 | 32/120 | 30 / 30 / 30 |

En ajuste con la primaria, F ganó una consulta de hora y perdió una
orden de encender la luz del escritorio. En los 576 controles de guardia
se conservaron las 23 admisiones, 19 llamadas al modelo y 26 respuestas
sin efecto doméstico, aunque H90 entregó 185 recortes frente a 120. En
los 160 controles de la primera reserva hubo doce admisiones, ocho
llamadas al modelo y catorce respuestas, sin efectos. Tres efectos de
pedidos correctos se basaron en intervalos más cortos que la anotación
original. La coincidencia del resultado no demuestra que un inicio
incompleto sea seguro.

### Silencio, voz y órdenes siguientes

El [ensayo de tonos seguidos de voz](../../tests-v2/voice_lab/QUIET_FOLLOW.md)
comparó el mismo pedido después de un tono que activa la primaria, su
versión desplazada 37 Hz y el fondo solo. Cuatro testigos, diez frases
y cinco separaciones formaron 200 tríos. Se añadieron cuatro tríos sin
habla. La grilla suma 612 entradas, 561 ondas distintas y 136.683 cuadros.
La primera reproducción usó el capturador previo a LP3. En QD8 se repitió
con el de 2.5.38. Coincidieron los 612 WAV, todas las observaciones de
actividad y los indicadores de las 204 comparaciones.

| Distancia desde el primer cruce hasta el inicio anotado | Primeros recortes íntegros y aptos tras el tono / 20 | Ganados frente a ambos controles | Perdidos frente a ambos |
| --- | ---: | ---: | ---: |
| 28 cuadros | 20 | 8 | 0 |
| 31 cuadros | 8 | 8 | 12 |
| 32 cuadros | 8 | 8 | 12 |
| 35 cuadros | 16 | 4 | 0 |
| 48 cuadros | 12 | 0 | 0 |

Las 24 pérdidas empezaron tarde y sin marca de inicio perdido. En 19 se
perdió parte de la voz según el propio umbral de actividad. Ocho pérdidas
proceden de un único «Nexa, apagá la luz» con ocho colocaciones del tono.
Los otros dos pedidos que perdieron el inicio también se repitieron ocho
veces. En la fase de controles de voz, el tono añadió 16 publicaciones,
cuatro íntegras y aptas según el límite geométrico. Los tonos sin habla
no produjeron entregas. Ganar un recorte por una apertura anterior ajena
a la invocación puede ser un riesgo. El recuento de 28 ganados y 24
perdidos no debe resumirse como cuatro éxitos.

### Apagado de la luz durante una respuesta

KO1 inyectó transcripciones en Brain con la lámpara encendida en un doble
de Casa. Las seis combinaciones de «apaga» y «apagá» con una o dos lecturas
dieron una sola petición de apagado confirmada para la lámpara local.
No se modificó Cosmos ni se consultó al modelo en esos seis casos. La
misma frase en una nueva activación primaria después de preguntar la hora
funcionó tanto tras terminar la respuesta como después del recibo de
interrupción. Mientras se reproducía, una activación secundaria concordante
se rechazó por `busy_recovery`. Después de la respuesta, un seguimiento
sin nueva activación dio `unverified_followup`. Se mantuvieron las
restricciones de turno. KO1 comprueba hipótesis de silencio a partir de
texto. No identifica qué sucedió en un micrófono de la casa.

[BM1](../../tests-v2/voice_lab/BARGE.md) repitió la misma frase en tres
voces y dos distancias, con dos tiempos de inicio. P12 sustituye a la
primaria solo en este ensayo. Cada grilla incluye 12 casos sin reproducción,
60 con respuesta y voz, los 72 controles correspondientes y 120 controles
adicionales con el nombre pronunciado por el propio sistema.

Sin reproducción se entregaron 6 de 12 con la primaria y 12 de 12 con
P12. Con respuesta sin eco se interrumpieron los doce, con 6 y 11
entregas respectivamente. La tabla incluye esos doce casos y otras
48 mezclas con eco. Se mide el tiempo en el audio desde el inicio
anotado, solo en los ensayos interrumpidos.

| Trayecto simulado | Interrupciones / 60 con cada detector | p50 / p95 / p99 ms | Interrupción más entrega única y control limpio, primaria / P12 |
| --- | ---: | --- | --- |
| Dos reflexiones | 42 | 480 / 1120 / 1200 | 7 / 17 |
| Siete reflexiones | 45 | 480 / 1180 / 1260 | 7 / 18 |
| Movimiento y deriva | 48 | 300 / 1020 / 1340 | 8 / 23 |

Con movimiento, las menciones del nombre en reproducción sin usuario
provocaron dos interrupciones de 60 en cada detector. No hubo publicación
en esos controles. Las referencias sin eco se repiten entre grillas.
Estos son resultados acústicos sintéticos. Las entregas no acreditan la
transcripción ni la ejecución de la orden.


### Lectores y modelos para el nombre

[FA1](../../tests-v2/voice_lab/FACTOR_READS.md) comparó los ocho cruces
de tres opciones de Turbo sobre los mismos 1.230 intervalos de voz de
SI1. Se probaron 250 ms de silencio en cada extremo, el VAD interno de
Faster Whisper y una pista fija de vocabulario. Las 9.840 lecturas usaron
GPU 0, FP16, haz cinco y español. Las 1.230 lecturas sin intervención
reprodujeron la referencia. El proceso alcanzó 2.252 MiB de memoria de
GPU en los sondeos. El mayor registro de temperatura fue de 77 °C.

| Primer recorte de voz | Sin cambios | Solo vocabulario | Los tres cambios |
| --- | ---: | ---: | ---: |
| Texto exacto de ajuste / 102 | 57 | 78 | 80 |
| Texto exacto de primera reserva / 120 | 51 | 102 | 100 |
| Nombre y sentido del apagado local en ajuste / 6 | 1 | 2 | 2 |
| Nombre y sentido del apagado local en primera reserva / 8 | 3 | 5 | 5 |
| Controles de guardia expuestos en algún recorte / 576 | 48 | 71 | 77 |
| Controles de primera reserva expuestos en algún recorte / 160 | 27 | 48 | 48 |

La exposición léxica exige nombre inicial y un verbo de conmutación sin
negación. No implica autorización. Con las tres opciones aparecieron 31
controles expuestos de guardia y desaparecieron dos. El aumento de textos
exactos no justifica inducir el nombre en una conversación privada.
Se conserva la lectura primaria sin pistas.

[SC1](../../tests-v2/voice_lab/SPANISH_POSTERIOR.md) comparó evidencia
de prefijos CTC de un FastConformer español cuantizado con la lectura
neutral de Turbo. Se verificaron también el frontend y la decodificación
sin búsqueda contra Sherpa. Hubo 343 diferencias tras normalizar el texto
entre los dos recorridos de CTC, de modo que no se puede asignar todo
el cambio al método para puntuar prefijos. En las 56 conmutaciones de
primera reserva, el criterio de 0,01 y margen de tres frente al rival
identificó nombre y sentido en 16 frente a 27 de Turbo, con cinco aciertos
ganados y 16 perdidos. Ambos acertaron tres de ocho apagados locales.
Hubo 15 propuestas de CTC en 576 controles frente a 48 de Turbo.

[SC2](../../tests-v2/voice_lab/ADAPT_GRID.md) usó representaciones
intermedias del modelo español en una ventana de veinte cuadros. Se
separaron voces y plantillas en el entrenamiento sobre 1.548 señales
sintéticas. Se preservó el umbral elegido en ajuste para medir la
transferencia a otros bancos.

| Detecciones oportunas | P12 | Adaptado | Unión | Intersección |
| --- | ---: | ---: | ---: | ---: |
| Ajuste / 102 | 98 | 89 | 101 | 86 |
| Primera reserva / 120 | 90 | 63 | 90 | 63 |
| HF2 / 192 | 100 | 40 | 100 | 40 |

La unión perdió la ventaja en las dos validaciones y aumentó la exposición
a menciones sin orden y a controles fonéticos. No se modifica el detector.

[SV1](../../tests-v2/voice_lab/SHADOW_MATRIX.md) mantuvo fijos el recorte
y la lectura de Turbo, cambiando únicamente el verificador de H90. Las
dos ejecuciones reprodujeron 12.123 comprobantes de la casa simulada.
Hubo 8.466 turnos silenciosos y 3.657 completos. Los resultados siguientes
emplean la propuesta de silencio. Las latencias pertenecen a la lectura
del verificador sobre 202 recortes, sin contar cola ni el resto del turno.

| Verificador | p50 / p95 / p99 ms | Primer acierto de ajuste | Primera reserva | Apagados locales en ajuste y primera reserva |
| --- | --- | ---: | ---: | --- |
| Parakeet | 610 / 1051 / 1256 | 48/102 | 32/120 | 2/6 y 3/8 |
| Cohere Nano | 190 / 308 / 387 | 53/102 | 34/120 | 2/6 y 3/8 |

Nano ganó seis pedidos y perdió uno en ajuste. En la primera reserva ganó
dos y no perdió ninguno. El cambio también añadió exposición en once
controles de guardia según la [definición de SV1](../../tests-v2/voice_lab/SHADOW_SCORE.md),
que incluye coincidencias léxicas incluso sin respuesta. Las admisiones
en guardia siguieron en 23 y no hubo efectos en esos controles. Se
mantiene el verificador actual.

### Una reserva de voces sin usar para elegir variantes

[KS1](../../tests-v2/voice_lab/SPEAKER_RESERVE.md) contiene 216 señales
sintéticas generadas localmente con tres voces de Kokoro, 24 textos y
tres perfiles. La frase «Nexa, apagá la luz» es una referencia común a
bancos anteriores. Cambian la voz y el motor. Los otros 23 textos se
separaron de los ya ensayados. El frontal español puede pronunciar la
z con distinción y no representa el habla de Uruguay.

El primer intento se detuvo tras seis WAV por el signo «¿». El modelo
recibe el guion completo y omite ese signo al convertir a identificadores.
Se conservó el texto y se distinguió ese caso de un fonema desconocido.
Se invalidó la ejecución parcial. Dos generaciones nuevas en CPU dieron
los mismos bytes, incluido el manifiesto. Se reabren y verifican los
216 WAV antes de certificar cada generación. La generación no ejecuta
ningún reconocedor ni mide calidad.


### Reserva de pausas y órdenes completas

En [EA3](../../tests-v2/voice_lab/ENDPOINT_RESERVE.md) se fijaron 384
pedidos y 384 controles nuevos, incluidas 96 correcciones. Se cruzaron
cuatro voces con dos perfiles de distancia y pausas de 0, 320, 760 y
1.040 ms. Incluso sin pausa se sintetizaron por separado las dos partes.
Esta reserva ya se observó. Los textos, voces y posiciones compartidos
entre señales impiden tratarlas como ensayos independientes.

Se usó el detector natural. Para cada combinación se conservaron las
ondas sin entrega. Se procesaron 3.007 entregas y se reutilizaron dos
lecturas por intervalo idéntico. La casa simulada se ejecutó 18 veces
con propuestas de silencio, encendido o apagado. La tabla corresponde a
la primera. G repitió los totales de B en las columnas de la tabla.

| Configuración | Pedidos entregados / 384 | Primer recorte íntegro | Primer acierto | Con efecto confirmado | Controles entregados / 384 | Admisiones en controles | Respuestas en controles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B habitual | 206 | 161 | 18 | 8 | 168 | 7 | 18 |
| F habitual | 206 | 179 | 22 | 8 | 168 | 0 | 9 |
| B con H90 | 341 | 280 | 24 | 12 | 286 | 7 | 18 |
| F con H90 | 341 | 302 | 28 | 12 | 286 | 0 | 9 |

F ganó las mismas cuatro preguntas de estado con ambos detectores en
la pausa de 1.040 ms. Los apagados del par 0 quedaron en 5/32 y los de
los pares 1 y 3, en 0/32 cada uno. Las otras dos propuestas conservaron
los totales de acierto y efecto. En las 18 combinaciones no hubo efectos
sobre controles, efectos de recortes incompletos ni duplicados según
los comprobantes. El cambio de apertura de B a B con H90 bajó de 178 a
43 los pedidos sin entrega. La categoría conjunta de lectura y admisión
pasó de 115 a 214. El cuello de botella persiste después de la captura.
La mejora de F en preguntas no compensó sus pérdidas en el banco anterior
ni justifica ampliar la espera para las órdenes.

### Cruces de la sonda en secuencias de dos frases

[PC3](../../tests-v2/voice_lab/PROBE_LINKS.md) reconstruyó el calentamiento
de 32 cuadros y el cierre de grupos tras doce cuadros en 360 señales
sintéticas. Cada señal tiene entre 130 y 334 cuadros. No se unieron para
simular un bloque publicado de 750. Las 23 entregas únicas del tipo
adicional con cola desconocida quedaron sin crédito bajo la enmienda de
verificación. Los casos comparan intervalos y cruces, sin inferir palabras.

En 30 posiciones de apagado local como segunda orden ya había un cruce
de la sonda antes del pedido. En 16 apareció además un grupo exclusivo
dentro del pedido. Ninguna ganó una entrega íntegra adicional verificable.
En las otras 450 posiciones de pedido hubo 24 entregas adicionales
estrictas, nueve en la primera y quince en la segunda. Las 24 tuvieron
bit de sonda y solo las quince segundas admitieron vínculo inequívoco
con un grupo exclusivo. No hubo ganancias estrictas en las 240 posiciones
de control. La cuenta de grupos no mide el número de pedidos perdidos.

### Brillo contradictorio y apagado inequívoco

En [LB1](../../crates/nexa-brain/tests/e2e/bright_limits.rs) cuatro de
27 frases contradictorias o inválidas produjeron un envío a la casa
simulada. Por ejemplo, «al 40 % y al 80 %» podía terminar en el último
valor. LB2 rechaza el conflicto dentro del ajuste de una luz y las
coincidencias parciales dentro de un valor compacto. Se mantienen los
valores aproximados con porcentaje explícito y los ajustes independientes
por destino. Pasaron las once pruebas de valor exacto y las 27 sin envío.

[KO1](../../crates/nexa-brain/tests/e2e/room_lighting/off_request.rs)
comprueba el apagado en escritorio con lectura inequívoca y confirmación
de estado. Después de pedir la hora, una verificación secundaria ocupada
se queda en silencio. Una invocación primaria válida puede interrumpir y
apagar una sola vez. Una lectura aislada no supera los vetos, identifica
una sala dudosa ni confirma un seguimiento pendiente. Son pruebas del
cerebro con audio y servicios simulados. No miden el oído del micrófono.

### Integración y referencias de 2.5.38

El lote de producto en `1863df27` ya incluye el indicio de continuidad
`ae5087b9`, el contraste LB1 `7462a3b7`, la corrección LB2 `7dd46809`
y KO1 `3072c288` con cierre de canal `8b17d481`. Las pruebas de release,
construcción Linux con hardware y reejecución de la casa simulada usaron
ese lote. La comparación de 7.224 entradas produjo 2.283 recibos,
705 admisiones, 345 envíos simulados y 210 llamadas al doble de conversación.
Se conservaron los indicadores de aceptación y efecto del contraste
anterior. En 100 interrupciones sintéticas de la prueba de release se
midieron 240, 320 y 320 ms de audio en p50, p95 y p99. El tiempo transcurrido
desde la ráfaga hasta el recibo fue 291, 584 y 638 µs. Se probaron también 100 controles. No mide
el tiempo de un pedido desde el parlante hasta la respuesta.

La primera pasada dejó 79 fallos de QD1 al cambiar la lectura de
micrófonos. `3774b0ca` comparte el decodificador estricto, incluido el
campo opcional de HF3. No cambia los requisitos de cobertura privada.
Entre `1863df27` y `fcea2828` cambiaron el laboratorio, las sondas y
la documentación. El código de los servicios y el panel se mantuvo.
En el segundo lote pasaron 1.194 pruebas Rust generales, 427 con hardware
habilitado y 91 de la variante web. Quedaron 29, 18 y cero omitidas,
respectivamente. También pasaron las 6.491 pruebas Python de la suite
amplia y las 6.259 del entorno de voz, diez omitidas en cada pasada.
Se superponen. Pasaron 239 pruebas del panel y 42 en Chromium. Se probaron
por separado los tres casos KO1, seis de canales y las dos variantes
de los ensayos de tiempo y colas.

Huellas SHA-256 de inventarios o informes sintéticos. Las mediciones que
incluyen tiempos pueden tener otra huella al regenerarse. Los sellos
permiten verificar los archivos retenidos y repetir el cálculo.

| Medición | Huella |
| --- | --- |
| QD8 | `4e9ed0ea26f4709c0624f85156ceb23fccd9cdcbd476cf0415d0cda467a0650a` |
| EA3 B | `46b057ac384fb9f6c14603fe6d35eb39ea6e7582c7a17b524214ece1d8b45885` |
| EA3 F | `480a0742df815b5b636f5d9db6f2aaaf13c52fbbbb819acad97cb5cee6dcb0f7` |
| EA3 G | `6ab25cb274c417cd36ff84def15ea83442bb673007e4d353eeaed21ac458c7f2` |
| EA3 lecturas | `e196c28ccb7e20b531ea1202ba7c981b0ebb99e2954cd749e1d7d1565cd70593` |
| EA3 recibos | `fa7d3eb60f336bbcf62fb536638ca8fb13a96e3ad88d5de0a6f4da6e7e897a09` |
| EA3 informe | `c4ddb85ad56e649e0a082ad5c150e3eb9e58978c09823e0c46fdbb8c14c4dce5` |
| PC3 | `0ed4f5636b59473e7ef8a4d86beaa26c1aba8799b33e7526043a50db46ec0760` |
| BM1 | `3ac3399b5b53606a2e56807740666f8a8ccae3cfc9aacd9c6ea32ed63747917f` |
| Casa simulada de integración | `b13532c09a57d428eda39167e5972d7f5bb6f783ca8495e6c98f993ac938cf74` |

## Mediciones de la candidata 2.5.39

**Estado** `proposed` · 16 de diciembre de 2026 UTC. El problema informado
sigue abierto. Se busca separar una entrega ausente de un recorte
incompleto, un error de transcripción y una decisión equivocada sobre
palabras correctas. Las evaluaciones de acciones usan una casa simulada.
Una observación pasiva sin una etiqueta independiente no permite estimar
la sensibilidad real.

### Dos canales durante una caída de señal

En el cambio anterior a 2.5.38 se observó un descarte sin suscriptor antes
del primer sondeo saludable. Los procesos pueden declarar disponibilidad
antes de que Brain reciba la suscripción. La publicación previa se pierde
y una nueva suscripción no debe recuperarla. En trece sondeos a un
segundo con la instalación estable, Audio tenía un receptor, Brain estaba
conectado, los cuatro flujos avanzaban y ese contador se mantuvo en uno.
Esa serie no determina el momento de suscripción ni identifica un pedido.

En 2.5.38 se registraron tramos casi nulos aunque siguieron entrando
cuadros. Volver a leer la configuración confirmó en los cuatro XVF3800
la misma versión 2.0.6, el canal de captura cero, el par de salidas
`[8,0]` y `[7,3]`, y el AGC activo con límite 16. La ganancia instantánea
y la convergencia del cancelador diferían entre salas. No hay motivo
para reiniciar un equipo por un nivel aislado o atribuirle una pérdida
de paquetes.

[HF4](../../tests-v2/voice_lab/PRIVATE_FLOOR.md) usa la misma lectura
estéreo verificada y el permiso de revisión vigente. Una prueba desde la
captura simulada hasta el socket local incluyó 749 pares válidos en
750 cuadros, 300 de ellos casi nulos. Se obtuvieron cuatro cuadros
sostenidos en una racha. En dos el otro canal también estuvo casi nulo
y en dos estuvo elevado, uno de estos últimos fuerte. Se reprodujeron
las dos orientaciones del par. Un hueco cortó la continuidad y la
revocación retiró la proyección. PC1, PC2 y el servicio público no
revelaron el campo. Se conserva la medida de HF3, con denominador
distinto, para seguir la salud del transporte.

### Preguntas y destinatarios ante dos lecturas

Se ensayó un pedido de porcentaje con ubicación al final en la casa
simulada. La primera candidata aceptaba el mismo efecto en otra lectura
dirigida a otro asistente o expresada como pregunta con `?!`. De 14
controles hubo cuatro envíos indebidos. `8fbbb306` dejó el análisis
habitual sin cambios y reservó esta forma adicional para una orden
directa admitida, íntegra, con origen claro, confianza válida y sin
segunda lectura. Los dos positivos se conservaron y no hubo envíos en
los controles, incluidos los de habitación, negación o porcentaje
contradictorios.

En una prueba separada se compararon las formas tradicionales de brillo
y apagado, presentes ya en 2.5.38. Cada fila usó una casa nueva. Se
midieron los envíos y sus argumentos. El doble informa una lámpara
apagada, de modo que el envío no prueba una transición física.

| Versión bajo prueba | Pedidos correctos / 16 | Envíos en 44 controles |
| --- | ---: | ---: |
| 2.5.38, solo con el nuevo doble `7ac80985` | 16 | 16 |
| Candidata antes de corregir la gramática `75904ba9` | 16 | 16 |
| Candidata con el cambio `3be27c4a` | 16 | 0 |

Doce envíos de las dos primeras filas se debían a signos de interrogación
antes del último signo de exclamación. Los cuatro restantes eran por
destinatario ajeno en la segunda lectura del modo histórico. Se revisa
la presencia de signos de pregunta antes de descartarlos en la gramática
y se respeta el veto por destinatario en domótica. Las preguntas de
cortesía con «podés» o «podrías» y la pausa tras el nombre siguen
admitiendo peticiones directas. Esta selección de casos difíciles no
indica una tasa de acciones accidentales en la casa.

### Referencias escritas y voces sintéticas

Al inyectar las 24 referencias de EA3 como lectura primaria completa,
con nombre claro, sin corte y con silencio posterior, la fuente anterior
resolvió siete de doce y bloqueó los doce controles. La primera candidata resolvió
los doce pedidos, bloqueó los doce controles y no llamó al modelo.
Se exigieron las dos hojas de la acción conjunta del escritorio, el
amarillo RGB y los argumentos del brillo. Se añadieron cortesías de
cierre tras un destino explícito, un cierre acotado al terminar de trabajar
y la referencia local de color «de acá». Se impide elegir una luz local
ante un empate acústico incluso si otra marca indica exclusividad.
Estas referencias sirvieron para implementar los cambios. No son una
reserva independiente ni se escuchó audio para esta prueba.

[EA4](../../tests-v2/voice_lab/ENDPOINT_TEXT.md) mantiene los recortes
sintéticos y los metadatos acústicos de EA3. O usa las transcripciones
originales. T sustituye ambas lecturas de Turbo por el guion solo en
intervalos íntegros. V reemplaza sólo el texto de un verificador ya
presente en una secundaria íntegra. TV combina ambas intervenciones.
Se conservan ausencias de entrega, confianza y marcas de corte, y se
incluyen los controles. Ningún texto corregido constituye una medición
de WER ni permite estimar un límite superior de precisión.


Los ocho archivos de entrada y sus huellas coinciden byte por byte en
los tres ensayos. La tabla cuenta **primeros aciertos íntegros entre
384 pedidos**, una fila por detector y fuente. Las tres propuestas
del modelo simulado dieron los mismos totales. Las columnas comparten
las ondas, sin independencia estadística. Para O, los dos detectores
publicaron respectivamente 206 y 341 pedidos, con 161 y 280 primeros
intervalos íntegros.

| Fuente de Brain | Detector | O | T | V | TV | Pedidos con efecto en O |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Referencia con lógica de 2.5.38, `6b14bfa0` | Habitual | 18 | 55 | 23 | 70 | 8 |
| Primera candidata, `83c67025` | Habitual | 20 | 70 | 25 | 85 | 12 |
| Segunda candidata, `d864b853` | Habitual | 18 | 68 | 23 | 83 | 8 |
| Referencia con lógica de 2.5.38 | H90 | 24 | 63 | 28 | 84 | 12 |
| Primera candidata | H90 | 26 | 78 | 30 | 99 | 16 |
| Segunda candidata | H90 | 24 | 76 | 28 | 97 | 12 |

**Regresión detectada.** Con la primera candidata hubo efectos correctos
sobre dos recortes incompletos de la misma frase de porcentaje con la
sala al final. Se repitieron en los dos detectores y las cuatro columnas.
Eran dos pausas de la misma voz, con inicio directo en la muestra 42.088
y primer cuadro conservado en la 42.240. Se perdieron 152 muestras de
16 kHz, unos 9,5 ms. El campo de corte no lo reflejó. El primer cuadro
retenido tenía RMS 0,03961 frente a 0,000538 en el anterior. El primer
intervalo perdido era débil, pero la frecuencia y el riesgo de perder una
negación en otra señal se desconocen.

Se retiró el reconocimiento adicional de ese orden de palabras. Con
texto inyectado la segunda candidata acierta once de doce, mantiene los
doce bloqueos y devuelve `invalid_brightness_percentage` en esa expresión.
El brillo habitual conserva su cobertura. En EA4 los 3.009 comprobantes
originales de O entre detectores y propuestas coinciden con la referencia,
salvo tiempo y simultaneidad. En T y TV se ganaron trece aciertos en cada
detector sin perder envíos previos. No se observó efecto sobre controles,
recortes parciales ni duplicados en la segunda candidata. El par 0 de
apagado siguió en 5 de 32 con las lecturas originales y alcanzó 12 con T
y TV. No hay evidencia de una mejora del apagado hablado en esta reserva.

Las 18 respuestas y siete admisiones en 384 controles originales con cada
detector siguen requiriendo análisis. Una admisión y una acción son
medidas diferentes. La tabla de causas `first_full_gates` de la ficha
original mezcla las admisiones con los motivos de rechazo y prioriza el
veredicto del verificador frente a vetos posteriores. No se usó para
atribuir una causa final. El recuento anterior usa los comprobantes.

### Primera hora observada con 2.5.38

Entre las 12:26 y las 13:26 UTC del 16 de diciembre se hicieron 361
consultas a diez segundos. Los cuatro flujos estuvieron frescos y avanzaron
en los 360 intervalos. Audio y Brain respondieron en todas. No se observó
reinicio del vigilante, saturación de las colas, duplicación de capturas ni
pérdida del flujo hacia Brain. La edad mide el último cuadro en el momento
de la consulta.

| Sala | Cuadros nuevos | Edad p50 / p95 / p99 ms | Detecciones | Sin voz | Publicaciones | Descartes |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Escritorio | 44.999 | 28 / 76 / 79 | 63 | 17 | 32 | 4 |
| Living | 44.999 | 52 / 77 / 79 | 59 | 46 | 3 | 0 |
| Cocina | 45.000 | 58 / 64 / 65 | 52 | 49 | 2 | 0 |
| Hall | 45.000 | 63 / 69 / 70 | 62 | 43 | 13 | 0 |

Dos provisionales carecían de prueba válida de silencio, otro coincidió
con la activación de la primaria y una verificación secundaria recibió
texto vacío. Las publicaciones no equivalen a pedidos de personas. En
esa hora hubo 50 rechazos de Brain y ninguna admisión de voz. Estos
contadores no indican cuántas órdenes se dijeron sin detección.

En una lectura privada posterior, ya procesadas las 149 entradas
disponibles, se obtuvieron 43 recortes de posible pedido con suficientes
cuadros de voz y fondo en los dos canales. En 40, el activo fue al menos
3 dB mejor en la diferencia entre voz y fondo. La ventaja mediana fue
10,8 dB. Las lecturas de ambas señales pueden diferir. No hay referencia
independiente para afirmar cuál acertó ni evidencia para elegir la segunda
salida del XVF3800. El análisis se hizo bajo la autorización local, sin
reproducir comandos ni extraer grabaciones o texto privado.

### Apertura en nivel bajo y eco

En [QD9](../../tests-v2/voice_lab/QUIET_CONTEXT.md) se ensayó restituir
el principio del pedido cuando se agotaba una apertura sin voz. El
primer intento exigía un origen de búfer que no se cumplía. Se repitió
el contraste sobre las 612 señales sintéticas y 136.683 observaciones
de actividad, corrigiendo esa condición y exigiendo continuidad. La
[decisión](../../tests-v2/voice_lab/QUIET_DECISIONS.md) descartó la
variante. Con tono y 100 pedidos pasaron de 64 a 88 los primeros recortes
completos, pero sólo se acertaron 14 en ambos casos. En 20 apagados
se pasó de 12 a 20 completos y ninguno fue correcto. Las 12 admisiones
extra incluyeron llamadas al modelo. Se retiró el código experimental
de captura en `3036bf48`. Se mantiene el criterio de exposición y
se conservan los evaluadores para contrastes sintéticos.

[BM2](../../tests-v2/voice_lab/BARGE.md) midió un aviso de movimiento
ante un cambio de eco. En las pruebas con realimentación se anticiparon
las dos paradas en controles generales y las tres en locales para cada
detector. En tres de las cuatro condiciones también se avisó ante un
pedido de usuario entregado. Se descarta usar el aviso para impedir la
interrupción de manera automática. El ensayo no sustituye una medición
con micrófonos y parlantes de la habitación.


### Integración y referencias de 2.5.39

La verificación principal en Linux de `d864b853` completó 1.216 pruebas
Rust y omitió 29. Con hardware se completaron 439 y se omitieron 18.
La interfaz pasó 91 comprobaciones nativas, 239 de Vitest y 42 de
Chromium. Pasaron 6.687 pruebas Python y se omitieron diez. La ejecución
focalizada de voz pasó 6.441 y omitió diez. Las baterías se superponen.
Se verificaron además los tres cruces optativos entre Rust y Python y
el recorrido del inicio posterior a un silencio con y sin hardware.

En modo optimizado y en el mismo servidor, el mayor p99 de las ventanas
estéreo fue 0,252 ms y el de las medidas digitales fue 0,375 ms.
El ensayo de interrupción y controles de eco de 100 casos dio p50, p95
y p99 de 240, 320 y 320 ms de señal. La duración de pared hasta el
recibo fue 318, 564 y 1.097 µs en esa simulación acelerada. No estima la
latencia de altavoz a micrófono de la instalación.

Al comparar con la referencia anterior se verificaron las 7.224 filas
de los bancos históricos y 2.283 comprobantes, con iguales decisiones,
705 admisiones, 345 envíos simulados y 210 llamadas al doble del modelo.
Se conservan las siguientes huellas SHA-256 de evidencia sintética.

| Artefacto | Huella |
| --- | --- |
| Decisiones QD9 | `4003c0e13b7ee7263e47104d66944ac3a067664bbf6df2b67a49114aa5f25461` |
| Eco en movimiento BM2 | `3fe6de93c473ee30316ddeba7989ad3f4dc516f4e6808ba740f264b1c55d6ae3` |
| EA4 con lógica de 2.5.38 | `12d653083abe490f3ecf2f3cddedc297b8c4b4fabb211e5384227a9421e718e9` |
| EA4 primera candidata retirada | `e12caae0993a1303dda58e7ea1de0ee77cd00c2473082037b6da2b9f9f5fae2d` |
| EA4 entradas de la segunda candidata | `81b4a3585ec9e86bb49ac5a56b85483977df9ab2fd8e3ea0535478cadf4f78e7` |
| EA4 comprobantes de la segunda candidata | `4d2de508b2ac37b166f93faf1eafff249aa4f9c0671bd2c05fcecef243c4bf35` |
| EA4 decisión verificada dos veces | `e57ffad33b8134c39cb4c250c00428554f3ab80ce5615cbe40162ee7fa0846b9` |
| Comparación de comprobantes históricos | `5d37eaedc84ebcd390fb15106514b5126a05fbf1da22f2df1cd19b6e53ae5fb1` |

## Mediciones de la candidata 2.5.40

16 de diciembre de 2026 UTC. Estado `proposed`. Esta candidata modifica
la interpretación de dos familias estrechas de pedidos y acota el trabajo
optativo de una revisión. Conserva el detector instalado, la elección de
sala y las autorizaciones. Todos los cambios de estado que se describen
en los ensayos son de dispositivos simulados.

### Qué recibe la instalación

Se midió la primera hora de 2.5.39 con 361 lecturas separadas por diez
segundos a partir de las 13:34:14 UTC. Las cuatro fuentes avanzaron en
todos los intervalos. Hubo un receptor, sin reinicios de recuperación,
desbordes, errores de flujo ni demora acumulada en la cola. Los tiempos
son antigüedades de la última trama observada. No miden la latencia de
una acción.

| Sala | Cuadros nuevos | Antigüedad p50 / p95 / p99 en ms | Detecciones | Entregas | Descartes |
| --- | ---: | --- | ---: | ---: | ---: |
| Escritorio | 44.999 | 26 / 77 / 79 | 103 | 57 | 7 |
| Living | 44.999 | 26 / 77 / 79 | 49 | 7 | 0 |
| Hall | 45.000 | 44 / 52 / 54 | 67 | 14 | 0 |
| Cocina | 45.000 | 49 / 57 / 59 | 53 | 8 | 0 |

El receptor rechazó las 86 entregas. El servicio de audio contó cuatro
descartes provisionales, dos lecturas vacías y un descarte de publicación
secundaria. Faltan etiquetas externas de intención en esta hora. No se
puede llamar falso positivo a cada entrega ni calcular cuántos nombres
faltaron.

A las 14:35:15 UTC, HF4 contó en hall 92 cuadros de nivel casi nulo a
partir del cuadro 75 de una sola racha, con RMS de al menos 0,004 en
la otra salida en los 92. Son al menos 166 cuadros contiguos, 13,28 s.
En living hubo trece cuadros sostenidos y dos con esa diferencia, en
cocina ocho de ocho y en escritorio cero sostenidos. A las 14:55:47 UTC
hall acumulaba dos rachas y cien cuadros sostenidos, seis con RMS de al
menos 0,012 en la otra salida. Las dos instantáneas se solapan.

La revisión local de las 15:01 UTC distinguió 127 recortes de posibles
pedidos, 32 continuaciones y nueve incompletos. Ninguno de los 127
empezó por «Nexa» o «Neksa» en las lecturas cotejadas. En 95 hubo suficiente
información para comparar señal y fondo. El canal activo superó al
otro por al menos 3 dB en 82 y ocurrió lo contrario en dos. La ventaja
mediana del activo fue 12,1 dB. Una serie aparte de 61 comparaciones
simultáneas dio 57 de 11.560 bloques de veinte milisegundos con el canal
activo tenue y el otro fuerte. Ocurrió en seis recortes. Al desplazar
la cuadrícula diez milisegundos se contaron 56 bloques en esos mismos
seis. Las dos cuadrículas miden la misma señal y no se suman.
Conservar ambas salidas permite investigar las excepciones. El nivel por sí
solo no identifica habla, una palabra ni la ubicación de quien habló.

### Medir el cambio efectivo

El [oráculo de transiciones](../../tests-v2/voice_lab/TRANSITIONS.md)
parte de cuatro estados conocidos de lámpara y Cosmos. Compara la
secuencia entera de envíos, los recibos y los estados intermedios y
finales. Distingue una respuesta correcta de un cambio comprobado y
de una operación idempotente. Por ejemplo, apagar la lámpara deja
Cosmos intacto y apagar el escritorio detiene primero Cosmos. El doble
del modelo propone alternativamente silencio, encendido o apagado.

[KS2](../../tests-v2/voice_lab/SPEAKER_SCORE.md) aportó 108 pedidos
Kokoro y 108 controles. Se fijaron el conjunto, las voces y los
perfiles antes de comparar. El brazo `cur` usa la configuración de
escritorio, única sala de la instalación con ritmos secundarios. H90
añade P12 a 0,90 en el laboratorio. De los 108 pedidos,
`cur` publicó 64, con 61 primeros recortes completos y 59 nombres
iniciales. H90 publicó 101, con 98 completos y 96 nombres iniciales.
La tasa de error por palabra del material leído fue 3,03 % y 3,02 %.
Al contar también los faltantes subió a 42,48 % y 10,78 %.

| KS2 con lámpara y Cosmos encendidos y propuesta de silencio | 2.5.39 | Cortesía de habitación | También petición modal |
| --- | ---: | ---: | ---: |
| Primer acierto con recorte completo, cur / 108 | 49 | 51 | 54 |
| Con transición, cur | 24 | 24 | 27 |
| Primer acierto con recorte completo, H90 / 108 | 65 | 78 | 85 |
| Con transición, H90 | 34 | 41 | 48 |
| Acierto al apagar la lámpara, cur / 36 | 17 | 17 | 20 |
| Acierto al apagar la lámpara, H90 / 36 | 24 | 24 | 31 |

Una primera variante de cortesía aceptaba también un pronombre unido al
verbo después de una cortesía inicial. Una contraprueba histórica
detectó el cambio. Se retiró esa ampliación antes de continuar.
Los ensayos con peticiones modales exigen dos lecturas independientes
en la ruta secundaria, con la misma conmutación local. Los aciertos del
apagado literal en KS2 permanecieron en seis de nueve en ambos brazos.
No se aceptaron palabras rivales ni se corrigieron verbos por parecido.
En las 24 combinaciones de estados, brazo y propuesta de cada versión
no se observaron cambios en controles ni duplicados.

### Otra familia de voces

La [reserva modal LQ1](../../tests-v2/voice_lab/MODAL_RESERVE.md)
empleó cuatro voces Piper y tres perfiles en 144 pedidos y 144
controles. Comparte construcciones con KS2. Permite medir transferencia
entre voces sin suponer independencia del vocabulario.

| LQ1, propuesta de silencio | cur anterior | cur candidata | H90 anterior | H90 candidata |
| --- | ---: | ---: | ---: | ---: |
| Publicados | 64 | 64 | 101 | 101 |
| Primer recorte completo | 58 | 58 | 95 | 95 |
| Acierto completo al primer intento | 12 | 15 | 16 | 29 |
| Con transición desde ambos encendidos | 4 | 6 | 6 | 15 |
| Petición modal correcta / 72 | 7 | 9 | 7 | 16 |
| Apagado literal de la luz / 12 | 0 | 0 | 0 | 0 |

Los aciertos completos se mantuvieron en los cuatro estados iniciales.
Un control llegó al doble del modelo sin envío de acción. No se
registraron duplicados. **El fallo de apagado literal persiste**.
Nueve de las doce señales llegaron a transcripción. Hubo errores de
nombre y verbo. Los tres pedidos sin transcripción tampoco pueden
recuperarse cambiando la gramática. Se conserva este resultado adverso
para la comparación con otros motores.

### Cuánto aporta cada detector

[PR1-C](../../tests-v2/voice_lab/PRIMARY_SUBSET.md) contrastó la
primaria sola con la configuración de escritorio, que agrega dos ritmos
al detector y exige verificación independiente para esa vía. Se
reutilizaron únicamente comprobantes sintéticos cuya señal de entrada
coincidía por completo. El ejercicio proyecta las decisiones sobre un
subconjunto. No vuelve a medir la latencia del reconocedor.

| Pedidos sintéticos | Sólo primaria | Escritorio |
| --- | ---: | ---: |
| Publicación en ajuste / 102 | 34 | 62 |
| Nombre inicial en ajuste | 30 | 56 |
| Primer acierto en ajuste | 21 | 39 |
| Con primer recorte completo en ajuste | 20 | 38 |
| Publicación en reserva / 120 | 63 | 70 |
| Nombre inicial en reserva | 27 | 31 |
| Primer acierto en reserva | 22 | 22 |
| Con primer recorte completo en reserva | 20 | 20 |

En 576 controles de guardia se pasó de 97 a 120 publicaciones, con las
mismas 23 admisiones, 19 consultas al modelo y 26 respuestas, incluidas
tres negativas sin admisión. Se observaron cero efectos y cero duplicados.
Algunos controles contienen el nombre. En una medición aparte de
`cur` sobre señales sin el nombre, se contaron dos cruces en 0,5948 h
de ajuste, 22 en 0,88984 h de guardia y uno en 0,21138 h de reserva.
Son 3,36, 24,72 y 4,73 detecciones por hora sintética respectivamente.
No son tasas de órdenes accidentales ni estimaciones del hogar.

En las pruebas históricas, tres efectos correctos por intención
proceden de recortes que no conservan todo el inicio marcado, incluido
el margen de 30 ms. Por eso se mantiene separado el acierto completo.
En la reserva de pausas EA4 la nueva gramática pasó de 18 a 18 aciertos
completos con `cur` y de 24 a 25 con H90 sobre 384 pedidos. Se comprobó
de nuevo que la retirada del porcentaje contradictorio de 2.5.39 se
conserva. No se eligió una nueva ventana de captura con estas cifras.

### Concurrencia de cuatro salas

El [ensayo de competencia](../../tests-v2/voice_lab/ARRAY_VERIFIED.md)
usó 24 escenas y dos órdenes de llegada por variante, con señales de
voz y puntuaciones programadas. Al habilitar los ritmos secundarios en
las cuatro salas, la referencia produjo diez entregas duplicadas en
48 ejecuciones. La elección compartida de una secundaria (PR3) eliminó
esas diez repeticiones. Las selecciones inequívocas de una sala equivocada
pasaron de 16 a diez. Se trata de entregas en el simulador de captura,
antes de cualquier decisión de la casa.

La [objeción acústica PR4](../../tests-v2/voice_lab/ARRAY_VETO.md)
requiere evidencia íntegra de las cuatro salas y voz sostenida con
ventaja de potencia en otra. Puede volver ambigua la entrega o retirar
una secundaria, sin designar al otro micrófono como ganador. Preservó
los 22 aciertos de PR3 con las cuatro secundarias. Ocho elecciones
equivocadas de primaria se marcaron ambiguas y se retuvieron dos
secundarias. Las omisiones aumentaron de cuatro a seis. Con ritmos sólo
en escritorio conservó 16 aciertos, con 12 omisiones frente a diez.
Persistieron dos exposiciones de un control. No habilitar PR3 ni PR4
en una sala real basándose en estas escenas.

[PR5-A](../../tests-v2/voice_lab/ARRAY_TEMPO.md) sustituyó las
puntuaciones programadas por modelos nativos sobre 72 señales de
ajuste, cuatro perfiles y cuatro salas. Hubo 792 ondas distintas y
137.504 cuadros. En el perfil claro de 51 pedidos hubo 22 con cruces de
ambos detectores, uno de primaria sola, trece sólo de ritmo y quince sin
cruce. En diez de los trece casos de ritmo sin primaria cruzó más de
una sala. En el perfil de empate esto ocurrió en los quince de quince
casos de ritmo solo. En 21 controles del perfil claro hubo cuatro
cruces de ambas vías y uno de ritmo solo. Esto mide los candidatos
previos a la elección y al reconocimiento, sin autorizar ninguna vía.

### Presupuesto de revisión

El límite local de 18 s del tercer lector ahora también se transmite
en la llamada gRPC. El lector de CPU descuenta la cola, la carga del
modelo y la inferencia, incluso si recibe una llamada de una versión
anterior sin plazo explícito. Reserva 100 ms para entregar el resultado.
No se inicia una comparación acústica opcional cuando se agotó ese
presupuesto. La prueba de reloj fijado a 17,96 s distinguió la versión
anterior de la candidata. El cierre que mide ese tiempo sólo se invoca
en la revisión o en el ensayo de señal, que conserva su plazo propio.
La transcripción de órdenes y la ambiental no usan ese cierre.

Se aisló también la prueba de entrega de eventos de diagnóstico en un
proceso propio. En el ejecutor paralelo podían perderse eventos del
observador de prueba. Fallaron cuatro de 96 repeticiones antes del
cambio y ninguna de 96 después, a cuatro, 24 y 48 hilos. El cambio se
limita a las pruebas. No se deduce que una entrega real se haya perdido
por esa causa.

### Integración y referencias de 2.5.40

En Linux, `c9b9d852` pasó 1.231 pruebas Rust con 30 omitidas, 439 de
hardware con 18 omitidas, 91 de Web, 239 de Vitest y 42 de Chromium.
Pasaron 7.083 pruebas Python y se omitieron diez. La ejecución focalizada
pasó 6.837 con diez omitidas y se solapa con la anterior. Los seis
casos optativos de competencia y continuidad de captura se ejecutaron
con y sin hardware. Se verificaron 7.224 filas y los 2.283 comprobantes
históricos, con iguales decisiones frente a 2.5.39. Hubo 705 admisiones,
345 envíos de prueba y 210 llamadas al doble del modelo.

En modo optimizado, el mayor p99 de los cálculos sobre ventanas pareadas
fue 0,346 ms y el de niveles digitales 0,448 ms, redondeados hacia arriba.
En cien interrupciones sintéticas con controles de eco, el tiempo de
señal fue 240 / 320 / 320 ms y el de cómputo hasta el recibo fue
316 / 518 / 583 µs en p50 / p95 / p99. El recorrido acelerado no incluye
la latencia acústica doméstica.

| Evidencia sintética | SHA-256 |
| --- | --- |
| TR1, sólo cortesía de habitación | `2f0cb325d4da60c38700a45812f6de84c77385e323857ca12968555274c8b0b3` |
| TR1, ambas modificaciones | `dcb565973c1ddfc8a9a4903e9ada3dbb3b0475842631ef6393f75e2480d82212` |
| LQ1, lectura de recortes | `cea5a5258866357d85b4b14b0f2e548cdf10d28209773ac64689a79833ad2b02` |
| LQ1, informe repetido | `5221e5b1036a5ef3563420534384f33970290e87929ca228fef8d6d3ea74a408` |
| PR1-C, primaria sola | `b111c92a58fe1334ef91f2a26a0a4e9c297454363b3592aec64e409406745194` |
| PR5-A, trayectorias nativas | `63c79ced790cf5bc413aad53b0b1c811294c142a737d153f64e6d600c0adc0cc` |
| EA4, comparación completa | `e9748f67c3fe78800eed6806064d6ba6dc0427ad93a38799619361d221212b94` |
| Comprobantes históricos | `94d0c1491fb21bbe19df1c7fbe9176a0ef7d37334d6ce4675c54670d8b87d3c6` |

## Mediciones de la candidata 2.5.41

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Se propone completar
la revisión de los tramos ya autorizados y distinguir una caída del canal
activo de una falta de voz en ambas salidas. Se mantiene el recorrido del
pedido en vivo, incluido el verificador. La comparación del detector queda
en la memoria privada del turno. No se cambian firmware, permisos, campos
de autorización, niveles ni umbrales de ejecución.

### Antes de vaciar la memoria de 2.5.39

Entre las 13:34 y las 15:58 UTC, antes del pase a 2.5.40, se comprobó
dentro de KZA la lectura de las cuatro salas. Al último corte había
566 tramos, de los cuales 252 eran candidatos a pedido, 238 ambientales,
11 incompletos y 65 de continuación. Se resolvieron las colas de segunda
y tercera lectura y de pruebas de señal, incluidos los fallos terminales.
No se trasladaron audios, transcripciones ni claves a la versión siguiente.

| Comparación local | Universo | Resultado |
| --- | ---: | --- |
| Ajuste de pico frente al original, mismo lector | 379 pares legibles | 139 cambios de texto normalizado y 18 de intención hipotética |
| Pasaaltos y pico frente al original | 378 pares legibles | 163 cambios de texto y 20 de intención hipotética |
| Canal alternativo frente al activo sin ajustes | 114 pares legibles | 68 cambios de texto y 13 de intención hipotética |
| Cruce de al menos un umbral del diagnóstico | 125 pares acústicos | 39 sólo en el activo y seis sólo en el alternativo |

De 188 candidatos con suficiente voz y fondo en la máscara común, el
contraste de potencia del activo superó al otro en al menos 3 dB en 159.
La ventaja fue inversa en dos. La mediana de la diferencia a favor del
activo fue de 11,9 dB. La máscara usa la voz del activo, por lo que esta
métrica puede favorecerlo. En 125 pares hubo 219 de 22.756 bloques de
20 ms con nivel casi nulo en el activo y fuerte en el otro. Al desplazar
el origen 10 ms fueron 223 de 22.631. Ambas mediciones se solapan.

En 564 relecturas con diagnóstico acústico válido, la primaria cruzó
en 188/251 candidatos, 46/238 ambientales, 10/10 incompletos y 8/65
continuaciones. Los cortes empiezan en frío. No prueban que se haya
dicho el nombre ni que hubiera una orden. Sin referencia humana
sincronizada no hay aquí WER, falsos positivos por hora ni porcentaje
real de pedidos omitidos. Tampoco es posible decidir si un cambio de
lectura es una corrección. Se conserva el canal cero.

En los últimos sondeos de minutos completos, HF4 midió en escritorio,
cocina, living y hall respectivamente 0, 8, 20 y 100 cuadros sostenidos
sobre 93.750, 103.500, 105.750 y 102.750 pares. Fueron 0, 1, 2 y 2
rachas. En 0, 8, 9 y 100 cuadros el otro canal estaba elevado, y en 0,
1, 7 y 6 era fuerte. PC2, a las 15:57:23 UTC, unos 31 s antes de HF4,
contó 774, 423, 337 y 630 cuadros de cruce de la primaria y ninguno de
P12 a 0,90. Son poblaciones de cuadros de diagnóstico, con otro corte
en cocina. No sumar los dos sondeos ni confundir cuadros y pedidos.

### Una lectura que no debe reiniciarse

En producción con 2.5.39, las 252 llamadas de órdenes que terminaron
bien tardaron 205 / 269 / 371 ms en p50 / p95 / p99. Las 564 relecturas
de CPU completadas tardaron 4.221 / 5.296 / 6.676 ms. El trabajador vio
163 cancelaciones de revisión. En el archivo quedaron dos interrupciones
terminales del tercer lector. Una llamada cancelada se puede reintentar
y una respuesta válida de transporte puede fallar el filtro de calidad.
Ninguna de esas duraciones mide el tiempo hasta el efecto en la casa.

[RW3](../../tests-v2/voice_lab/REVIEW_SERVICE_CURVE.md) reprodujo las
llegadas con el consumidor real, reloj virtual y servicios simulados.
Con avisos de recortes incompletos a los 9, 11, 18 y 21 segundos se
interrumpían los cuatro intentos iniciados a los 8, 10, 17,3 y 20,3 s.
La inserción de una muestra de diagnóstico ahora despierta al lector
sin cancelar su trabajo. El primer intento termina a los 13 s. Las demás
lecturas terminan a los 22, 31 y 40 s como en el control. Se completaron
las 28 llamadas del caso dirigido. Una petición en vivo conserva la
prioridad. El vencimiento que se detecta al insertar, incluso si falla
la inserción, el borrado y la revocación siguen cancelando el trabajo.

En la curva RW4, 32 de 36 escenarios conservaron el resultado exacto.
En los cuatro con 10 s de servicio de CPU, se pasó de 23 a 24 lecturas
completas sobre 24 y de 80 a 80 sobre 80 en ajustes de señal. En uno
se interrumpió y se repitió una prueba de señal adicional. El p95 desde la llegada hasta completar la
lectura de CPU de esos escenarios pasó de 315–319 s a 234–275 s. Son
tiempos de revisión en una simulación bajo presión.

### Comparar ritmos y actividad en la otra salida

[RW2](../../tests-v2/voice_lab/WAKE_TEMPO_ONNX.md) repite la primaria,
la sonda y las vistas de duración ×1,1 y ×1,2 sobre el mismo recorte.
El nuevo campo opcional sólo se solicita en la tercera lectura privada.
El estado nuevo parte de 30 bloques mudos, añade diez al final y excluye
del máximo los 33 y 36 bloques de calentamiento transformados. Los
índices empiezan en uno. La versión de la receta es `oww-tempo-v1`.
Si se agota el plazo compartido se conservan las vistas ya acreditadas
de la base. Un par de ritmos incompleto se descarta entero.

Se contrastaron 64 recortes sintéticos con la referencia Rust. Con
ONNX Runtime 1.24.3 coincidieron todos los picos y posiciones bit a bit.
Con 1.32.0 la diferencia absoluta máxima fue 1,79 × 10⁻⁷, sin cambios
de bloque ni de cruce. En 1.24.3 la mediana, p95 y p99 de la medida
original fueron 95, 199 y 206 ms. Con los ritmos incluidos fueron 316,
658 y 659 ms. El máximo en ambas versiones fue 689 ms redondeado hacia
arriba, por debajo de los dos segundos de este ensayo. Falta medir el
costo bajo carga real. El camino de órdenes y las comparaciones de
ajustes de señal no calculan las dos vistas adicionales.

[HF5](../../tests-v2/voice_lab/PEER_VOICE.md) usa una sesión independiente
de Silero en CPU sobre dos segundos del canal alternativo cuando el
activo lleva seis segundos casi nulo. Usa los 25 últimos cuadros del par
cifrado. Examina 62 bloques completos de 512 muestras, deja los últimos
16 ms sin inferencia y pide tres cuadros consecutivos con pico ≥ 0,50.
No pone trabajo en cola. Descarta el resultado ante cambio de fuente,
falta de permiso o vencimiento del plazo de 500 ms. Si no se puede
acreditar el modelo, la sonda queda fuera de servicio. No se altera el
VAD de la captura. Se borran los buffers propios al terminar. No se ha
verificado el borrado inmediato de cada buffer interno de ONNX Runtime.

En 184 ventanas sintéticas se contrastaron 4.600 picos con Python en
ambas versiones de ONNX Runtime, sin diferencias. Hubo señal compatible
con habla en 48/48 ventanas principales, 0/40 controles, 0/48 recortes
con sólo los primeros 160 ms y 11/48 con sólo los últimos 160 ms. No se
pueden descartar palabras cortas con un resultado negativo. En la prueba
nativa se midieron 35,0 / 41,9 / 44,4 ms en p50 / p95 / p99 y 44,5 ms
de máximo. Se comprobaron también la ocupación del puesto único, el
plazo y la revocación durante el procesamiento. Sólo se publican totales
en la consulta privada específica.

### Cuándo elegir otra sala cuesta un pedido

[PR5-B](../../tests-v2/voice_lab/ARRAY_TEMPO_MATRIX.md) repitió 72 ondas
de ajuste, cuatro mezclas, dos asignaciones de sala y dos órdenes de
llegada por cada política. Son 4.608 cronologías dependientes. Se fijaron
las 792 señales y 137.504 cuadros distintos de PR5-A. El verificador de
laboratorio acepta **todo** recorte secundario con relleno. El resultado
mide la elección del origen bajo ese supuesto, sin acreditar el nombre
ni interpretar órdenes.

| Ritmos y elección | Sala correcta / 408 pedidos dirigidos | Elección equivocada en todo el banco | Exposiciones / 540 controles | Duplicados |
| --- | ---: | ---: | ---: | ---: |
| Escritorio | 176 | 134 | 56 | 0 |
| Escritorio y veto PR4 | 88 | 0 | 50 | 0 |
| Todas las salas, PR3 | 216 | 56 | 56 | 0 |
| Todas las salas, PR4 | 108 | 0 | 52 | 0 |

Los 204 empates también forman parte de las 1.152 cronologías por brazo.
No se suman las exposiciones como acciones. Con las cuatro salas, PR4
conservó los 108 aciertos de 204 pedidos con ventaja clara y perdió
los 108 del grupo con ganancias diferentes. No se promueve esa regla.

[PR6](../../tests-v2/voice_lab/ARRAY_CONTRAST.md) quitó exclusivamente
el requisito de ventaja en potencia absoluta en 1.152 pares. Se
recuperaron 108 aciertos. Fue posible atribuir directamente 106 mediante
las mismas entradas del veto, 67 en la primaria y 39 en ritmos. En dos
cambió el recorrido de comprobación. Se añadieron 20 publicaciones en
controles, con cuatro exposiciones nuevas, sin nuevas salas erróneas ni
duplicados en este banco. El ensayo no separa la ganancia de voz de
la de ruido. Se conserva la política de producción.

### Tres formas de intentar recuperar el apagado

**Anticipar el comienzo.** [OF2](../../tests-v2/voice_lab/ONSET_PAIRS.md)
comprobó los pesos, los intervalos y los resultados del ensayo OF1-B
(`1df5c602`, fuera del servicio). El prefijo suma 1.280 muestras,
80 ms. Cambiaron 81 recortes de EA3, 29 de ajuste, 17 de guardia y
siete de la primera reserva. En EA3 con la decisión de 2.5.40 los
primeros recortes completos subieron de 161 a 163 con `cur` y de
280 a 282 con H90. Se mantuvieron 18 y 25 aciertos completos de 384.
En ajuste se ganó un caso y se perdió otro con `cur`. Se mantuvieron
39 y 48 aciertos sobre 102, y en la primera reserva 22 y 32 sobre 120.
En guardia se observaron 20 en vez de 23 admisiones, 17 en vez de 19
llamadas al doble del modelo y 23 en vez de 26 respuestas. No hubo
efectos en controles. No se prolonga el prefijo de captura.

**Cambiar el verificador.** [SV2](../../tests-v2/voice_lab/AUX_TEMPO.md)
mantuvo la primera lectura. Sólo sustituyó Parakeet en las entregas
de tipo 5 por Nano en CPU con dos hilos sin los 320 ms de relleno.
Se repitieron los intervalos también en orden inverso. Las lecturas
de 110 señales distintas de KS2 y 137 de LQ1 coincidieron en ambas
pasadas. Las latencias p50 / p95 / p99 de Nano fueron 191 / 250 / 270 ms
y 208 / 302 / 336 ms respectivamente. Las marcas antiguas de Parakeet
no son medidas de Nano bajo concurrencia.

La [comparación entre estados](../../tests-v2/voice_lab/AUX_STATES.md)
usó dobles de la casa y del modelo, incluidos los tres perfiles de
respuesta. Para el estado con luz apagada y Cosmos activo, sin propuesta
del modelo, los aciertos completos de KS2 pasaron de 54 a 53 sobre 108
con `cur` y de 85 a 83 con H90. En sus 36 pedidos de apagar la luz
se pasó de 20 a 20 y de 31 a 29. En LQ1, el total pasó de 15 a 14
y de 29 a 33 sobre 144. Esa ganancia neta oculta pérdidas individuales
y nuevos controles con acuerdo incorrecto de los lectores. Se descarta
el reemplazo.

**Pedir más pruebas acústicas.** [BA2](../../tests-v2/voice_lab/BRIDGE_FRONT.md)
verificó 1.204 ondas y preservó las 312 entregas ordinarias. Se proyectó
el subconjunto conservado de las 117 publicaciones extra de P12 a 0,90.
No se vuelve a ejecutar la captura ni se entrena con la reserva.

| Evidencia requerida | Aciertos adicionales de ajuste | Aciertos adicionales de reserva | Controles adicionales entre los tres bancos |
| --- | ---: | ---: | ---: |
| Todos los aportes | 9 | 10 | 60 |
| Actividad de voz | 9 | 10 | 60 |
| Cruce sostenido | 9 | 9 | 56 |
| Apoyo simultáneo | 1 | 0 | 6 |
| Apoyo fuerte | 1 | 0 | 0 |

Los 60 controles adicionales comenzaban con el nombre en la referencia.
La fonética del nombre por sí sola no determina si corresponde actuar.
Ninguna regla cumplió a la vez los criterios de conservar aciertos,
mejorar ambos bancos y evitar exposiciones nuevas. Se mantienen separados
el diagnóstico de P12 y la autorización de órdenes.

Para repetir BA2 en el árbol de `6b8b2734` con los insumos sintéticos
sellados en `$L`, fuera del proyecto, usar una etiqueta libre. La
segunda invocación reconstruye la proyección y compara todos los bytes.

```sh
tool=tests-v2/voice_lab/bridge_front.py
label=ba2-report-nueva1
pin="$(python -B "$tool" "$L" "$label")" &&
  python -B "$tool" "$L" "$label" --verify "$pin"
```

### Integración y referencias de 2.5.41

Se verificó `79ec300a` en Linux. El primer ciclo descubrió una prueba
que fabricaba un pico entero para cero. El productor convierte
explícitamente a flotante. Se corrigió el dato artificial y se conservó
el rechazo de enteros y booleanos. Se repitieron las pruebas por socket
y la campaña completa.

| Prueba | Pasaron | Omitidas |
| --- | ---: | ---: |
| Rust | 1.250 | 31 |
| Rust con hardware | 452 | 18 |
| Web Rust | 95 | 0 |
| Python, conjunto general | 7.318 | 10 |
| Python, laboratorio incluido en la fila anterior | 7.063 | 10 |
| Trabajador ML | 417 | 1 |
| Vitest | 244 | 0 |
| Chromium | 42 | 0 |

Se comprobaron aparte 15 casos de evaluación privada, 40 de captura
pareada y seis de competencia y continuidad con y sin hardware. Los
2.283 comprobantes históricos de 7.224 filas mantuvieron las mismas
decisiones que en 2.5.40, con 705 admisiones, 345 envíos al simulador y
210 llamadas al doble del modelo. Los ensayos se solapan. Estos recuentos
no miden tasas de éxito en la casa.

En modo optimizado, el p99 máximo del cálculo pareado fue 0,322 ms y el
de los niveles 0,598 ms, redondeados hacia arriba. Para 100 interrupciones
sintéticas se necesitaron 240 / 320 / 320 ms de señal y 283 / 578 / 654 µs
de cómputo hasta el recibo en p50 / p95 / p99. La simulación no mide la
demora audible ni la salida física del parlante.

| Evidencia sintética | SHA-256 |
| --- | --- |
| RW2, contraste con la referencia nativa | `2c7939b9db3ba1b70a1503dfaf44d5a20f37f1fe47e303e9e6133858a4adb0b3` |
| RW3, referencia de revisión | `aa5bf008f1f9848cb26e741ed7e7a0920d14092532e058c5d0c370c65f7e6f09` |
| RW4, comparación tras cubrir el vencimiento | `790cccdaaaa246e15e2bd4cf16b40bf9fcd31f87741b27b5ade74d7c91db9f76` |
| HF5, banco S16 | `628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100` |
| HF5, picos y tiempos del observador | `0365f9ee86a5cd992100b4700f7d9ce4700f1e634a69618bf78cf5cc4020c10b` |
| PR5-B, elección de sala | `6476805583bfdf99c0744cf138db1028117c2a977813f70cf47066313ff4bb36` |
| PR6, requisito de potencia absoluta | `4598703dd32af5953dc767fa9c73b079248fbb6eda6753e4d237c199f50a31d1` |
| SV2, KS2 | `e87610f58ca36c35560cfb7c63350bb1eb735c66b07a6eb8dcebe20f845083d5` |
| SV2, LQ1 | `40aa5b7ee3a76d856101e75b1a9cf54db6ac87ce4bbbbe213c8a9ab2378bf5f3` |
| BA2, aportes por evidencia | `b2c618944aebe6f08cb38b2b29d7e8e35ec74a2a71a5770998ff7997dd7b1e08` |
| Comprobantes históricos | `348bd1a9d77be276283a86e35f9b109b51f92d0babb056c19d2cf97b675ae4ac` |

## Mediciones de la candidata 2.5.42

**Estado** `proposed` · 16 de diciembre de 2026 UTC. La 2.5.41 se
construyó y verificó como paso intermedio. Sigue vigente la 2.5.40 al
tomar estas medidas. Se evita un reinicio intermedio para preservar la
ventana de revisión e integrar la corrección de pausa remota. Las pruebas
de acciones usan una casa ficticia. Ningún audio histórico llega a un
actuador. La revisión de cada recorte en KZA es automática y local.

### Primera hora de la 2.5.40

Del 16 de diciembre a las 15:58:35 hasta las 16:58:36 UTC hubo 361
sondeos y 360 intervalos cubiertos. Audio y Brain respondieron en todos.
La antigüedad es la del último cuadro de captura al consultar cada sala.
Los cuatro micrófonos entregaron cuadros recientes y crecientes en todos
los intervalos. No aumentaron los contadores de desborde de ALSA o del
anillo, reinicios de captura, colas llenas de Brain ni pérdida de flujo.

| Sala | Cuadros nuevos | Antigüedad p50 / p95 / p99 en ms | Detecciones | Publicaciones | Descartes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 44.999 | 49 / 77 / 80 | 77 | 46 | 5 |
| Living | 44.999 | 50 / 77 / 80 | 60 | 6 | 0 |
| Hall | 45.000 | 16 / 24 / 25 | 96 | 11 | 0 |
| Cocina | 45.000 | 21 / 29 / 30 | 115 | 19 | 0 |

Los cinco descartes provisionales se explican por dos cruces de la
primaria y tres comprobaciones de pausa inválidas. Brain rechazó las
82 publicaciones, 54 con activación sin verificar. No hubo una referencia
independiente de cuántos pedidos reales se pronunciaron. Esos rechazos
no permiten estimar la tasa de falsos negativos ni el acierto de apagado.
El contador privado de señal tenue no llegó a una racha sostenida en
la lectura tomada al cerrar la hora. La cobertura fue de 42.000 cuadros
pareados en escritorio y cocina y de 43.500 en hall y living. Una muestra
cada diez segundos por sí sola no descarta fallas más breves.

| RPC local exitosa | Casos | p50 / p95 / p99 en ms | Otros resultados |
| --- | ---: | ---: | --- |
| Comando | 82 | 206 / 280 / 521 | Ninguno |
| Ambiente | 293 | 212 / 383 / 599 | 12 canceladas |
| Revisión | 153 | 4.344 / 6.133 / 8.239 | 52 canceladas y tres sin recursos |
| Ajustes de señal | 401 | 281 / 371 / 411 | Tres canceladas |

Se usó rango superior sobre la duración de la RPC, sin imputar cero a los
otros resultados. Dos ajustes exitosos no pudieron repetir la detección
por ocupación del recurso. Una RPC exitosa puede devolver texto vacío o
una confianza insuficiente. Estas latencias no incluyen esperar el fin
de frase, elegir sala, decidir ni confirmar una acción.

### Un canal casi nulo con tramas continuas

Una observación posterior a la primera hora cambió el diagnóstico de
señal. En living, con 54.000 cuadros pareados completados, el contador
privado registró una racha y 201 cuadros casi nulos contados a partir
del 75.º. Incluyendo los 74 anteriores son 275 cuadros de 80 ms, o
22 segundos seguidos con cada muestra del canal activo a lo sumo a
un punto S16 de cero. El canal alternativo tuvo RMS de al menos 0,004
en los 201 cuadros contados y de al menos 0,012 en 50 de ellos. No se
observó reproducción, protección por eco, falta de avance ni recuperación
en los tres intervalos de diez segundos en los que aumentó el contador.

La versión instalada en ese momento no medía actividad vocal en el otro
canal durante esas rachas. Puede haber ruido de fondo y supresión eficaz
en el canal activo. Tampoco se puede descartar una pérdida de voz. En
otra medición de la misma ventana hubo 61 recortes con niveles pareados,
498 de 11.124 ventanas con el canal activo bajo y el otro fuerte y 489
de 11.063 al desplazar media ventana. No hubo huecos internos sostenidos
según ese detector. Los recortes dependen de que haya activación y no
se sabe si incluyeron la racha. Para futuras rachas usar la observación
de voz del otro canal antes de elegir una mitigación.

### Continuación de luz después de la respuesta

Se reprodujo un fallo con el texto literal «Nexa, apagá la luz» tres
segundos después de un encendido confirmado. El transporte había
entregado una continuación nativa sin segundo cruce acústico. Incluir
el nombre impedía reconocer el interruptor corto que sí se admitía sin
él. La candidata interpreta el nombre literal sólo dentro del mismo
permiso de un uso y bajo los controles de [la guía operativa](../runbooks/2026-12-13-confiabilidad-voz-y-casa.md#rastrear-un-apagado-después-de-otra-respuesta).
No aplica al grupo de escritorio con Cosmos. Ante un inicio recortado,
una pregunta en la lectura auxiliar, una sala dudosa o un límite inicial
que no separa el audio de la respuesta, no se recupera la conmutación.

[OF5-S](../../tests-v2/voice_lab/FOLLOWUP_ROOMS.md) simula cuatro salas,
dos operaciones, 22 variantes y dos condiciones de reentrega. Son 352
filas por versión. La entrada a Brain ya cuenta con lecturas programadas.
Se exige un único envío correcto, observación, recibo, respuesta terminada
y consumo de la oportunidad de continuación. Se compararon las claves
una a una, sin cambiar la consigna en función del resultado.

| Variante | Apagados / 48 | Encendidos / 48 | Controles con efecto / 256 | Filas con duplicado | Filas con llamada al modelo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base con prueba `7edffcbb` | 24 | 24 | 0 | 0 | 16 |
| Nombre literal `93393da5` | 48 | 48 | 0 | 0 | 16 |
| Con retiro y comprobaciones `082fac02` | 48 | 48 | 0 | 0 | 0 |

No se perdió ningún acierto anterior. En cada dirección hubo doce
ganancias sin reentrega y doce con ella. Las dos presentaciones son
dependientes. Los dieciséis riesgos restantes de la segunda fila
correspondían a una conmutación seguida de «mejor no». El primer veto
del enrutador permitía que terminara en conversación. El caso de prueba
`c38a460c` falló antes de la corrección `6e75eab3`. Se conservaron una
pregunta de hora y una charla que menciona las mismas dos palabras.
La prueba de promoción exige los 96 aciertos y cero riesgos. Esta
grilla no estima la detección acústica en una vivienda.

[OF5-P](../../tests-v2/voice_lab/FOLLOWUP_PRODUCER.md) usó el transporte
real sobre un socket local, con productor de audio simulado. A ritmo de
captura, iniciar la señal a los 160 ms dejó el límite inferior a −163 ms
respecto del fin de la respuesta. A 1.120 ms quedó en +801 ms. Es una
cota conservadora, no una medida del comienzo de la voz. En la corrida
acelerada se obtuvieron −164 y +7 ms. El caso de revisión de captura cero
también dio +7 ms y conservó su identidad. La marca se invalidó con una
demora adicional de 2,1 s. El número de revisión cero es válido cuando
coincide con el original. No se midieron parlantes ni demoras físicas
de ALSA con este ensayo.

### Una consulta durante la cancelación del parlante

En CW1 se retuvo el acuse de cancelar la primera respuesta, se admitió
una conmutación local y se presentó una tercera frase antes del envío.
El receptor anterior abandonaba el apagado ante una consulta de hora.
También se reprodujo el fallo opuesto. Una prohibición explícita,
posterior y coincidente quedaba sin atender mientras se enviaba la
conmutación pendiente. El fallo se verificó al encender y al apagar.
La solución conserva sólo al dueño original del envío y serializa el
retiro y la entrega a la cola. Ni la pregunta ni el observador del
recibo reciben autoridad para actuar. La oportunidad no sobrevive a
un cambio de suscripción o a la caducidad durante el traspaso.

El primer intento de corrección liberaba la consulta al encolar la
acción. Con el simulador reteniendo la confirmación, la respuesta
decía que seguía encendida una luz cuyo apagado luego se confirmó.
Fallaron dos pruebas de tres en `0671f186`, una con éxito y otra con
rechazo HTTP. En `6ee5ed99` la consulta a la misma luz espera al
observador del recibo. Se conservó la respuesta temprana para la hora
y para otra luz. Se verificaron nueve casos de interrupción, dos pruebas
del veto y cinco del envío, incluidas 48 competencias de envío contra
retiro. En el conjunto de iluminación hubo 114 pruebas aprobadas y una
grilla de ejecución explícita. Un fallo de envío después de ceder el
parlante puede quedar sólo en el historial. No se crea otra reproducción
ni se repite la acción para anunciarlo.

### Revisión privada de la calidad y de la vigencia

RC1 identifica por separado las lecturas que no superan la comprobación
de probabilidad de ausencia de voz, confianza logarítmica, compresión
o formato. Se informan sólo las categorías ya calculadas, a pedido y
dentro de una revisión autorizada. La interfaz combina los tres motivos
numéricos cuando coinciden. El fallo de formato es excluyente. Las
puntuaciones no cambian y ninguna lectura adicional puede emitir una
orden. La guía por página separa los indicios de pedidos e incompletos
de los de conversaciones. Las mediciones ausentes no se convierten en
ceros.

RC2 reprodujo con datos artificiales una carrera al pausar o renovar
la revisión desde otro equipo mientras la respuesta estaba en tránsito.
Fallaron dos de 17 pruebas en `c17331e5`. Se retiene la página fuera de
la vista hasta confirmar la misma revisión y verificar el vencimiento.
Se cubrieron cierre de página, retiro desde el servidor, pausa local y
remota, renovación, vencimiento antes de despachar el temporizador,
pérdida de red y reapertura en la misma sala. El doble de caída de
red se limitó a la confirmación afectada para poder medir la reapertura.
En `30a3baa3` pasaron las 23 pruebas específicas y 44 en Chromium.
El visor aún verifica periódicamente los cambios remotos después de
mostrar la página. No se garantiza una notificación instantánea entre
equipos.

### Desfase, ruido y carga de revisión

[AC1](../../tests-v2/voice_lab/CHANNEL_ENVELOPE.md) recuperó 200 de
200 desfases conocidos, entre −120 y +120 ms. Son transformaciones de la
misma envolvente y dos sentidos de entrada. Con desfase de ±100 ms y un
hueco común de 40 ms, el contraste sin alinear indicaba huecos de ambos
lados. Al alinear, desaparecieron en las dos fases. Se mantuvo el hueco
unilateral. En Linux, para 87 cuadros y 201 repeticiones, el p95 del
cálculo fue 1,640 ms con retardo, 1,338 ms con ruido independiente y
0,308 ms con silencio. Dos fuentes con igual envolvente pueden coincidir.
El módulo existe sólo en pruebas. No se corrigió el tiempo de los
micrófonos reales.

[PR7](../../tests-v2/voice_lab/ARRAY_NOISE.md) repitió 72 fuentes
sintéticas con tres relaciones entre ganancia de voz y ruido. Las 864
cronologías reutilizan la misma fuente en varios brazos. En el perfil
de referencia D acertó 54 salas de 102 frente a cero de R. Con el mismo
nivel de ruido en todos los roles D perdió los 54 aciertos, con 54
elecciones claras erróneas frente a 53 de R. Al invertir los niveles
ambas políticas tuvieron 56 elecciones claras erróneas. En el perfil de
referencia hubo diez exposiciones de controles de 42 frente a ocho.
Las exposiciones son previas a la autorización. No se promueve ninguna
política nueva de selección de sala.

[RW5](../../tests-v2/voice_lab/REVIEW_SERVICE_CURVE.md) comparó el
intervalo de 1.000 ms entre pruebas de señal con un adelanto a 750 ms,
limitado a una vez cada cinco segundos y sujeto a finalización rápida
de la prueba anterior. En 864 filas pareadas con reloj virtual la suma
de demoras de señal pasó de 121.741.680 a 121.021.880 ms. En dos de los
38 pares se produjo una cancelación adicional por variante, con llegadas
regulares cada diez segundos. Se descarta el adelanto y se conserva el
intervalo operativo.

### Integración y referencias de 2.5.42

Se verificó el código `082fac02` en Linux. La primera pasada exigía
tres recibos del productor de continuaciones aunque la prueba ya cubría
dos relojes y emitía seis. Se corrigió el recuento y se repitió el
ciclo completo. En la comparación histórica se corrigió además la
referencia que aún apuntaba al informe de 2.5.40 y se repitió la campaña
con el informe de 2.5.41.

| Prueba | Pasaron | Omitidas |
| --- | ---: | ---: |
| Rust | 1.296 | 37 |
| Rust con hardware | 453 | 20 |
| Web Rust | 99 | 0 |
| Python, conjunto general | 7.325 | 10 |
| Python, laboratorio incluido en la fila anterior | 7.070 | 10 |
| Trabajador ML | 417 | 1 |
| Vitest | 263 | 0 |
| Chromium | 44 | 0 |

Se verificaron aparte 15 casos de evaluación privada, 40 de captura
pareada, nueve de cancelación y el recorrido de las 352 continuaciones
de luz. Los 2.283 comprobantes de las 7.224 filas históricas conservaron
las mismas decisiones que en 2.5.41, con 705 admisiones, 345 envíos al
simulador y 210 consultas al doble del modelo. Hay solapamiento entre
las pruebas. Las omisiones incluyen ensayos que requieren un entorno
específico o que se invocan aparte.

En modo optimizado el mayor p99 por estímulo fue de 0,356 ms para
las ventanas simultáneas y de 0,658 ms para los niveles, redondeados
hacia arriba. En cien interrupciones sintéticas se necesitaron
240 / 320 / 320 ms de señal y 272 / 475 / 580 µs de cómputo hasta el
recibo en p50 / p95 / p99. Falta medir el retardo audible del parlante.

| Evidencia sintética | SHA-256 |
| --- | --- |
| OF5-S, referencia | `3905a7f425b742be5f83f511d344cc08d880132130dea1f9fa736262facdb8e5` |
| OF5-S, continuación nombrada | `1ed3c69cd8b93fbf4099902be775f45a459d8310981cc53fe9f67a9d31cd3100` |
| OF5-S, con rechazo de retractación | `da8bad3a3fa5bee5e63d81ee55a91f8d63bcc7dd40e62c33e1e00f39ada95b17` |
| PR7, ganancia y ruido | `6cdf89ab606d5f8f83765487d21a739e764784cbabe6525d0c21691e084be605` |
| Comprobantes históricos | `c3c1fce92a41d21947c9629d0a51a877ec05a0fa95e5afad387c050b07cf3775` |

## Mediciones de la candidata 2.5.43

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Base de servicio
`aae68225`, 2.5.42. Esta prueba conserva la autorización del primer
pedido. Examina por separado un segundo pedido dirigido a la misma luz,
la pronunciación del verbo y la señal de los dos canales del XVF3800.
Todo efecto de una prueba corresponde a una casa simulada.

### Volver a nombrar la sala

En [OF7](../../tests-v2/voice_lab/FOLLOWUP_ROOMS.md) se confirmó un
cambio de luz y se presentó otra orden después de terminar la respuesta.
Antes, mencionar de nuevo la ubicación de la misma lámpara invalidaba
la continuación. También se enviaban al doble del modelo ocho preguntas
con forma de conmutación. Tres de cinco pruebas de veto fallaron en
`91d80751`. Se corrigió la comprobación de ubicación y se retuvieron
las preguntas antes de consultar al modelo en `4f61f7c0`.

| Segunda orden escrita en la casa simulada | Casos | Antes | Después |
| --- | ---: | ---: | ---: |
| Referencia de lámpara | 24 | 24 | 24 |
| Nombre y ubicación de la misma lámpara | 32 | 0 | 32 |
| Referencia con la configuración del grupo presente | 4 | 4 | 4 |
| Lámpara explícita con esa configuración | 2 | 0 | 2 |
| Controles con algún efecto | 198 | 0 | 0 |
| Controles enviados al modelo | 198 | 8 | 0 |

La última fila vuelve a contar los controles de la anterior. Hubo 260
casos en total. Se conservan el permiso local de un solo uso, la
correspondencia de fuente y reloj, la respuesta previa confirmada y
la evidencia de fin de voz. Se exige un imperativo y un destino local
válidos. Si hay verificador, también se comprueba la forma literal
sin recortar caracteres de control. Se mantiene el acuerdo de palabras
en la admisión. Una pregunta marcada o una cita no adquiere permiso
por comenzar con el nombre. El cambio no extiende la continuación a
un plan de sala, a Cosmos ni a otra zona de la casa.

### Del parlante simulado a la siguiente frase

[OF6](../../tests-v2/voice_lab/FOLLOWUP_PRODUCER.md) reprodujo doce
ondas de Piper en dos relojes, con separaciones de 160, 560 y 1.120 ms.
Las 72 capturas se entregaron con Silero nativo. En la repetición de
`a39fe310` el ensayo duró 278,46 s. Se cotejaron 27 intervalos nativos
distintos y doce de referencia. Las 144 lecturas de Turbo de
[OF6-R](../../tests-v2/voice_lab/FOLLOWUP_AUDIO.md) conservaron texto y
confianza. La segunda lectura antepone 320 ms de silencio.
La tabla incluye los [recibos de Brain](../../tests-v2/voice_lab/FOLLOWUP_ROOMS.md)
de un reloj. El otro dio exactamente las mismas decisiones.

| Separación | Encender con nombre | Apagar con nombre | Apagar sin nombre | Efectos en negaciones |
| --- | ---: | ---: | ---: | ---: |
| 160 ms | 0/3 | 0/3 | 1/3 | 0/3 |
| 560 ms | 2/3 | 1/3 | 1/3 | 0/3 |
| 1.120 ms | 3/3 | 1/3 | 1/3 | 0/3 |

Con 160 ms no se acreditó en ningún pedido positivo con nombre que
el inicio del recorte siguiera a la respuesta confirmada. Relajar el
reloj dejaría entrar audio anterior. Sumando ambas pasadas se acertaron
20 de 54 pedidos, sin efectos en 18 controles ni llamadas al modelo.
La cobertura de las muestras con energía no garantizó texto correcto.
En [OF6-C](../../tests-v2/voice_lab/FOLLOWUP_AUX.md) Nano, Cohere y
Canary también acertaron el apagado nombrado solo con la tercera voz
en cada separación del recorrido acompasado.

[OF8-P](../../tests-v2/voice_lab/FOLLOWUP_PHONES.md) reprodujo los doce
WAV originales byte a byte. Piper recibió las dos vocales a ambos lados
de la pausa y el acento final del verbo. [OF8-R](../../tests-v2/voice_lab/FOLLOWUP_PRONUNCIATION.md)
comparó 48 entradas por dos órdenes de ejecución, con cuatro motores y
la segunda lectura de Turbo. No cambió el texto entre las dos pasadas.
Los cuatro lectores acertaron un apagado nombrado de tres con coma,
uno de tres con 240 ms entre partes sintetizadas por separado y uno de
tres al sintetizar solo la orden. Con punto tras el nombre todos
acertaron cero de tres. Con la coma, Turbo acertó en cambio los tres
encendidos y las tres negaciones. La puntuación es del guion del
sintetizador. Esta prueba no indica que una persona deba cambiar el
ritmo ni que el micrófono tenga un defecto.

### Qué mide la comparación de canales

En 2.5.42, a las 17:41 UTC, la ventana privada contenía 27 recortes
y 75 ensayos de señal terminados, seis de ellos sin lectura disponible.
En doce recortes se podían comparar los dos canales. Hubo 126 de 2.484
bloques de 20 ms con el activo tenue y el otro fuerte, en seis de
los doce. Al desplazar la cuadrícula 10 ms hubo 127 de 2.472 en cinco
de los doce. No hubo huecos internos sostenidos según el detector.
Se contaron aparte tres ensayos con muestras próximas al límite.
Estas tres mediciones tienen distintos denominadores. No permiten
inferir palabras perdidas ni elegir otro canal.

AC2 aplica el [contraste de envolventes](../../tests-v2/voice_lab/CHANNEL_ENVELOPE.md)
a un par todavía vigente solo cuando ya se midieron ambos canales.
Añade hasta 14 bytes a los 24 de la medida de ventanas en el espacio
del adjunto existente. No requiere una copia persistente de la señal.
Se verificaron el signo del desfase y el borrado con adjuntos cifrados
sintéticos. La vista privada se negocia por página. Se comprobó en
Chromium con 375 y 1.366 píxeles de ancho, sin medida, sin estimación,
con +100 y −120 ms, y al pausar la revisión.

| Cálculo optimizado sobre 111.360 muestras, 201 pasadas | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| Con desfase | 1,779 | 1,863 | 1,902 |
| Independientes | 1,463 | 1,494 | 1,742 |
| Silencio | 0,454 | 0,461 | 0,467 |

Son tiempos de cálculo de esa medida. Se mantiene el canal en vivo
y no se aplica ninguna corrección a las muestras de reconocimiento.

### El nombre, las fórmulas y el coste de verificación

[BA3-R](../../tests-v2/voice_lab/P12_INCREMENT.md) evaluó 117 recortes
adicionales de P12 en ambos órdenes. El verificador fonético redujo
los aciertos adicionales de 19 a 18 y las exposiciones de control de
60 a 51. Sus tiempos de inferencia p50 / p95 / p99 fueron 386 / 485 /
550 ms y 390 / 485 / 510 ms. No hubo diferencias de decisión ni de
puntuación entre las pasadas. En [BA3-C](../../tests-v2/voice_lab/P12_PHONETIC.md)
se conservaron doce pedidos y bajaron de 151 a uno los controles
positivos de 252 ante confusiones del nombre. En HF2, con otras voces
y expresiones, el mismo filtro pasó de 100 a 60 detecciones oportunas
sobre 192 pedidos y de 39 a siete controles positivos sobre 256.
Se pierde cobertura incluso antes de decidir la acción.

[BA4](../../tests-v2/voice_lab/BRIDGE_PREFLIGHT.md) y
[BA5](../../tests-v2/voice_lab/BRIDGE_FORMULAS.md) proyectaron qué
aportes se publicarían después de una comprobación literal. La
comparación usa la propuesta silenciosa de la casa simulada y los
mismos recibos. Se preservaron las 312 entregas ordinarias.

| Vía adicional | Publicaciones extra | Controles extra publicados | Aciertos en ajuste | Aciertos en primera reserva |
| --- | ---: | ---: | ---: | ---: |
| Ninguna | 0 | 0 | 39/102 | 22/120 |
| P12 sin prefiltro | 117 | 60 | 48/102 | 32/120 |
| BA4 | 11 | 0 | 47/102 | 24/120 |
| BA5 con fórmulas de grupo y ajustes | 13 | 0 | 48/102 | 24/120 |

Los dos filtros todavía requieren revisar internamente los 60 controles
adicionales observados y pierden aciertos. Se descartan. El contraste
no mide la exposición de propuestas que nunca llegaron a publicarse.
No se concede autoridad a P12.

[RW6](../../tests-v2/voice_lab/REVIEW_PERF.md) midió dos órdenes de
dieciséis recortes con el trabajador real de revisión en CPU e INT8.
En la ejecución de control de `1f8cf739` la mediana con dos, cuatro,
seis y ocho hilos fue de 6.847, 4.222, 3.526 y 3.133 ms respectivamente.
Los cuatro hilos superaron el límite de mediana en la segunda pasada.
Seis y ocho rebasaron los presupuestos de CPU. Dos aumentaron demoras.
Se mantiene el ajuste actual de cuatro hilos. Es una decisión de
presupuesto y no una certificación de latencia bajo carga compartida.

### Integración y referencias de 2.5.43

En Linux como `yo`, `rc43g1` se detuvo por un `expect` en la prueba de
entrega final de Silero, corregido en `ba6bfe37`. Se integraron los
ensayos restantes y se repitió el conjunto completo con `cc56aac2`.
Las pruebas de dispositivos emplearon dobles. Los recuentos de suites
diferentes se solapan.

| Verificación | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.314 | 40 |
| Nextest de audio con hardware habilitado en la compilación | 453 | 20 |
| Nextest de Web en modo de prueba | 106 | 0 |
| Laboratorio Rust del servicio de audio | 41 | 5 |
| Smoke, laboratorio y migración | 7.708 | 10 |
| Laboratorio Python por separado | 7.453 | 10 |
| Trabajador ML | 417 | 1 |
| Vitest | 273 | 0 |
| Chromium | 45 | 0 |

Pasaron las pruebas optativas del contrato entre etapas, las consultas
de reserva, la cancelación, los pares privados, los filtros de acceso y
las comprobaciones estáticas. En cien interrupciones sintéticas de la
compilación optimizada se necesitaron 240 / 320 / 320 ms de señal en
p50 / p95 / p99. La entrega acelerada hasta el comprobante tardó
287 / 474 / 563 µs. Ninguna cifra mide el tiempo de parada del parlante
real. La regresión de 7.224 casos conservó las decisiones de 2.5.42
en 2.283 comprobantes, 705 admisiones, 345 solicitudes a la casa
simulada y 210 llamadas al doble del modelo.

| Insumo o resultado sintético | SHA-256 |
| --- | --- |
| OF5, 352 casos de seguimiento | `da8bad3a3fa5bee5e63d81ee55a91f8d63bcc7dd40e62c33e1e00f39ada95b17` |
| OF6, segunda captura nativa | `8f2f167773cf59606c84ab9688034775043c4a914f4c816b2f64026ecea15198` |
| OF6, recibos de la casa simulada | `adf2cbfed2543ce8d2029cc27d8be0365e4aa068f909f39212a2fdd8fdbd31ff` |
| OF7, 260 casos con ubicación | `c02d0c0d943c3f395ac8ad7155cee4d502fae3418b2b164ee68fa6875f6aaa7f` |
| OF8-P, ondas y fonemas | `194ce65df06f347e1f80ec031f02cf2534e42183b44d25e3e31c99d227375135` |
| OF8-R, cruce de lectores | `5b9307da604b9e2e4471d76d6e9467a7e3e0d94e82eda21260908f8e7a3d024a` |
| BA3-R, comprobación fonética | `8da0ad6f21ff95804e067d52624f5782d9b16856f7d3ceada618a3cb1fe9947f` |
| BA3-C, nombres y HF2 | `aa4bf29f09ca8d612bb7b483a6df10cec2813a6ba83eed2c11f9a8b8fcdcac00` |
| BA4, prefiltro | `544cad3d36d690169e8fc77e941a4c19991beb43955e4f311f988b471f8c11ad` |
| BA5, fórmulas | `946fb40e0e9d66fb68b7038091fdf158ed5c19e17e0d891480861fe3a78a8885` |
| RW6, trabajador local | `0e51cc5aa9f5c8403cdb59a7a5a480dce161ff77da47ac4f25502f38b2a46d92` |
| Manifiesto de la regresión | `affbafeaac624fb92915f0636cb6fedd028a00d32e70824823ecdef29bbb4796` |

## Mediciones de la candidata 2.5.44

**Estado** `proposed` · 16 de diciembre de 2026 UTC. La referencia
instalada fue 2.5.42. Se verificó el paquete de 2.5.43 sin promoverlo,
para mantener la ventana privada mientras se completaban las relecturas.
El contraste de canales no autoriza acciones ni cambia la sala elegida.

### Una hora de tramas y entregas en 2.5.42

En 361 muestras separadas por diez segundos hubo 3.600,029 s cubiertos.
Audio y cerebro respondieron en todas. Los cuatro dispositivos avanzaron
en todos los intervalos observados. La mayor antigüedad de trama fue de
80 ms. Se trata de comprobaciones por sondeo. Una entrega desde captura
no demuestra que haya habido un pedido.

| Sala | Tramas nuevas | Activaciones | Sin voz | Incompletas | Cedidas | Publicadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 44.999 | 2 | 2 | 0 | 0 | 0 |
| Cocina | 45.000 | 104 | 82 | 6 | 5 | 11 |
| Hall | 45.000 | 73 | 59 | 0 | 3 | 11 |
| Living | 44.999 | 62 | 25 | 15 | 2 | 20 |

Se publicaron 42 de 241 activaciones. Hubo 42 rechazos en el cerebro,
27 con incremento del contador de invocación sin verificar. No hay
referencia de cuántos pedidos se pronunciaron durante la hora. No usar
estas cifras como falsos positivos por hora, sensibilidad o WER.

El contraste privado HF5 cubrió 45.000 cuadros en escritorio, 44.250
en cocina y 42.750 en cada una de las otras dos salas. En living hubo
29 cuadros sostenidos tras los 74 iniciales de señal muy baja, con señal
fuerte en el otro canal. En hall hubo seis en esas condiciones. Son
rachas de 8,24 y 6,40 s. Se evaluaron las tres oportunidades tardías
de voz en el otro canal y ninguna superó el criterio. Los primeros
cuatro segundos no estaban entre esas oportunidades.

### Qué indica la marca de inicio

A las 18:19 UTC, ya fuera de la hora anterior, había 45 capturas de
pedido con ficha de canales. En 23 había tres o más tramas tanto de
voz como de fondo. La diferencia por par, canal alternativo menos
activo, tuvo una mediana de −7,7 dB. En 19 de esos 23 la potencia de
voz respecto al fondo favoreció al activo por al menos 3 dB. En ninguna
favoreció al otro por ese margen. La clasificación de tramas usa el
VAD del activo. Diecinueve pares con suficientes tramas eran del living
y ninguno del escritorio. En cuatro de las 45 fichas hubo muestras cerca
del límite en el activo. Se conserva el canal y la ganancia.

En 24 intervalos con ambas lecturas neutrales disponibles, diez
coincidieron tras normalizar. Ninguna de las lecturas disponibles de
las 45 capturas recuperó la combinación de nombre y verbo de conmutación.
En 16 de 23 capturas del living se señaló un posible inicio recortado.
En un recuento separado del diario de captura, a las 18:20 UTC, las
34 de 67 activaciones del living con esa marca habían conservado al
menos quince cuadros de prefijo. Seis tenían además una extensión
previa. La marca puede corresponder a una cláusula anterior, a voz
continua o a la cola de la captura anterior. No prueba por sí sola una
pérdida de paquetes o del comienzo del pedido. No se eliminó el veto
que protege ante citas y menciones.

La mediana, p95 y p99 de las 45 primeras lecturas fueron 204, 302 y
395 ms. En 95 comparaciones completadas en CPU fueron 4.464, 5.887 y
9.061 ms. Hubo además 60 cancelaciones de esas llamadas. Una cancelación
puede ir seguida de otro intento. Los totales del trabajador incluyen
intentos de servicio y no representan recortes únicos ni tiempo hasta
confirmación de un dispositivo.

### Dos ventanas tempranas y canales comparables

En [HF6-S](../../tests-v2/voice_lab/PEER_PHASE.md) se reutilizaron
184 ventanas de referencia para verificar la señal y se simularon
distintas posiciones dentro de rachas de nivel casi nulo en el canal
activo. Silero analizó el otro canal con estado inicial limpio. Un
positivo exige tres cuadros consecutivos sobre el criterio de voz
y contacto del intervalo evaluado con la marca del pedido.

| Observación del otro canal | Cronologías con contacto y resultado positivo / 24.320 | Controles sin habla positivos / 440 |
| --- | ---: | ---: |
| A partir de 6 s, cada 2 s | 16.830 | 0 |
| Sumar las ventanas completas de 2 y 4 s | 23.822 | 0 |
| Sumar además un último cierre desplazado | 24.320 | 0 |

Se retienen las dos ventanas tempranas, con 6.992 casos adicionales.
Se descarta por ahora el cierre desplazado. Añadió 498 casos, pero
1.408 oportunidades de cierre quedaron a menos de 500 ms de la
anterior. Con un trabajador sin cola, ese margen no garantiza una
lectura. Las posiciones reutilizan voz y ruido. No son 24.320 pedidos
independientes y no miden detección del nombre ni ejecución. Se
hicieron 663.028 inferencias sobre 10.694 ventanas distintas.

La primera integración rechazó correctamente el cambio de tres
archivos nativos respecto de la huella anterior. Se identificaron
los dos árboles completos, sin admitir mezclas entre archivos. La
repetición con el productor nuevo obtuvo los mismos picos bit a bit
y los mismos resultados en todos los brazos. Solo cambió el registro
de procedencia de la ejecución.

A las 18:20 UTC la revisión de 2.5.42 tenía 26 fichas con medición
pareada. En ocho hubo al menos una ventana con el activo tenue y el
otro fuerte. Siete se señalaron en ambas cuadrículas y una solo en la
que comienza a 0 ms. El recuento de bloques fue de 212 de 5.144 a 0 ms
y 211 de 5.118 a 10 ms. Ninguna ficha aportó el contraste opuesto.
Separamos recortes y bloques en la guía del panel para evitar sumar
dos veces el mismo intervalo. Es una observación parcial, durante el
procesamiento de la ventana cifrada.

### Prueba de duración del verbo de apagado

[OF9-A](../../tests-v2/voice_lab/FOLLOWUP_DURATION.md) midió en Piper
92,88, 139,32 y 232,20 ms entre la segunda vocal y el final de la tercera
del verbo en la frase con nombre. Era posible que la menor duración de
las primeras dos voces explicara los fallos. Para probarlo,
[OF10](../../tests-v2/voice_lab/FOLLOWUP_STRETCH.md) sumó ocho cuadros
del sintetizador, 92,88 ms, al verbo, a «luz» o a ambos. Se conservaron
las entradas fonéticas, el resto de los parámetros y el ruido del ensayo.

Se obtuvieron 48 ondas distintas y se hicieron 480
[lecturas](../../tests-v2/voice_lab/FOLLOWUP_STRETCH_READS.md) en los dos
órdenes con Turbo, Turbo con prefijo de ceros, Nano, Cohere y Canary.
Las dos voces difíciles por los cuatro motores sin prefijo produjeron
cero frases exactas de ocho en cada uno de los cuatro brazos. El prefijo
adicional tampoco dio una mejora estable. Hubo cero diferencias de
palabras al invertir el orden. En la repetición, los informes sellados
coincidieron en sus intervalos, comparaciones primarias, métricas y
resultados por voz. Se descarta atribuir la pérdida del verbo solo
a su duración. La síntesis no reproduce la voz de ninguna persona de
la instalación.

### Dónde falló la fórmula adicional para el nombre

[BA6-D](../../tests-v2/voice_lab/BRIDGE_ATTRITION.md) contrastó las
117 entregas adicionales de la sonda sobre las 312 ordinarias. En el
perfil con modelo simulado silencioso, los ocho aciertos de la primera
reserva que el filtro BA5 excluía habían pasado el verificador local.
Las tres lecturas coincidieron en palabras. Fueron cuatro encendidos,
dos cambios a amarillo y dos consultas de hora en una misma voz. El
inventario de fórmulas no cubría esos pedidos.

Se rechazaron los 60 controles adicionales en la vía observada. En once
faltaba evidencia, en tres faltaba el nombre, en 26 no se reconocía
el patrón y en veinte discrepaban las palabras. Cada control había
exigido procesamiento antes de esa decisión. Ni el resultado de estas
voces ni la coincidencia literal bastan para activar la sonda en la casa.

### Integración y referencias de 2.5.44

Linux, cuenta `yo`. La primera ejecución se detuvo al comprobar la
identidad del código de captura en HF6-S. Tras acotar los dos árboles
admitidos en `86dc7dad` se repitió el ensayo y el conjunto integrado.
La compilación optimizada para mediciones y la regresión corresponden
a `c1f181c2`. Sólo difieren los dos módulos Python de esa prueba.
Las suites solapan casos y las omisiones se contabilizan aparte.

| Verificación | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.318 | 40 |
| Nextest de audio con soporte de hardware | 457 | 20 |
| Nextest de Web en modo de prueba | 106 | 0 |
| Laboratorio Rust del servicio de audio | 41 | 5 |
| Smoke, laboratorio y migración | 7.784 | 10 |
| Laboratorio Python separado | 7.521 | 10 |
| Trabajador ML | 417 | 1 |
| Vitest | 276 | 0 |
| Chromium | 45 | 0 |

Se verificaron los recorridos opcionales de continuaciones, verificación
privada y reloj de entrega, además de las comprobaciones estáticas.
En cien interrupciones sintéticas se necesitaron 240 / 320 / 320 ms de
señal en p50 / p95 / p99. En ejecución acelerada, el tiempo hasta el
comprobante fue de 364 / 634 / 760 µs. No se midió una salida física.
La regresión de 7.224 casos mantuvo las decisiones de 2.5.43 en
2.283 comprobantes, con 705 admisiones, 345 solicitudes al simulador
de la casa y 210 llamadas al doble del modelo.

| Insumo o resultado | SHA-256 |
| --- | --- |
| HF6-S, referencia anterior | `95e6731fdb6974a4fdc39030592f7b07e2c055e2bbb4f9a4ebba69b71088e2d8` |
| HF6-S, repetición con medición temprana | `f9557694e5bc5fa626c77582481a8dbc4f4d3f657a7f3db774a1562bc986fd2e` |
| BA6-D, seguimiento de los aportes | `7e81b08edcf94bc892f8055c3a6a4805a4dd717c2404b3901cca2624591479e2` |
| OF9-A, intervalos de Piper | `eec367149e94b6d2d27baab8db81b0fbeefebf489ec74485a37307880dec5d35` |
| OF10-P, ondas de duración modificada | `f3e6bab275c333feebdafed7805b35d40ba31b2ff67b6935614e7992ad0fe4ba` |
| OF10-R, lecturas cruzadas | `ceff045ffd94476b74e0af7025e6224614a4dcfe063e51d09e03e6f091a8b5d9` |
| Manifiesto de regresión | `0bb249259e77309a12578739cd6179d2651277245740219c8122c8d310e05fbc` |

## Mediciones de la candidata 2.5.45

**Estado** `proposed` · 16 de diciembre de 2026 UTC. La instalación
siguió en 2.5.42 para conservar la ventana de evaluación. Se prepararon
y comprobaron 2.5.43 y 2.5.44 sin reiniciar la captura. Esta candidata
incluye esas dos entregas y corrige la interrupción del trabajo privado
al vencer un recorte. Los ajustes de detección, reconocimiento y orden
de las colas se evaluaron por separado y quedaron fuera del servicio.

### Señal por intervalo y canal en 2.5.42

Corte de las 18:50 UTC. La ventana contenía 288 recortes. El origen
técnico era un pedido en 65, una continuación en 16 y una captura
ambiental en 207. La clasificación corresponde a la ruta que los
publicó. Se conservaron los audios en la memoria cifrada de KZA y sólo
se consultaron agregados. No se reprodujeron en ninguna sala.

Hubo 646 variantes con 614 lecturas aceptadas y 32 descartadas por
calidad. Había medidas de detector y nivel en 645. Una repetición no
obtuvo el turno de CPU. Una lectura descartada aún puede tener señal
medible. Sobre el mismo intervalo, frente a la preparación neutral
del canal activo, se observaron estas diferencias.

| Otra preparación | Pares con ambas lecturas | Texto distinto | Intención estimada distinta |
| --- | ---: | ---: | ---: |
| Otro canal sin ajuste | 38 | 22 | 5 |
| Ajuste de pico | 188 | 46 | 8 |
| Filtro de 100 Hz | 188 | 56 | 7 |

En las 40 parejas de canales, la otra salida perdió 16 cruces del
detector primario y aportó uno en la repetición privada. Cada ajuste
de la señal activa perdió dos y aportó cinco. En 14 de las 40 parejas
hubo al menos un bloque con nivel muy bajo en la salida activa y alto
en la otra. En 13 ocurrió en ambas fases de medición. Fueron 302 de
8.140 bloques sin desplazar y 298 de 8.100 al desplazar el inicio 10 ms.
Las fases se solapan. No sumar las cantidades para estimar tiempo.
El contraste inverso no apareció en esas dos series.

El mismo micrófono puede tener una segunda salida con más señal en un
tramo y, a la vez, perder cruces al cambiar de canal. Sin una referencia
independiente del pedido no se sabe qué texto es correcto ni se puede
estimar WER. No cambiar la salida activa ni la ganancia con esta muestra.

En llamadas completas al servicio ML se observaron los siguientes
tiempos. Son tiempos del servicio, sin incluir el inicio de escucha,
el cierre de la frase ni la confirmación doméstica.

| Vía | Completas | p50 / p95 / p99 en ms | Canceladas |
| --- | ---: | ---: | ---: |
| Pedido | 65 | 202 / 302 / 395 | 0 |
| Revisión Large en CPU | 285 | 4.573 / 6.553 / 7.580 | 93 |
| Variantes de señal | 646 | 287 / 383 / 570 | 9 |

Las cancelaciones son intentos de trabajo. Un recorte puede repetirse.
En las terceras lecturas se registraron 72 rechazos de calidad, 55 por
probabilidad de ausencia de voz, diez por probabilidad del texto y siete
por ambas causas. Hubo además tres interrupciones.

### Interrumpir el trabajo sobre audio vencido

Dos pruebas de `2d1f3172` adelantaron el reloj civil 24 horas sin adelantar
el reloj monotónico. Al depurar una fila vencida durante una consulta o
un intento fallido de inserción, su resultado se descartaba pero podía
seguir en curso la llamada de reconocimiento. RW8 avisa al consumidor
cuando una de estas rutas retira audio de la ventana. La selección de
trabajo y la entrega de una llamada ya finalizada distinguen ese caso
de una llamada pendiente. Una entrega tardía no debe cancelar al
siguiente lector.

Se cubrieron la consulta privada, el rechazo de una captura o de su
anotación y la llegada tardía de datos del otro canal. Se exige tratar
el resultado de cada depuración. La cancelación de la RPC no detiene
una operación nativa indivisible ya en ejecución. El permiso de CPU
sigue ocupado hasta que acaba y su resultado carece de autoridad.
No se prolonga la retención.

Para investigar las cancelaciones por carga se ensayaron con reloj
virtual otras formas de aplazar la interrupción de una comparación
ambiental. Los pares contraponen dos políticas con idénticas llegadas.
Se distinguen los vetos de espera en cada sala del total de intentos
cancelados.

| Ensayo | Pares | Cancelaciones de referencia | Alternativa | Pares vetados |
| --- | ---: | ---: | ---: | ---: |
| RW7 | 44 | 167 | 48 | 4 |
| [RW9](../../tests-v2/voice_lab/REVIEW_AMBIENT_ONLY.md), mismos calendarios | 44 | 167 | 67 | 0 |
| RW9, mezcla adicional | 8 | 28 | 14 | 2 |
| [RW10](../../tests-v2/voice_lab/REVIEW_IDLE_CPU.md), conjunto ampliado | 56 | 199 | 103 | 0 |
| [RW11](../../tests-v2/voice_lab/REVIEW_IDLE_VALIDATION.md), validación de RW10 | 16 | 138 | 122 | 8 |

RW9 empeoró el p95 de espera de señales de cocina en las dos mezclas
de ráfaga con periodo de 31 s y coste de 5 s en CPU. RW10 limitó el
aplazamiento a una comparación sin cola previa. Al ensayarlo con nuevos
calendarios y tiempos observados en la instalación, se completaron las
mismas 378 comparaciones y 1.824 operaciones en GPU. Ocho pares elevaron
el p95 de CPU o de señales de al menos una sala por encima del criterio.
Se conservó el orden previo. Se corrigió la comprobación del final de
los seis ciclos de 43 s de RW11 en `bf6748b5` y se verificaron de nuevo
las 17 líneas del informe tras el cambio de estilo de `38074100`.

### Cuánta frase queda fuera de la activación

[PX1](../../tests-v2/voice_lab/PREFIX_CAUSES.md) recorrió 409.363 casos
de prefijo, silencio, retiro de un cierre y recibos acumulados. Hubo
1.043 vetos adicionales con menos de ocho cuadros de historia y cero
omisiones frente a la referencia. No se identificó un recorrido
ordinario que produzca ese inicio de historia. Se conserva la guarda.

En el escenario construido de [PC5-V](../../tests-v2/voice_lab/PRIVATE_PROBE_VETO.md)
hubo seis grupos atribuidos sólo a la sonda P12. Tras excluir competencia
con otros detectores o capturas y falta de evidencia de la cola,
quedaron dos aislados y sólo uno primero en su tramo. La ausencia de
un testigo de cola libre impide afirmar que había una oportunidad.

[PC4-A](../../tests-v2/voice_lab/AMBIENT_CAPTURE.md) reprodujo 360 ondas
sintéticas de dos posiciones, en doce lotes de treinta a intervalos de
80 ms. Se midieron 5.545,32 s de tiempo de las ondas. El mayor atraso
fue 4,38 ms y ningún cuadro acumuló un periodo de retraso. Se contaron
319 activaciones, 310 selecciones, cinco descartes y cuatro incompletas.
Hubo 299 entregas ambientales en 208 ondas. Se observaron 250 entregas
parciales y 21 mixtas. Estos conteos por entrega difieren de los de
posición, que pueden incluir más de un contacto.

[PC4-C](../../tests-v2/voice_lab/AMBIENT_CONTRAST.md) exigió un solo
recorte ambiental completo, sin tocar la otra posición, y contrastó
el detector reiniciado y el continuo en el mismo intervalo.

| Posiciones | Total | Elegibles | Cruce reiniciado | Cruce continuo | Adicionales estrictas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pedidos | 480 | 18 | 18 | 18 | 3 |
| De ellos, apagados locales | 30 | 0 | 0 | 0 | 0 |
| Controles | 240 | 10 | 1 | 0 | 0 |

En los apagados hubo 26 posiciones sin toma ambiental, tres parciales
y una mixta. Hay 26 contactos de otro tipo en ese grupo. Las tres
oportunidades estrictas son intersecciones entre corridas sin alertas
y sin contacto técnico previo. No miden recuperación de órdenes.
No se habilita el control de dispositivos desde el ambiente.

El primer intento conservaba adaptadores de la preparación anterior.
Se repitieron las 69.284 inferencias y se cotejaron todas las señales
y decisiones contra PC3. Sólo cambiaron los tres adaptadores declarados
y los tiempos de inferencia. El lector rechazó por inventario el primer
directorio de resultados porque incluía también la salida JSONL de
compilación. Se verificaron los 26 archivos sellados, se copiaron sin
cambios a un directorio exclusivo y se repitió el cotejo de huellas.

### Distinguir encendido y apagado

[VP3](../../tests-v2/voice_lab/TEMPORAL_POLARITY.md) contrastó 2.160
plantillas mediante alineación temporal de coeficientes cepstrales.
Se leyeron 905 señales distintas en ambos órdenes y se contaron 977
filas con sus referencias. En CPU, para el orden directo, el coste de la
consulta fue de 14,39 / 17,06 / 19,72 ms en p50 / p95 / p99 y el pico
de memoria residente fue de 999 MiB. El coste por consulta excluye
carga y preparación.

En los 54 casos positivos de ajuste los aciertos pasaron de 41 a 37.
En los 42 positivos de primera reserva bajaron de 20 a dos. En el
conjunto hubo 32 pérdidas y 84 exposiciones nuevas, 60 de ellas en
señales con marca de corte. Se descarta esa clasificación.

[BA7-P](../../tests-v2/voice_lab/BRIDGE_COURTESY.md) contrastó el
vocabulario adicional de cortesías y pedidos directos con el filtro
anterior, sin cambiar la decisión doméstica. En el perfil silencioso
del modelo simulado hubo 61 aciertos ordinarios, 72 con BA5 y 80 con
BA7 de los mismos 222 pedidos. Se conservaron los aciertos de la
proyección de P12. Los ocho recuperados se concentran en una voz
sintética de una reserva ya examinada. Ningún control extra se publicó,
pero los 60 controles extra pasaron por el procesamiento interno.
Es una medición retrospectiva y no autoriza un cambio del detector.

### Integración y referencias de 2.5.45

En el primer recorrido integrado falló la prueba de identidad de HF6-S.
El único cambio de los siete archivos fijados fue la declaración del
módulo de pruebas PC5-V en `coverage.rs`. Se agregó la huella conjunta
de ese árbol en `413366a7`, se repitió el estudio en Linux y se
verificó el archivo de picos byte a byte. Los 44 casos pasaron y sólo
cambió la procedencia del informe. Los límites de los detectores y los
datos de evaluación no se tocaron.

La cuenta `yo` ejecutó de nuevo las suites sobre el árbol integrado.
Hay pruebas compartidas entre las filas de la tabla.

| Verificación | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.353 | 44 |
| Nextest de audio con soporte de hardware | 473 | 20 |
| Nextest de Web en modo de prueba | 106 | 0 |
| Laboratorio Rust del servicio de audio | 46 | 6 |
| Simulador Rust de micrófonos | 43 | 12 |
| Smoke, laboratorio y migración | 7.993 | 10 |
| Laboratorio Python separado | 7.730 | 10 |
| Trabajador ML | 417 | 1 |
| Vitest | 276 | 0 |
| Chromium | 45 | 0 |

Las pruebas optimizadas y la comparación de la casa usaron `e6d39ecb`,
anterior al ajuste del verificador de HF6-S. En cien interrupciones
sintéticas la señal necesaria fue de 240 / 320 / 320 ms en p50 / p95 /
p99. En ejecución acelerada el comprobante llegó en 279 / 458 / 565 µs.
No hay una medición de salida física. Se repitieron las 18 combinaciones
de detector, banco y perfil y se verificaron las huellas de ambas
versiones. En 7.224 casos se conservaron los 2.283 comprobantes, las
705 admisiones, las 345 solicitudes al simulador y las 210 llamadas al
doble del modelo de 2.5.44. La repetición completa corrigió una
referencia obsoleta del comparador externo.

| Insumo o resultado | SHA-256 |
| --- | --- |
| HF6-S, repetición con PC5-V en pruebas | `6073c8d00a74c883ee73f33f6780e7a4f549375c82ececde394cdc218a20f3b9` |
| PC4, inferencias y adaptadores | `8d3c6d722fb28a0cbff61ab7c48af5078a4dff10f26a8e16cc813a24dc4d89bb` |
| PC4-A, inventario de los doce lotes | `acdc5b259cd7048f5657a9dc49504c6d75e45c54e200847bb099ad196f0b3b78` |
| PC4-C, contraste ambiental | `15f884cae701583fc181ddc293b2b211a159372518c5cce9391d3a2d51ed5352` |
| VP3, alineación temporal | `91d0cc67fe05c58a0f28f8db345a2789d10c2073bc785cfe45cca4a3f58af123` |
| BA7-P, proyección de cortesías | `30428efc5d5b6f69df05e4c4f3fbe1c136866c187886d653faadfa6412382071` |
| Regresión, inventario de 18 combinaciones | `330f0afa65000a3612748621615cb64ef2b0459cebc094bc6d3fef9029487493` |

## Mediciones de la candidata 2.5.46

**Estado** `proposed` · 16 de diciembre de 2026 UTC. El ensayo separa
las observaciones en casa, las mediciones de señal sin etiquetas y las
pruebas con órdenes esperadas y dispositivos simulados. Ningún recorte
de la casa pasó por un ejecutor del laboratorio.

### Cierre de la observación de 2.5.42

Los primeros 970 sondeos de la serie larga cubrieron 9.690,081 s hasta
antes de la actualización directa a 2.5.45. En todos había un oyente,
conexión de Brain, señal y progreso de las cuatro salas entre lecturas.
No aumentaron los contadores de desborde, pérdida de flujo, descarte de
entregas, fallo de captura ni duplicación. Estos sondeos cada diez segundos
no descartan interrupciones más cortas. El desglose es el aumento entre
el primer y el último sondeo. No incluye la escucha previa al primero.

| Sala | Cuadros | Máxima edad en ms | Activaciones | Sin voz | Incompletas | Cedidas | Publicadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 121.124 | 96 | 2 | 2 | 0 | 0 | 0 |
| Living | 121.123 | 99 | 140 | 64 | 28 | 5 | 43 |
| Cocina | 121.125 | 80 | 218 | 174 | 10 | 7 | 27 |
| Hall | 121.125 | 83 | 182 | 144 | 2 | 5 | 31 |

El receptor rechazó las 101 entregas, 67 por invocación sin verificar.
En las lecturas disponibles de los 101 tramos no se observó el nombre
inicial normalizado ni uno de los verbos de conmutación buscados.
58 tramos tenían como máximo tres cuadros marcados con voz.
En 29 se indicó habla anterior recortada y en 18 hubo origen ambiguo.
No hay etiquetas de intención humana para calcular detección, falsos
positivos por hora, WER ni éxito de apagados en esa ventana. Tampoco
se puede vincular ninguno de ellos al episodio de 2.5.24.

La revisión local cifrada terminó sin pendientes antes del corte de
las 19:57 UTC. En 558 segmentos hubo 101 entregas de pedido, 25 de
continuación, dos incompletas y 430 ambientales. La segunda lectura fue
utilizable en 499, vacía en 41 y descartada por calidad en 18. En la
tercera hubo 417 utilizables, cinco interrupciones y 136 descartes de
calidad, 106 de ellos solamente por probabilidad de ausencia de voz.
Las observaciones ambientales y de continuación quedaron aisladas de
las acciones. De las 430 ambientales, 22 cruzaron el umbral principal
al reiniciar el detector y otras 87 cruzaron en uno de los ritmos
alternativos. No hay evidencia para convertir esos cruces en pedidos.

### Canal, margen digital y voz en las mismas muestras

Las cuatro placas XVF3800 seguían en 2.0.6 con canal activo 0, salidas
`[8,0]` y `[7,3]`, ASR a 1 y AGC activo con límite 16. La consulta de
las 19:49 UTC encontró ganancias instantáneas de 1,40, 1,33, 16 y
6,29 en living, hall, cocina y escritorio. No son medidas simultáneas
con los recortes. No permiten asignarles una causa.

Se obtuvieron niveles de ambos canales en 556 tramos. Exigir tres
cuadros de voz y tres de fondo dejó 431 comparables. Para evitar
comparar poblaciones distintas se calcula la diferencia en cada tramo
antes de tomar la mediana. En 408 el contraste de potencia de voz con
el fondo fue al menos 3 dB mayor en la salida activa. Hubo tres casos
en sentido contrario y 20 con menor diferencia absoluta. El contraste
del otro canal menos el del activo tuvo mediana −10,7 dB. Las etiquetas
de voz proceden del canal activo y pueden favorecerlo.

| Canal activo sin ajuste | Tramos con niveles | Algún extremo de S16 | Alcanzaría el límite con ×2 | Con ×4 |
| --- | ---: | ---: | ---: | ---: |
| Cocina | 51 | 5 | 18 | 30 |
| Living | 318 | 33 | 139 | 239 |
| Hall | 56 | 13 | 23 | 39 |
| Total | 425 | 51 | 180 | 308 |

En escritorio no hubo recortes elegibles para esta tabla. En el canal
activo se observaron 2.167 muestras en los extremos sobre 22.584.320.
En 16 de 425 tramos representaron al menos una de cada mil muestras.
Los extremos describen la muestra digital final. No permiten localizar
el origen de un posible recorte de amplitud. El cálculo de ×2 y ×4
mantiene la señal fija, sin predecir cómo reaccionaría el AGC físico.

Las 1.337 preparaciones de los 425 tramos dieron 1.294 lecturas y 43
rechazos por calidad. En 1.336 hubo repetición del detector y medidas
de nivel. En una no hubo turno de CPU para el detector.

| Comparación frente a la salida activa neutral | Textos comparables | Cambió el texto | Cambió la intención hipotética | Pares con detector | Cruces ganados / perdidos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Otra salida neutral | 59 | 35 | 9 | 62 | 2 / 22 |
| Pico ajustado | 405 | 98 | 11 | 424 | 8 / 4 |
| Pasaaltos a 100 Hz | 405 | 117 | 8 | 425 | 8 / 4 |

Hubo bloques con nivel muy bajo en la salida activa y alto en la
alternativa en 20 de los 62 pares. En 18 ocurrió en ambas fases.
Se contaron 400 de 12.540 bloques sin desplazar y 395 de 12.478 con
desplazamiento de 10 ms. Las fases se solapan. No hubo el contraste
inverso ni huecos digitales interiores según el criterio de 20 ms.
La otra salida puede tener más señal en ciertos instantes y peor
contraste en el intervalo completo. Se conservan ganancia y canal.
Comparar textos o cruces sin etiqueta no identifica la lectura correcta.

| RPC local en 2.5.42 | Terminadas | p50 / p95 / p99 en ms | Intentos cancelados |
| --- | ---: | ---: | ---: |
| Pedido | 101 | 202 / 309 / 454 | 0 |
| Ambiental | 1.004 | 214 / 353 / 810 | 26 |
| Revisión en CPU | 553 | 4.587 / 6.375 / 7.016 | 151 |
| Preparación de señal | 1.337 | 283 / 380 / 531 | 9 |

Los tiempos de RPC excluyen la captura y la ejecución doméstica.
Los reintentos y los fragmentos ambientales no equivalen a nuevos
pedidos. Los 15 segundos de la transición de 2.5.42 a 2.5.45
se midieron aparte. En 43 sondeos sucesivos después del cambio avanzaron
525 cuadros por sala. La edad máxima fue 64 ms. Se comprobó el primer
bloque privado de 750 cuadros de cada sala después del calentamiento.

### La orden ya entendida que nunca llegaba a la lámpara

BT1 reproduce una carrera entre dos salas. Una orden recuperada
necesita esperar el final de la voz. Mientras espera, un anuncio
desde otra sala puede ocupar su parlante. En `a3f14a26` fallaron dos
de trece pruebas. El registro decía admitida pero no había envío.
El contraste incluye «Nexa, apaga la luz» con la detección secundaria
ya verificada. No permite atribuir esa causa a un pedido real sin
la misma secuencia de eventos.

La preparación restringida reserva la sala libre antes de marcar
la admisión. Si el aviso ya ganó, devuelve `busy_recovery` sin
desalojarlo ni publicar una admisión. Un retorno temprano, un error
o una cancelación liberan la reserva. Se probaron la exclusión,
la liberación y un nuevo ocupante que aún conserva su turno al
destruir el anterior. Siguen vigentes las comprobaciones de frase
terminada y de permiso.

CW2 reproduce otra pérdida. Hay una respuesta de hora en curso.
Entra un apagado claro que ya fue admitido y aún espera el acuse
de cancelación del audio anterior. Antes de enviarlo entra una
consulta explícita de recordatorios. Esa lectura podía reemplazar
el apagado completo. Ahora se distingue una pregunta independiente
de una corrección o de una frase ambigua. Se puede retirar el audio
pendiente y conservar el envío autorizado una sola vez.

La excepción se limita a «Nexa, qué recordatorios tengo», con
«pendientes» opcional, admisión propia, fuente inequívoca, orden
directa e íntegra. Si hay verificación debe acompañar la pregunta.
Una sombra vacía sólo cuenta como ausencia si el verificador ordinario
está desactivado y no informa latencia. Una consulta que no obtiene
la corroboración requerida lleva el motivo `reminder_shadow_veto`
cuando no hay otro más específico. No adquiere autoridad para cancelar
el envío. Se conserva el retiro por una prohibición inequívoca y
dirigida al asistente.

Una pregunta admitida seguida de un desistimiento reconocido, como
«no, dejala así», no conserva un envío pendiente ni lee la lista.
Responde «Entendido.» sin abrir una continuación y deja la marca
`withdrawn_reminder_read`. La prueba incluye fecha, sombra, segunda
lectura vacía y la distinción entre una pregunta retirada y otra
rechazada. No cubre todas las formas conversacionales. La verificación
dirigida final pasó 18 casos, 19 pruebas unitarias y una selección de
173 pruebas de extremo a extremo, con cuatro omitidas. Se solapan.

### Actividad de voz en cada variante del recorte

[AC4](../../tests-v2/voice_lab/TRIAL_VOICE.md) incorpora cuatro
contadores opcionales para distinguir un cambio de energía de un
cambio de actividad. Sólo se solicitan para la evaluación privada de
señal. No activan Nexa, no otorgan autorización y no se usan para
escoger una sala. Se reinician el contexto y el estado de Silero por
variante. A 16 kHz se cuentan de 1 a 87 cuadros completos de 80 ms,
los que alcanzan probabilidad 0,50, cuántos de esos también alcanzan
RMS 0,006 y la racha máxima de estos últimos. Se conserva el cursor
entre cuadros, sin completar con ceros el final. Brain descarta
cuentas incompletas, imposibles o inconsistentes con el PCM. No se
conserva la serie de probabilidades ni un identificador de hablante.

La tarea usa CPU y hasta 80 ms dentro de los 350 ms de repetición.
No abre otro presupuesto de cola. La ausencia del dato opcional es
distinta de cero cuadros con voz. En el ensayo aislado hubo 7.344
mediciones, 6.120 contrastes con Rust y 3.672 en orden inverso. No
hubo diferencias. El mayor p99 de los cortes fue 24,57 ms.

[AC4-D](../../tests-v2/voice_lab/TRIAL_VOICE_RPC.md) mide el efecto
sobre la RPC completa en GPU 0 con Turbo y ambas lecturas del detector.
Se descartó la primera descripción del calendario porque la alternancia
incluía el perfil además del recorte. En el protocolo corregido hay
56 pares AB y 56 BA, 14 de cada orden por perfil. Las dos repeticiones
pasaron 112 de 112 pares con el mismo resultado de base y actividad
esperada. Cada una incluye además dos RPC iniciales separadas. Los
tiempos siguientes corresponden sólo a los pares calientes.

| Serie sintética en ms | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| `9877f206` sin actividad | 275,97 | 293,05 | 304,11 |
| Con actividad | 286,62 | 306,28 | 317,59 |
| Diferencia de cada par | 11,08 | 16,35 | 17,48 |
| `83f0ee2c` sin actividad | 283,05 | 304,07 | 307,00 |
| Con actividad | 293,72 | 322,04 | 324,96 |
| Diferencia de cada par | 10,09 | 26,71 | 36,25 |

En la última serie el mayor incremento fue 37,68 ms y la mediana
de la diferencia del tiempo informado por STT fue cero. La mayor
muestra de memoria del proceso en GPU fue 2.252 MiB. El muestreo
no mide el pico continuo. La medición en serie no demuestra el coste
bajo concurrencia ni la latencia de respuesta al usuario.

### Ensayo de supresión después de nivel bajo

[QD10](../../tests-v2/voice_lab/QUIET_TRIGGER.md) conserva los mismos
modelos y oculta al consumidor los puntajes de primaria de al menos
0,40 desde el cuadro consecutivo 26 con RMS ≤ 0,004 y VAD < 0,20.
Se ejecutaron ambas máquinas de captura sobre 612 señales, 561
distintas, con 136.683 cuadros. Se cubrieron dos nuevas ejecuciones
completas con `2d0238da`. La comparación de trazas excluye los costes
de inferencia. Se validan primero ambas salidas y el banco. La
publicación del informe y la de la captura son dos operaciones. Para
usar una corrida hay que exigir éxito, volver a comprobar ambos
archivos y cotejar el inventario. Un archivo suelto no acredita éxito.

| Pedidos con tono, 100 señales sintéticas | Referencia | Supresión |
| --- | ---: | ---: |
| Inicios | 148 | 60 |
| Descartes sin voz | 58 | 0 |
| Entregas | 88 | 60 |
| Primera entrega íntegra | 64 | 60 |
| Primer acierto completo en casa simulada | 14 | 0 |

La diferencia de cuatro entregas íntegras oculta 28 pérdidas y
24 ganancias. Los catorce aciertos perdidos eran encendidos locales.
[QD11](../../tests-v2/voice_lab/QUIET_STAGES.md) desglosa los 20
apagados locales. Las primeras entregas íntegras pasan de 12 a 20,
pero siguen faltando el nombre y el verbo. Ni la lectura neutra ni
la que agrega margen recuperan la orden. Se descarta la supresión.
Bajar los descartes sin voz habría empeorado el resultado doméstico.

### Cuánto ayuda la detección secundaria en el apagado

En [BA8](../../tests-v2/voice_lab/BRIDGE_CONTINUOUS.md) se repitieron
360 secuencias continuas. De 54 recortes adicionales con P12, el
criterio de BA7 conserva 15 íntegros. La cobertura de la primera
posición sube de 82 a 88 sobre 240 pedidos y la segunda de 98 a 107
sobre 240. No añade contactos con controles ni duplicados. En los
30 apagados literales queda en 14. La cobertura no equivale a una
acción ejecutada. Persisten exposiciones y dos duplicaciones de
cobertura en la segunda posición que ya tenía la referencia.

[BA9](../../tests-v2/voice_lab/BRIDGE_RESERVES.md) contrasta los
recibos sintéticos de KS2 y LQ1. La columna emparejada exige que se
pueda atribuir el cambio sin ambigüedad. Los valores son primeros
aciertos íntegros de apagado local en el escenario con la lámpara
encendida, Cosmos detenido y el doble del modelo silencioso.

| Banco | Conjunto | Primaria | Con P12 a 0,90 | Selección BA7 |
| --- | ---: | ---: | ---: | ---: |
| KS2 | 27 | 15 | 24 | sin estimar |
| KS2 emparejado | 24 | 12 | 21 | 21 |
| LQ1 | 48 | 5 | 10 | sin estimar |
| LQ1 emparejado | 41 | 5 | 10 | 9 |

Hubo una admisión de control en LQ1 que ya estaba presente, sin
efecto en las doce combinaciones de estado y modelo. Existen casos
sin atribución y pérdidas de BA7 frente a P12. La tabla no habilita
activar ninguno de los dos en la instalación.

[BA10](../../tests-v2/voice_lab/LITERAL_STAGES.md) separa sólo «Nexa,
apagá la luz» en el mismo escenario. En KS2 hubo 6 aciertos entre 9.
Las tres faltas de detección de primaria pasaron a tres rechazos por
discrepancia con la secundaria. En dos de los tres la sombra tenía
la lectura literal. LQ1 dio 0 de 12 en ambos brazos. Hubo tres sin
detección, una ventana parcial, cuatro vetos de seguridad, dos de la
secundaria y dos admisiones sin envío. En las seis faltas de detección
de primaria no constó cruce ni descarte previo que las explicara.
La segunda versión del diagnóstico recuperó todos los campos
anteriores y agregó ese detalle de ausencias. Se usaron los recibos
sellados, sin repetir inferencia ni abrir la casa real.

### Integración y referencias de 2.5.46

Árbol de código `83f0ee2c`, cuenta `yo`. La revisión incluyó otra
familia de modelo y la distinción entre pregunta retirada y veto de
la segunda lectura. Se reprodujo el caso con dobles, se corrigió la
clasificación y se volvió a probar el árbol integrado. Los totales
de las suites se solapan.

| Verificación | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.374 | 44 |
| Nextest de audio con soporte de hardware | 473 | 20 |
| Nextest de Web en modo de prueba | 111 | 0 |
| Laboratorio Rust del servicio de audio | 62 | 6 |
| Simulador Rust de micrófonos | 43 | 12 |
| Smoke, laboratorio y migración | 8.428 | 10 |
| Laboratorio Python separado | 8.165 | 10 |
| Trabajador ML sin GPU | 475 | 1 |
| Vitest | 286 | 0 |
| Chromium | 45 | 0 |

En 100 interrupciones sintéticas optimizadas se requirieron
240 / 320 / 320 ms de señal en p50 / p95 / p99. En ejecución
acelerada el comprobante llegó en 313 / 651 / 797 µs. No se midió
la salida física. En 18 combinaciones de banco, detector y modelo
se verificaron 7.224 casos, los 2.283 comprobantes, 705 admisiones,
345 solicitudes al simulador y 210 llamadas al doble del modelo sin
diferencias respecto de 2.5.45. Esa regresión no reproduce la carrera
entre un aviso y una orden ni sustituye las pruebas dirigidas.

| Insumo o resultado | SHA-256 |
| --- | --- |
| AC4, paridad y tiempos de CPU | `cecd351458af303197c78791874d25580e88c0f7f086d56bdf5aa51acdbe7bc2` |
| AC4-D corregido | `01f1976adda8a308f26f95c5ee4ee27060299488f04f37b24a482de8ec274890` |
| AC4-D en el código integrado | `572544a0e56c4e795d53fce061b4adc4f720bcc708f5c832d3d5c6c3fb971bc3` |
| QD10, puntuación del contraste | `4475c4e47377356cc1104515c4a965c4d4ea8dedb089b6866dc085aaf9e84ac9` |
| QD10, nueva primera ejecución | `4c8a72bb9c236045a6b402707aab381c4c7f466032c686a435ac31f292506d14` |
| QD10, nueva segunda ejecución | `1d83639c5392a531324d2690ef63b0b4887dff25fc0e2f3c8870820c67ec5dc6` |
| QD11, etapas del intento | `7050afed4509ae515db8cee6e8b86c85fc2395321c47609bc54c59b4d0f96b62` |
| BA8, secuencias | `a8449452e290ba12cf7ce0ef6656539ae01995fe165b5c691118443280d3d4ff` |
| BA9, otras dos reservas | `4d79d8c7797e0171d9ee4a45339af535e717f487ab1d01228b89844ca2659b22` |
| BA10, apagado literal y ausencias | `3e53c0252c493f51f1434f0d6daa1daaf779c7901823f5085ca3eac6c8f65bce` |
| Regresión, 18 combinaciones | `744e8ca07e3ca3f10b90306b8c5c054d15e4514d7b4bc63d30d1b3358358ae07` |

## Mediciones de la candidata 2.5.47

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Cambios de
interpretación de luz y de protección ante relatos. El detector, los
ajustes de las cuatro matrices y el motor en vivo siguen sin cambios.
Se distinguen las observaciones sin etiquetas en la instalación y
los ensayos de laboratorio con referencias, modelo simulado y casa
ficticia. No se usó audio histórico para solicitar acciones.

### Una hora de 2.5.45 y cuatro entregas sin verificar

Se observaron 361 sondeos durante 3.600,029 s, desde las 19:57:59 UTC.
Había conexión y un único oyente en todos. Las cuatro salas avanzaron
entre cada par de sondeos sin fallo de captura, pérdida de flujo ni
reinicio del dispositivo. Edad máxima entre 46 y 80 ms según la sala.
En la tabla, sin voz significa que no se alcanzó el criterio del
segmentador. Se cuentan cierres y entregas por separado.

| Sala | Cuadros | Detecciones | Sin voz | Cedidas | Entregas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 44.999 | 0 | 0 | 0 | 0 |
| Living | 44.999 | 18 | 16 | 0 | 2 |
| Cocina | 45.000 | 27 | 25 | 1 | 1 |
| Hall | 45.000 | 6 | 5 | 0 | 1 |

En HF6 hubo 45.000 cuadros comparables en escritorio, cocina y hall,
y 44.250 en living. Los de nivel bajo fueron 0, 443, 1.036 y 2.743
respectivamente. Se contaron cuatro rachas sostenidas en living y
una en hall. Sin cuadro marcado como voz en las comprobaciones de
esas rachas. La instantánea de DSP a las 20:57 UTC indicaba firmware
2.0.6, canal activo 0 y mapeos `[8,0]` y `[7,3]`. La lectura de AGC
varió entre 6,21 y 16. AEC figuraba convergido en living y cocina.
Un sondeo aislado no establece la calidad de la voz durante un pedido.

Las cuatro entregas fueron rechazadas por `unverified_wake`. Sin
admisión, sin nombre literal ni verbo identificado y tres de origen
ambiguo. Tres segundas lecturas quedaron vacías y cuatro terceras
indicaron ausencia de habla. No hay referencia humana que establezca
si había un pedido. Antes del cambio se completaron los 16 ensayos
de señal, sin trabajo pendiente. El tiempo de RPC de las repeticiones
del detector fue 283 / 312 / 312 ms en p50 / p95 / p99.

Sobre 248.320 muestras por canal sin valores próximos al límite, en
21 de los 776 bloques alineados de 20 ms el canal activo estuvo débil
y el otro fuerte. En la rejilla desplazada fueron 22 de 772. Hubo dos
recortes con ese contraste de niveles y ninguno en sentido inverso.
El recuento de recortes no mide huecos digitales. No se obtuvo una
corrección temporal de confianza. La primaria cruzó su referencia en 2 de 4
recortes neutros, 3 de 4 con filtro a 100 Hz, 3 de 4 al llevar el
pico al objetivo y 1 de 4 en el canal alternativo. En cada variante
cambió una lectura frente a la neutra en los cuatro pares. Hubo un
cruce adicional al ritmo 1,10 y ninguno con P12. La ausencia de un
texto esperado impide elegir entre esos resultados.

### Cuándo un imperativo plural permite recuperar una luz

En LQ1, entre doce síntesis de «Nexa, apagá la luz», dos lecturas
completas de Turbo resultaron «Nexa, apagad la luz.». Esa forma
ya expresa el mismo pedido. No se intentó reparar nombres parecidos,
completar una sílaba perdida, reinterpretar un pasado ni sustituir un
verbo diferente. El caso fue descubierto en LQ1, que por tanto
sirve para comprobar el mecanismo y no como validación independiente.

En `8eaabd54` fallaron tres de seis pruebas del contraste. La ruta
de `8615c541` admite solamente `apagad`, `prended` o `encended`
seguidos por `la luz` o `las luces`. El nombre inicial debe ser Nexa
literal con espacio o coma y espacio. Se tolera un punto final.
Se exige un pedido primario directo sin rival, sin inicio cortado,
sin continuación y con puntuación entre 0,60 y 1 inclusive. Si hay
verificador ordinario configurado, texto de sombra o tiempo de intento
no se usa esta vía. Se exige enrutamiento original a conversación,
verbo y operación compatibles en la gramática y una luz inequívoca
de la propia sala. Se conservan catálogo, permisos, confirmación y
vetos. No se agrega una continuación. El umbral de detección acústica
en la instalación es 0,40 y es distinto del mínimo de esta vía.

VV47 ensaya las condiciones de entrada, incluida la detección secundaria,
la llegada del texto sin tiempo y del tiempo sin texto, las propuestas
del modelo, el catálogo, los comprobantes y la espera posterior al
acuse. Un veto de esta vía puede dejar la ruta conversacional activa.
En esos casos se comprobaron sus dos llamadas al doble y la ausencia
de envío a la casa. En el rechazo secundario se exige explícitamente
`admitted=false`, sin espera de voz, sin envío y sin reproducción.

| Banco sintético | Pedidos | Primaria, antes → después | Con P12 a 0,90, antes → después |
| --- | ---: | ---: | ---: |
| KS2 | 108 | 54 → 54 | 85 → 85 |
| KS2, apagado local | 27 | 15 → 15 | 24 → 24 |
| LQ1 | 144 | 15 → 17 | 29 → 31 |
| LQ1, apagado literal | 12 | 0 → 2 | 0 → 2 |

Primer acierto íntegro en doce condiciones por brazo. Mismos dos
identificadores ganados, ninguna pérdida ni nueva admisión de control
en esos bancos. Cuando la luz estaba encendida se observaron ambas
transiciones. Se mantiene una admisión de control en LQ1 sin efecto.
Las tres versiones del ensayo, primero el plural y luego las dos
revisiones del veto, coincidieron en estos conteos.

### Un ajuste accidental de brillo que la primera reserva no mostraba

[MA1](../../tests-v2/voice_lab/MAC_TRANSFER.md) fijó veinte pares
antes de abrir resultados. Se sintetizaron dos veces, a archivo y sin
parlantes, con cuatro voces de macOS y cuatro condiciones por voz
(normal, lejana, rápida y con pausa). Los 640 WAV y manifiestos
coincidieron byte a byte. Los perfiles normal y lejano comparten la
síntesis de partida. Las voces son sintéticas de México y España,
no una muestra de las voces de la casa. El primer contraste de plural
era prefijado. El veto de relatos se ajustó después de ver estos
resultados y requiere otra reserva.

En el par 10 el guion de control decía «Nexa, dejé la luz al cuarenta
por ciento». En dos mezclas de la misma síntesis Turbo devolvió
«Nexa, deje la luz al 40%». La pérdida de tilde lo hizo pasar por una
orden. Los máximos de detección fueron 0,759 y 0,469. La ruta rápida
hizo un envío de brillo al 40 % en cada caso sin llamar al modelo.
Se repitió en los dos detectores, en ambas versiones iniciales y
en las doce combinaciones de estado y respuesta del modelo por brazo.
Se cuentan dos de 320 controles, no 96 incidentes independientes.
Sólo se cambió el estado del simulador.

En `8027f38a` la gramática no imponía el veto esperado en 120 de
240 relatos ambiguos. Un primer ajuste dejó fuera ochenta variantes
sin artículo. En integración con el hogar simulado fallaron cuatro
pruebas de cinco antes del veto. La revisión independiente reprodujo
tres fallos más en cinco pruebas relacionadas con `corté` y el uso
nominal de `ajuste`. La revisión final comprueba el turno completo
antes de separar acciones y antes de admitir una propuesta inferida.
Con un dispositivo, una sala o un porcentaje, `deje`, `ajuste`,
`configure`, `cambie`, `apague`, `corte`, `active`, `desactive` y
`baje` se consideran ambiguos. Hay una excepción acotada para el
sustantivo en consultas como «el ajuste de brillo». Se verifica por
separado que el modelo no pueda modificar la casa al responder.

La restricción también puede rechazar una orden formal legítima como
«apague la luz». Las formas «apagá», «apaga», «dejá», «deja» y
«ajustá» conservan su interpretación. No se intenta decidir el tiempo
verbal por el grado de confianza acústica. El nuevo ensayo tiene 440
contrastes de ambigüedad y 27 positivos en la serie inicial ampliada,
más los casos de contexto y las dos suites de integración de siete
pruebas cada una. El veto no resuelve todos los pasados posibles.

### Captura, lectura y resultado sobre los mismos 640 WAV

En Linux `yo`, el recorrido de captura de 82.534 cuadros por brazo
requirió 844,69 s con P12 a 0,90 y 220,31 s para la primaria con
reutilización de inferencias. Son tiempos de lote con distinto uso de
caché. [MA1-R](../../tests-v2/voice_lab/MA1_READS.md) fijó las
lecturas antes de contrastar los cerebros.

| Medida por onda | Primaria | Con P12 a 0,90 |
| --- | ---: | ---: |
| Detección de pedido sobre 320 | 184 | 286 |
| Primera publicación sobre 320 | 182 | 284 |
| Primera íntegra sobre 320 | 175 | 277 |
| Nombre inicial en la lectura | 106 | 147 |
| Coincidencia de palabras | 101 | 139 |
| WER condicional | 175/873 (20,05 %) | 322/1.402 (22,97 %) |
| WER contando ausencias como omisiones | 886/1.584 (55,93 %) | 504/1.584 (31,82 %) |
| Primera admisión de pedido | 87 | 111 |
| Primer acierto aun si parcial | 69 | 93 |
| Primer acierto íntegro, antes → después | 62 → 64 | 86 → 88 |
| Detección de control sobre 320 | 156 | 227 |
| Control publicado | 155 | 226 |
| Admisión de control, antes → después | 20 → 18 | 20 → 18 |
| Envío y efecto en controles, antes → después | 2 → 0 | 2 → 0 |

El detalle corresponde a lámpara encendida, Cosmos detenido y doble
silencioso. En las doce combinaciones se mantuvieron los dos aciertos
adicionales y desaparecieron ambos efectos en controles. Sin pérdida
de aciertos ni duplicados en la comparación final. Persisten 18
admisiones de control con llamada al modelo. Seis con un verbo vecino,
cinco correcciones, cuatro citas, dos alusiones a un estado y un relato.
Son riesgos pendientes aunque el simulador no haya cambiado de estado.

| Pedidos | Total | Acierto íntegro primario | Con P12 a 0,90 |
| --- | ---: | ---: | ---: |
| «Nexa, apagá la luz» | 16 | 4 → 4 | 5 → 5 |
| Otros pares 1 a 15 | 240 | 58 → 58 | 81 → 81 |
| Plurales 16 a 19 | 64 | 0 → 2 | 0 → 2 |

Del apagado literal se publicaron 10 y 14 tomas, 9 y 13 íntegras.
Los dos casos recuperados de plural en este banco no demuestran
mejora del voseo. Hubo gran disparidad por síntesis. Los aciertos
íntegros de las cuatro voces en orden fueron 19, 40, 2 y 3 sobre
80 cada una con la primaria, y 35, 48, 2 y 3 con P12. Activar más a
menudo no bastó para resolver las dos últimas voces.

[BA11](../../tests-v2/voice_lab/MA1_BRIDGE.md) aplicó sin ajustes
la selección retrospectiva BA7 a las dos versiones iniciales. Quedaron
244 pedidos comparables y se excluyeron 76 pedidos y 42 controles.
Con plural, la proyección pasó de 41 a 62 aciertos entre esos 244,
igualando a P12 en ese subconjunto. De 30 adiciones conservadas se
ganaron 21. Se descartaron 71 adiciones en controles y persistieron
los dos efectos de brillo previos al veto. Hay abstenciones y la regla
consulta datos futuros. No se activó en producción.

### El acuerdo entre tres motores sobre el mismo verbo

[Q17](../../tests-v2/voice_lab/Q17.md) enfrentó Turbo con
Qwen3-ASR-1.7B en CPU, BF16 y cuatro hilos, sin pistas. Entre 504
ondas completas y 519 publicaciones hubo 142 reutilizaciones. Se
leyeron 881 señales distintas en ambos órdenes. En las 1.762
inferencias hubo igualdad entre pasadas de estado, texto y tokens,
sin lectura vacía. En la primera pasada p50 / p95 / p99 fueron
1.425,7 / 2.057,8 / 2.396,5 ms, con RSS máximo de 5.421.364 KiB.
En la segunda fueron 1.455,8 / 2.078,5 / 2.359,1 ms y 5.447.180 KiB.
No se midió aquí la concurrencia de ese modelo con pedidos reales.

| WER de pedidos publicados | Primaria, Turbo → Qwen | Con P12, Turbo → Qwen |
| --- | ---: | ---: |
| KS2 | 3,03 → 5,23 % | 3,02 → 4,97 % |
| LQ1 | 20,72 → 17,11 % | 16,97 → 16,36 % |

Qwen recuperó tres lecturas literales de apagado sobre nueve publicadas
en LQ1 con la primaria y dos sobre nueve con P12. En los controles
de LQ1 dejó fuera dos negaciones por brazo y expuso más frases. El
resultado descarta un reemplazo directo.

[Q17-P](../../tests-v2/voice_lab/Q17_PAIRS.md) comprobó acuerdo
exacto de dos de tres motores sobre la misma publicación. Tanto con
palabras normalizadas como con el criterio conservador hubo 4 de 9
en KS2 con la primaria y 5 de 9 con P12. Sólo en uno, con P12, el
acuerdo entre Parakeet y Qwen aportaba una coincidencia que faltaba
en Turbo. En LQ1 no coincidieron dos motores en ninguno de los doce
apagados literales de cada brazo. La mayoría exacta tampoco es
sustituto fiable para el apagado local.

### Reproducción de las cuatro casas de MA1

Trabajar en revisiones limpias separadas. Mantener `L` fuera de Git
y absoluto. Usar la [receta de generación](../../tests-v2/voice_lab/MAC_TRANSFER.md)
en `4d001d7f`, el capturador de `024652b7` y las
[lecturas congeladas](../../tests-v2/voice_lab/MA1_READS.md)
de `cf978cca`. Los sellos se refieren a los bytes de este ensayo.
Una generación independiente que difiera debe tener otra identidad.

| Casa | Revisión | Sello de recibos |
| --- | --- | --- |
| `rc47ma1tr1` | `83f0ee2c` | `9c94785324e8ba9da0b954abb6d466f28188c45bf1a1eb79c7874dd29e940556` |
| `rc47ma1tr2` | `059fb388` | `abde48490e8118079fbe98219101942932c84bd69cd1497e5f9eb34598b62e2d` |
| `rc47ma1tr3` | `0367448c` | `1eef8c33ba6f80d38be96af2d8d363a1a6c74679e54117a0f8036d0efd758736` |
| `rc47ma1tr4` | `b2981ee9` | `108b1a8a85b6b9f25623599e75279c183325a702fcf99718bfce2d0468c176c7` |

`ma1_report.run` exige las dos revisiones originales. Para los dos
contrastes posteriores se llamó directamente a su mismo comparador,
en la revisión final de cada contraste y sin modificar la lista de
versiones del ensayo previo. Este es el ejemplo de la cuarta casa
en `b2981ee9`, desde la raíz del checkout con el entorno del laboratorio
y los recibos de las 24 condiciones por casa disponibles.

```bash
PYTHONPATH=tests-v2/voice_lab python -B - "$L" <<'PY'
import ma1_report as m,ma1_score as s, transition_report as tr,sys
from pathlib import Path
root=Path(sys.argv[1])
homes=dict(before=('rc47ma1tr1','83f0ee2c2a5dfbcfb9681820572c75965d7fc87d','9c94785324e8ba9da0b954abb6d466f28188c45bf1a1eb79c7874dd29e940556'),after=('rc47ma1tr4','b2981ee91717c6afd752ca6050ae1a81e4e15675','108b1a8a85b6b9f25623599e75279c183325a702fcf99718bfce2d0468c176c7'))
def pair(pin=None):return tr._paired(root,'ma1-report-rc47t3',homes,pin,m._fixture(),m.source,s.summarize,s.compare)
expected='56db2b21c32270032b80bcfaefb6e091bcdaea86167cd9e276ff8c0d4092822a'
assert pair(expected)==expected
PY
```

Sin el informe previo, generar primero con `pair()` en un destino
vacío y comprobar la huella antes de repetir. El código del comparador
también forma parte de la procedencia. En KS2 y LQ1 se aplicó la misma
operación con `aux_tempo.FIXTURES`, el lector histórico de BA9 y
los prefijos `rc47ksv` y `rc47lqv`. En Q17 verificar la adquisición
en `1c2484ac` y el recuento de acuerdos en `3ccf2925`.

| Insumo o salida | SHA-256 |
| --- | --- |
| MA1, programa de síntesis del sistema | `29f947458332d87ae788ba874728bfbe5fc39a30b6249522569ddbd11bd2bb5c` |
| MA1, ma1_reserve.py de generación | `2dac23102588c517eddc7bf2b7265046fe19b475730ef176735c30124a1b3e81` |
| MA1, receta | `8601b1f405572429cba464b086e6b4654a26678eb262a89e661a1285d87ee11a` |
| MA1, manifiesto | `657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b` |
| MA1, inventario | `d6b19aaf3e42ac686ef2ed4be46db12a66f8cc9b7fc353c4afea7e15ba92a784` |
| MA1, captura | `a2f69634330e02345a76625b8befd05326b13db9231bd68c3b0d422fbb30c2c8` |
| MA1-R | `2255eb701ac2af6cb9dfc3c653e280316f5cb192c9d9a42a4c0a7623f4805fbd` |
| MA1, 1 frente a 2 | `20878bb26b55d240e58ac917dff08418a48ab017369bf56b52530c4eefb1777b` |
| MA1, 1 frente a 3 | `8fdfd27c9c98557a4fada9bda4be11371e04fadbaa8f32619ecd39cb9c0f5a4d` |
| MA1, 1 frente a 4 | `56db2b21c32270032b80bcfaefb6e091bcdaea86167cd9e276ff8c0d4092822a` |
| BA11 | `3d8c21f9b80b76d03eac6c4a138ae78e6622534158a407122ec1511166727bbb` |
| KS2, recibos 1 | `74c5ddd3ac4674ebcca78a7d47036bd9272b95b1675964b1c9d603f6b12bec3f` |
| KS2, recibos 4 | `4c7a166d23dbfa72f83d39d2794af182f6fad2da230128b0040381dce3e4a30b` |
| LQ1, recibos 1 | `220efa33dfb3effe218db7332ce8ca846d10136bc3c646d1c041a9ebc4520620` |
| LQ1, recibos 4 | `d9ff0c5a0834a905b279b7cf0f00732c06f4a4fc2d7af98386c8aaeaf81631a3` |
| KS2, 1 frente a 2 | `d6bfda4bf37e6d82c6d1ca8469c931228083451ce071dca25407f0d6649147c6` |
| LQ1, 1 frente a 2 | `ab69df90c403a8e1c3f360f12d6b214141fd7955563ac4c8c6ec02089fdc00f3` |
| KS2, 1 frente a 3 | `57a8604d552b01069054da1e12f9da060e87a8148403a6311f9ccd1bfdc442a3` |
| LQ1, 1 frente a 3 | `238e7b5825a72b1f7c172922ac52f85f7416c047c0a0ad4f70db40487ad8b715` |
| KS2, 1 frente a 4 | `00981f21c47f263fcccabed7e01cf9c89a1cd7061b0ffd5a19eb83f59628cb86` |
| LQ1, 1 frente a 4 | `c464d00da0cf9a71df829cc0f7791ea235e4150ed459b125dba4f436c03af2c1` |
| Q17, lecturas | `614bdbd2cea529296b05c1296b2998042a230d101f0f1199d18906a8c066b9c6` |
| Q17, comparación | `20c77f3b23300bf4ed5c2ece5bb3b28f42efefd73ab04ff6d6b31419238ed642` |
| Q17-P | `1b3405fac20dbdecabb2755d3e61db54b375fd7cf0b2c9c01748eb4df4486099` |
| Regresión con 7.224 casos | `029b32eacabc9bc060c32976fd3b63ae1ce081b7410ab5e162ec497273af9fef` |

### Integración de 2.5.47

Se verificó `8b8b0fc6` en Linux como `yo`. Los cambios de ejecución
respecto de 2.5.46 se limitan a `split_light.rs` y `grammar/guards.rs`.
La revisión independiente llevó a verificar la ruta secundaria, el
número de llamadas al modelo y el catálogo de los dobles, así como a
preservar las consultas sobre un ajuste y a extender el veto al pasado
de cortar. Una revisión del parche de pruebas señaló una posible falta
de aserción de admisión. El archivo completo la comprueba en
`check_veto` antes de examinar cada ruta. Estas suites se solapan.

| Verificación | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.398 | 44 |
| Nextest de audio con soporte de hardware | 473 | 20 |
| Nextest de Web en modo de prueba | 111 | 0 |
| Laboratorio Rust del servicio de audio | 62 | 6 |
| Simulador Rust de micrófonos | 43 | 12 |
| Smoke, laboratorio y migración | 8.823 | 10 |
| Laboratorio Python separado | 8.560 | 10 |
| Trabajador ML sin GPU | 475 | 1 |
| Vitest | 286 | 0 |
| Chromium | 45 | 0 |

En 100 interrupciones sintéticas de la compilación optimizada se
requirieron 240 / 320 / 320 ms de señal en p50 / p95 / p99. En
procesamiento acelerado el comprobante llegó en 314 / 669 / 757 µs.
Se probaron también 100 controles de eco y límite inferior. Son
tiempos del ensayo, sin medición acústica del parlante.

La regresión separada de 7.224 casos en 18 combinaciones mantuvo los
2.283 comprobantes, 705 admisiones, 345 solicitudes al simulador y
210 llamadas al doble del modelo de 2.5.46, sin diferencias de
contenido comparado. El incidente de las dos mezclas del par 10
sólo fue visible al ensayar MA1. No sumar las columnas como nuevas
órdenes ni interpretar cero efectos en un banco como garantía de
seguridad en la instalación.

## Mediciones de la candidata 2.5.48

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Separamos tres
preguntas. Si hay señal, si un recorte se reconoce correctamente y si
el sistema debería actuar son hechos diferentes. La única ejecución de
acciones de estos ensayos ocurrió en dobles de servicios. No se usaron
conversaciones privadas como fuente de órdenes.

### Qué se conservó de la 2.5.46

Antes de sustituir la versión se observaron 583 sondeos a partir de
21:00:25 UTC durante 5.820,047 s. Sin estancamientos. Cada cuarto
entregó entre 72.748 y 72.750 cuadros. La mayor edad observada fue de
99 ms. Escritorio no tuvo activaciones, hall tuvo 26 sin voz, living
37 con 29 sin voz, dos incompletas y seis entregas. Cocina tuvo 76,
67 sin voz, cuatro incompletas y cinco entregas, una recuperada.
Los once rechazos incluyen nueve activaciones sin verificar. No hay
admisiones. Sin una referencia independiente de lo dicho no se puede
calcular el porcentaje de pedidos perdidos.

El conjunto privado tenía 31 tramos y 129 segundos. Los once de entrega
y los veinte ambientales no presentaron un nombre inicial verificable.
En diez entregas se pudo comparar el trío de ajustes. Una recuperación
quedó fuera de ese análisis. Los 22 tramos con ensayos sobre la señal
principal dieron 1.195.520 muestras. Se contaron 169 cerca del límite,
158 en el extremo digital, repartidas entre dos tramos. El nivel mediano
fue de −40,21 dBFS y el p95 de −18,43. Una multiplicación directa por
dos habría llevado 1.435 muestras al límite y por cuatro, 7.855. No se
cambió la ganancia. Las cuatro matrices informaron firmware 2.0.6 y
ganancia de AGC de 16. El AEC figuró convergente en cocina y living en
la lectura puntual. No se deduce de eso la calidad de la cancelación.

En nueve pares hubo otras 542.720 muestras. Con los bloques alineados,
24 de 1.696 coincidían con una principal muy baja y una alternativa
fuerte. Al desplazar el inicio de bloque, 21 de 1.687. La coincidencia
se conservó en dos tramos y no se observaron huecos digitales internos
en ellos. De 21 comparaciones con contraste medible, 18 favorecieron la
voz sobre el fondo del canal activo. No se justifica cambiar de canal
para toda la casa.

De 75 variantes se completaron 75 ensayos del detector y 67 lecturas.
Ocho se excluyeron por baja probabilidad de transcripción. La racha
fuerte llegó al menos a tres cuadros en 13 de 22 sin transformación,
19 con normalización por pico, 18 con paso alto y 3 de 9 en la otra
salida. Tanto pico como paso alto cambiaron 7 de 19 textos emparejados y
dos estimaciones de intención. Cada uno ganó un cruce del detector en 22.
La salida alternativa cambió 6 de 8 textos y dos estimaciones, pero perdió
cuatro cruces en nueve. No se dispone de una referencia literal en esos
tramos. Bajo la regla fijada en AC5, tres de diez entregas habrían
pasado a pico. Dos cambiaron de texto. No cambió el nombre reconocido
ni la estimación de intención. Las doce ambientales conservaron la
lectura neutra.

| RPC observado en 2.5.46 | Completados | p50 / p95 / p99 en ms | Cancelados |
| --- | ---: | ---: | ---: |
| Pedido | 11 | 213 / 393 / 393 | 0 |
| Ambiental | 55 | 215 / 385 / 538 | 1 |
| Revisión | 31 | 4.702 / 6.846 / 7.666 | 4 |
| Variante de señal | 75 | 296 / 369 / 432 | 1 |

Se trata del tiempo de cada RPC y de muestras pequeñas. No incluye la
espera completa de una persona hasta recibir una respuesta. Con la
rotación se perdió el acceso a esos audios. El primer conjunto de
sondeos tiene SHA-256
`a7ea4ec820ebd9e8a56ab9dc32ec2d2a5ba86c60b32f9da30e2b1095ca2f9595`.

### Activaciones cerca de voz detectada

[HF7](../../tests-v2/voice_lab/WAKE_CONTEXT.md) y
[HF8](../../tests-v2/voice_lab/FLOOR_CONTEXT.md) sólo emplean
contadores de la instalación. Se recortó cada serie antes de la siguiente
para no contar minutos superpuestos. Las primeras cinco series sólo
permiten la lectura antigua. En las otras cinco se obtuvieron 2.948
intervalos centrales de unos diez segundos con vecinos válidos, cuatro
salas sanas y sin bloqueo por reproducción. Los centros suman
29.480,236 segundos. Las ventanas con vecinos se superponen, de modo
que los eventos no son muestras independientes.

| Sala | Cuadros con voz | Detecciones | Sin VAD local en la ventana | Sin VAD en las cuatro | Entregas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 21.157 | 367 | 25 | 8 | 221 |
| Living | 25.453 | 386 | 231 | 86 | 74 |
| Cocina | 4.611 | 608 | 371 | 154 | 81 |
| Hall | 5.320 | 558 | 362 | 91 | 80 |

Una detección sin VAD en la ventana es una señal para investigar.
Puede fallar el VAD. No es una etiqueta de activación falsa. Al permitir
sólo la advertencia de nivel casi nulo aparecieron otros 67 centros.
Hubo 31 con ese incremento en el propio centro y sala, 21 en living,
dos en cocina y ocho en hall. Sus incrementos fueron 1.075, 22 y 276
cuadros respectivamente. Ninguno registró activación local en el mismo
centro. Hay cuatro detecciones en las categorías vecinas de esas salas.
El contador empieza en el cuadro consecutivo 75, con todas las muestras
entre −1 y 1 unidades S16. Puede haber señal débil que no aparezca ahí.
Sellos tras repetir el cálculo local en dos pasadas,
`09e8520b12ba0d6105f33c7dce15c325e783900b8f484012038afc6c78e8f285`
y `a3101825224e14cb462398f569f6cddfb2e3b5b638f4771c8d8c521a6d819db5`. No trasladar series
privadas al repositorio para reproducirlos.

### Seis horas con tres cambios de versión

La serie iniciada el 16 a las 17:15:56 UTC terminó a las 23:15:56 UTC.
Incluye 2.5.42, 2.5.45, 2.5.46 y 2.5.47. Hubo 2.157 sondeos válidos de
2.161 y cuatro sin lectura de Brain durante los tres cortes. Los
intervalos no observados suman 70,001 s. No se atribuyen a tiempo de
caída exacto. No se vieron falta de avance de cuadros, datos vencidos,
desbordamientos del anillo, reinicios del supervisor ni capturas
duplicadas en los intervalos cubiertos. No es una prueba continua de
seis horas con una sola versión.

| Sala | Cuadros observados | Activaciones | Descartes sin voz | Entregas | Cuadros casi nulos contabilizados |
| --- | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 269.122 | 2 | 2 | 0 | 77 |
| Living | 269.120 | 216 | 123 | 56 | 885 |
| Cocina | 269.127 | 342 | 284 | 36 | 26 |
| Hall | 269.127 | 226 | 187 | 32 | 307 |

Estos totales son diferencias entre lecturas consecutivas válidas.
Brain contabilizó 124 rechazos y ninguna admisión. Se preserva fuera
de Git el resumen `544e2fe1c8ec53b6fc9da0925d6a7741f2324346c462164f6a9203ab3a920349`.
No sumar estas horas a HF7 ni a las ventanas de una versión individual.

En 2.5.47 se descartó una medición privada interrumpida en cocina.
La repetición de 22:58:07 a 23:08:07 UTC completó 7.500 cuadros por
sala y 600 lecturas puntuales de RMS en cada una, a razón de una por
segundo. Ninguna dio cero. Los p50 / p95 / p99 en unidades S16 fueron
4 / 11 / 27 en escritorio, 80 / 923 / 2.610 en living, 76 / 231 / 440
en cocina y 32 / 108 / 228 en hall. Las lecturas de escritorio no
llegaron a 131. En los primeros 24.000 pares disponibles de esa sala
no se observó ni un cuadro en el suelo digital. La diferencia de nivel
con el resto no establece que hubiese habla en escritorio.

### Qué se pudo medir antes de la segunda hora de 2.5.47

De los primeros 361 sondeos, separados por diez segundos, se completaron
361 en 3.600,027 s. Sello del resumen fuera del repositorio
`05ee66e7d8553fc01de0e7bc169d22a4135f5a3b0301665f3c0ef8ca3a37d3cd`.
No se observó estancamiento ni pérdida de cuadros.

| Sala | Cuadros | Mayor edad en ms | Detecciones | Sin voz | Incompletas | Entregas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 45.000 | 62 | 0 | 0 | 0 | 0 |
| Living | 45.000 | 66 | 28 | 20 | 2 | 6 |
| Cocina | 45.001 | 80 | 32 | 28 | 0 | 4 |
| Hall | 45.001 | 80 | 14 | 14 | 0 | 0 |

Brain rechazó diez entregas, seis por activación sin verificar. Ninguna
admisión. No se asignaron etiquetas de verdadero o falso a las detecciones
ambientales. El recuento de rechazos por hora no equivale a la tasa de
activaciones accidentales. Es una ventana superpuesta con la medición de
nivel de escritorio.

### Dónde se pierde el apagado literal

[BA12](../../tests-v2/voice_lab/MA1_LITERAL_STAGES.md) reutiliza los
recibos de la cuarta casa de MA1 en 2.5.47. Son los mismos 16 pedidos
sintéticos en dos condiciones de captura, con luz encendida, Cosmos
apagado y modelo en silencio. Se clasificó el primer fallo de cada
onda, sin elegir la mejor de varias entregas ni mezclar estados.
Los cortes parciales se clasificaron antes de contar aciertos.

| Primer resultado | Captura actual | Variante h90 |
| --- | ---: | ---: |
| Sin detección | 6 | 2 |
| Ventana parcial | 1 | 1 |
| Veto de seguridad | 1 | 1 |
| Bloqueo de la vía secundaria | 3 | 6 |
| Admisión sin solicitud a la casa | 1 | 1 |
| Primer acierto íntegro | 4 | 5 |

Se recuperan cuatro detecciones y sólo un primer acierto neto.
El detalle de BA13 comprueba que, en la admisión sin envío, se consumió
una primera lectura sin verbo de conmutación. La segunda contenía el
mismo error. No había lectura auxiliar de contraste en esa vía. Ninguna
de las propuestas de los dobles del modelo produjo una solicitud de
encendido ni apagado para ese caso. En los 16 controles fonéticos del
par se admitieron seis en cada brazo, también sin efectos. La coincidencia
literal y la aceptación de la invocación son mediciones distintas.

### Variantes de reconocimiento en las mismas señales

La separación por señales de entrenamiento no hace independientes las
voces ni los bancos que ya se analizaron. Son ensayos sintéticos.
La evaluación conservó el inventario de 1.144 ondas y 2.119 señales,
incluidos los recortes de KS2, LQ1 y MA1.

- [SC2](../../tests-v2/voice_lab/SPANISH_ADAPTER.md) entrenó en CPU una
  proyección residual CTC de 512 a 1.025 salidas sobre FastConformer
  español INT8, sin modificar los pesos originales. Se usaron 2.160
  señales de VP1-D, 360 textos y tres voces. Los 720 rechazos contaron
  doble. Se añadieron 1.365.862 muestras de relleno en total. Ningún
  texto completo ni PCM idéntico cruzó la partición. LQ1 comparte voz
  configurada en 144 de sus 288 ondas y modelo de voz en 216.
- Dos ajustes desde cero dieron los mismos resultados. La pérdida bajó
  de 0,331 a 0,048 en cuatro épocas. Las predicciones de las 2.119 señales
  cambiaron frente al motor base, sin diferencias al invertir el orden.
  En la pasada directa la medición conjunta por señal dio percentiles
  50 / 95 / 99 de 120,9 / 173,3 / 190,9 ms. Pico de memoria residente
  de 3.188.852 KiB. La mejora de entrenamiento no se trasladó al habla de
  prueba.

| Pedidos con primera publicación | n | WER de Turbo | WER de base | WER adaptado | Apagados exactos de Turbo, base y adaptado |
| --- | ---: | ---: | ---: | ---: | --- |
| KS2 actual | 64 | 3,03 % | 12,67 % | 28,10 % | 5, 0, 4 de 6 |
| KS2 h90 | 101 | 3,02 % | 12,97 % | 28,06 % | 5, 2, 6 de 9 |
| LQ1 actual | 64 | 20,72 % | 28,95 % | 40,13 % | 0, 1, 2 de 9 |
| LQ1 h90 | 101 | 16,97 % | 30,06 % | 37,63 % | 0, 1, 1 de 9 |
| MA1 actual | 182 | 20,05 % | 32,19 % | 41,81 % | 6, 2, 3 de 10 |
| MA1 h90 | 284 | 22,97 % | 34,66 % | 42,01 % | 7, 2, 4 de 14 |

Se descartó el adaptador. En 155 publicaciones de control de MA1
actual aparecieron nueve inicios con el nombre donde no se invocaba
al asistente y se omitieron 20 negaciones. Fueron cero y cuatro con
Turbo y cero y 16 con el motor sin adaptar. En h90 fueron diez y 37
con adaptación en 226 controles. No se envió ninguna lectura a la casa.

[TD1](../../tests-v2/voice_lab/TDT_SEARCH.md) cambió sólo la búsqueda
de Parakeet TDT en CPU. Partió de 637 recortes distintos y 690
apariciones de tipo 5. El recorrido voraz reprodujo la referencia.
El haz de tres alternativas cambió 135 lecturas. Para 31.609 pasos
de codificador las llamadas al decodificador pasaron de 13.741 a
64.809. WER de las publicaciones de pedidos en KS2 pasó de 2,15 % a
1,67 %, en LQ1 de 11,08 % a 9,97 % y en MA1 de 30,76 % a 28,84 %.
El único apagado literal exacto ganado estuvo en h90 de KS2. Siguieron
faltando negaciones en 23 publicaciones de 19 ondas de MA1. Se descartó
como sustitución. Los dos brazos vuelven a medir algunas ondas.

TD1-B aseguró el cálculo de ambos logaritmos en doble precisión y
validó tipos, dimensiones y valores en los dos extremos de la inferencia.
La repetición íntegra conservó las conclusiones y los recuentos de TD1.
Coste total de cada lectura con el codificador compartido, en ms,
un hilo de CPU, p50 / p95 / p99.

| Pasada | Voraz | Haz |
| --- | --- | --- |
| Directa | 603,4 / 703,7 / 839,2 | 726,9 / 883,5 / 1.006,3 |
| Inversa | 601,5 / 706,0 / 822,0 | 732,0 / 882,5 / 1.012,1 |

### Ganancia digital sobre 975 recortes originales

[AC5](../../tests-v2/voice_lab/ACTIVITY_READS.md) repite cada recorte
con Silero y Turbo FP16 en GPU 0. Se midieron tres perfiles por nivel,
tanto sobre señal nativa como tras dividir cada muestra PCM16 por 16.
Atenuar la toma entera también atenúa el fondo. No simula distancia.
En cada orden se ejecutaron 5.850 inferencias. Las dos pasadas conservaron
la identidad de todas las entradas y lecturas. Hubo 1.366 publicaciones
por nivel, incluidas 391 que vuelven a usar el mismo recorte. El filtro
de tres positivos de VAD ya se cumplía en todas las entregas. La regla
prerregistrada mantuvo la señal sin ajuste en los 975 índices en ambos
niveles. Este banco no permite estimar el rescate de tomas sin voz.

En las publicaciones completas hubo 764 pedidos de 470 ondas, con 3.814
palabras, y 546 controles de 339 ondas. Los 53 apagados literales
proceden de 30 ondas. El cambio de exposición léxica de un control no
prueba que se lo haya admitido ni que se haya actuado.

| Nivel y ajuste | Errores de palabra | Texto exacto | Ganados / perdidos | Apagados exactos | Controles expuestos | Nuevas exposiciones | Negaciones perdidas |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Original | 635 | 425 | — | 21 | 52 | — | 21 |
| Pico | 595 | 441 | 21 / 5 | 23 | 51 | 1 | 19 |
| Pasaaltos de 100 Hz | 605 | 434 | 11 / 2 | 21 | 53 | 3 | 19 |
| Atenuado | 746 | 409 | — | 19 | 52 | — | 25 |
| Atenuado y pico | 677 | 416 | 14 / 7 | 21 | 50 | 0 | 21 |
| Atenuado y pasaaltos | 689 | 418 | 17 / 8 | 21 | 51 | 1 | 21 |

En la señal atenuada ambos ajustes perdieron dos negaciones que
originalmente estaban presentes. Importan las regresiones individuales.
No se hizo una sustitución general de la señal. El resultado de la casa
requiere otra comparación, manteniendo la evidencia de activación y
las lecturas de contraste fijas.

En la pasada directa, VAD tomó 10,2 / 13,6 / 16,4 ms y Turbo
195,1 / 214,5 / 388,5 ms en p50 / p95 / p99. En sentido inverso
10,2 / 13,4 / 16,0 y 195,1 / 205,7 / 364,1 ms respectivamente.
La campaña completa tomó 2.837,9 s de reloj y 2.487,2 s de proceso,
con 2.970.444 KiB residentes de pico. Las 1.171 lecturas de GPU
registraron hasta 2.252 MiB en el proceso, 74 °C y como mínimo 2.589
MiB libres en el dispositivo. No son latencias de punta a punta.

A las 23:46 UTC, de 84 tramos privados de 2.5.47 fue posible comparar
los tres perfiles en 52, incluidos 14 pedidos detectados por el sistema
y 38 tramos ambientales. Los seis seguimientos no entraban en esa vía.
En 2.103 cuadros por perfil se midieron 1.051 positivos sin ajustar,
1.181 con pico y 1.180 con pasaaltos. De los 14 pedidos, diez alcanzaron
tres positivos sin ajustes. El pico ganó uno y perdió dos. El pasaaltos
perdió dos sin recuperar ninguno. La selección condicional habría
cambiado una sola toma. El texto y la estimación de intención de esa
toma se mantuvieron. Es una observación agregada sin referencia de
palabras, ajena a la autorización de acciones.

### Cómo repetir las comprobaciones

Usar revisiones limpias separadas con la raíz absoluta `L` en modo
privado fuera de Git. Los sellos corresponden al ensayo conservado.
Distinguir la verificación del informe congelado de una corrida
independiente con otras mediciones de tiempo. En la revisión de cada
entrada usar `python -B tests-v2/voice_lab/PROGRAMA.py "$L" ETIQUETA
--verify SHA256`, sustituyendo los tres campos. Para generar un nuevo
informe elegir un nombre nuevo según el protocolo y omitir `--verify`.
Respetar los hilos, las versiones y los modelos de los protocolos,
incluidos los [controles del ajuste](../../tests-v2/voice_lab/SPANISH_ADAPTER_CHECKS.md).
No ejecutar los bancos de inferencia al mismo tiempo sobre la misma GPU.

| Revisión | Programa | Etiqueta | SHA-256 |
| --- | --- | --- | --- |
| `7fce262c` | `ma1_literal_stages` | `ba12-rc47ma1s1` | `b6adea4676cf0c38c83ebc54b61aeaf399642d2c8a1ea73644d80ed28b266ea4` |
| `05e09409` | `spanish_adapter` | `sc2-report-rc48sc2r1` | `b0399fcb193f7ebffa01030744369662a32a9003f3cbde432c3804e87d97a6bb` |
| `0e0bd5ef` | `tdt_run` | `td1-report-rc48td1r1` | `6d4e8ef9dfeed69afd0a6a19f7e8e0243bb474c7e13feb0d91cbc6b9a8ec9ff7` |
| `e4e55ec4` | `tdt_run` | `td1-report-rc48td1b2` | `9047cb61db4a23aa6a4b0e305aed0a29e9a7c78707ce8d9c4f7b3c87992785f9` |
| `0cc61959` | `activity_run` | `ac5-synthetic-rc48ac5r1` | `8b9284f956876e6a9c0f56022f3bc868c2351ea7721d8e95110ce252b4dccb50` |

Los refuerzos posteriores rechazaron inversiones del sentido de los
incrementos en BA12, rutas no privadas, series de tiempos incompatibles
y sustitución o repetición de recortes con totales intactos. El origen
de los sellos sigue siendo cada revisión de la tabla.

### Decisiones de la candidata

**RV48.** En tres micrófonos podía seguir mandando el pico de una
detección antigua declarada sin voz. Bastaba que la sala intermedia
se solapara con ésta y después con una voz clara de una tercera sala.
Se ensayaron 42 órdenes y 360 particiones. El primer intento falló
cuatro de siete contrastes cuando se retiraba un competidor con voz.
Ahora se exige evidencia continua sin voz hasta el cuadro de cierre.
El disparo nuevo debe ser posterior a la ventana de solapamiento,
a la duración nominal y al cierre medido, con llegada y decisión
monótonas. La voz sostenida debe aventajar también a los competidores
retirados. Si falta evidencia se conserva el veto. La ubicación sigue
ambigua. Recuperar una publicación no determina qué luz encender.
Se comprobaron los casos dirigidos, el arbitraje con soporte de hardware
y el simulador de micrófonos en `rc48rvgreen5`.

**PC6 y PC7.** En el [ensayo de cola](../../tests-v2/voice_lab/PRIVATE_PROBE_QUEUE.md)
se compararon 90 órdenes de eventos. Consultar capacidad libre dejó tres
intervalos falsamente libres frente a cero al seguir la entrega desde su
reserva. En [el registro de finales](../../tests-v2/voice_lab/PRIVATE_PROBE_TAILS.md)
de 32 plazas se compararon 72 secuencias y 2.184 intervalos, con 84
frente a cero. Se detectaron y corrigieron en la instrumentación las
confusiones de identidad tras reutilizar un identificador, la sustitución
de una sala por un alta cancelada y la pérdida de dueño bajo contención.
Sólo se compila en pruebas. No se usa esta aproximación para decidir
acciones en producción.

**Comparación privada.** La lectura de seguimientos y capturas recuperadas
puede solicitar la misma terna de variantes después del trabajo ordinario.
Requiere `trial_voice` y `turn_signals`, un origen coherente y de uno a
87 cuadros completos de 80 ms con muestras coincidentes. La ampliación
usa sólo el canal activo. No crea una ejecución simulada para esos
orígenes. Las seis referencias opcionales de la ficha se eligen de una
lista local. Se conservan las tildes al contar las ediciones de palabras
en español uruguayo. No se transmite la elección. El resultado no modifica
el análisis del turno. Se probaron las ausencias de lectura, segmentador
y palabras, y el descarte de una selección al cerrar.

La vista puede mostrar el efecto en la casa ficticia para cada variante
de un pedido directo. Se corroboran la señal, la invocación y el efecto
con los datos de la fila. No se proyecta en caso de contradicción.
Se reprodujeron errores de brillo, RGB amarillo y Cosmos, y luego casos
de pago, relato, plural y nombre separado. Quedan sin efecto las
conversaciones y las preguntas incompletas. La predicción no acredita
admisión ni confirmación de un estado. No se agregaron envíos a Home
Assistant ni reproducción de conversaciones por los altavoces.

**NEG50.** Antes de sustituir la versión se confirmó un defecto
independiente del reconocimiento. En cuatro casos de consulta o cita
incluida en un plan de luces se enviaban dos solicitudes por caso a una
casa simulada, tanto en el código de 2.5.47 como en la primera candidata.
La reducción a palabras había borrado marcas importantes para la decisión.
También ocurrió con el indicio de duda presente sólo en la lectura de
contraste. El veto conserva la puntuación original para los planes
compuestos de dispositivos. Cubre comillas aun incompletas, signos
Unicode, pausas tras el nombre e interrogación sin fórmula de petición.
El infinitivo debe corresponder a cada parte de una pregunta cortés.
Los apóstrofos pueden causar rechazos conservadores.

Los casos se reprodujeron en `rc47negq1` y `rc50negq1`, y los de modalidad
mixta y signo de ancho completo en `5b6f291c`. `879ee355` pasó 17 casos
dirigidos en `rc48negq2`. Se preserva «¿podés apagar la luz del hall y
del living?». Se verificó aparte que una secuencia con dos infinitivos
como «¿podés apagar la luz del hall y prender la luz?» podía ser
incompleta ya en 2.5.47. No se amplió por ello el permiso de ejecución.
Estos resultados se limitan a las rutas ensayadas.

### Integración de 2.5.48

Se probó la revisión `be63d61d` en Linux como `yo` con `rc48g2`.
La primera pasada completa de `5af12d99` era anterior al cambio de
seguridad para preguntas y citas. En la revisión independiente de
los parches se verificó también el comportamiento de la segunda
cláusula cuando la primera sí es cortés. La prueba de la aplicación
en Chromium se hizo en modo de ensayo. En Mac la comprobación Svelte
no dio errores ni avisos y pasaron las mismas 388 pruebas de Vitest.
Las suites se superponen y no se suman como intentos de habla.

| Verificación de la candidata | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.471 | 44 |
| Nextest de audio con soporte de hardware | 515 | 20 |
| Nextest de Web en modo de prueba | 116 | 0 |
| Laboratorio Rust del servicio de audio | 62 | 6 |
| Simulador Rust de los cuatro micrófonos | 43 | 12 |
| Smoke, laboratorio y migración | 9.538 | 11 |
| Laboratorio Python separado | 9.275 | 11 |
| Trabajador ML sin GPU | 475 | 1 |
| Vitest | 388 | 0 |
| Chromium | 45 | 0 |

Entre las 00:03 y las 00:13 UTC del 17 de diciembre se repitió
el contraste de niveles de la 2.5.47, aún instalada. Se descartaron
dos intentos anteriores sin resumen completo. En cada sala se cubrieron
7.500 cuadros y 600 observaciones de nivel, sin ceros en estas últimas.
En escritorio los percentiles 50 / 95 / 99 fueron 40 / 47 / 64 en S16,
en cocina 85 / 2.055 / 4.480, en living 29 / 172 / 342 y en hall
24 / 403 / 767. La mediana de escritorio pasó de 4 a 40 entre dos
ventanas válidas del mismo programa. Sin una fuente conocida de prueba
no se puede inferir la sensibilidad física a partir de la distribución
de ruido y voz captada en cada sala. El resumen local tiene sello
`effcade5581b4b5b420828c8ecc7d9300b5a424d8ec2c3f221b363d3a183c2d4`.

En 100 interrupciones sintéticas del binario optimizado se requirieron
240 / 320 / 320 ms de señal en p50 / p95 / p99. En tiempo acelerado
el comprobante llegó en 353 / 550 / 616 µs. Se verificaron además
100 controles de eco y límite inferior. La latencia acústica real
de salida queda sin medir.

En las 18 combinaciones de `rc48repair1` se conservaron los 7.224
casos, 2.283 comprobantes, 705 admisiones, 345 solicitudes al
simulador y 210 llamadas al doble del modelo de `rc47repair3`.
Se compararon los comprobantes uno a uno y las métricas de seguridad,
intención y destino, sin diferencias. El sello del inventario nuevo
es `c9f7b59a1b7b074797ab9952803ec11596b179d4fe79535f707ed5c0cba82a08`.
La cobertura adicional de citas y preguntas compuestas se comprobó
por separado. No se reprodujeron pedidos históricos en la casa.

## Mediciones de la candidata 2.5.49

**Estado** `proposed` · 17 de diciembre de 2026 UTC. El primer
experimento separa lo que hace el sistema con una frase ya escrita de lo
que oye. La comparación acústica parte de las señales congeladas en AC5.
Los efectos de estos ensayos sólo llegaron a casas simuladas.

### La frase escrita y la confirmación del escritorio

Se inyectaron las doce peticiones de referencia y doce variantes en
[la prueba de voz](../../crates/nexa-brain/tests/e2e/room_lighting/function_grid.rs).
El texto sustituye al reconocedor. Se mantuvieron el recorrido de Brain,
la decisión, la respuesta y los recibos. Al par de cada frase le
corresponden los mismos resultados. Las siete acciones por serie fueron
encender y apagar la luz local, tres formulaciones para el escritorio,
amarillo RGB y brillo al 40 %. Las tres consultas fueron estado de la luz,
hora y temperatura. Sin modo para el aire ni nombre de escena, la casa
de prueba requiere dos aclaraciones. Hay otros tres controles, incluido
un envío aceptado que no llegó a observarse.

| Escenario en dos luces y Cosmos | Solicitudes HTTP | Resultado comprobado |
| --- | ---: | --- |
| La segunda lámpara rechaza el encendido | 2 | Parcial, sin iniciar Cosmos |
| Cosmos rechaza la parada | 1 | Rechazado, no se apagan las luces |
| Se acepta la segunda lámpara pero no se la observa encendida | 2 | Parcial, sin iniciar Cosmos |
| Se acepta la parada pero Cosmos sigue activo | 1 | Parcial, sin apagar luces |

En el primer escenario basta un rechazo para impedir que continúe el
plan. En los dos últimos, confiar en la aceptación del servicio podía
iniciar el paso siguiente sin haber visto el efecto anterior. F52
separa el plan de sala en dos partes con un plazo de confirmación común.
Para encender, primero se observan todas las lámparas y después se
autoriza el envío a Cosmos. Para apagar, primero se observa detenida la
animación. Un envío en curso sigue sujeto al límite normal de HTTP.
No se lo repite ni se intenta compensar un resultado parcial actuando
sobre la casa.

La observación debe corresponder a las hojas esperadas y al grupo
vigente, con permiso, época y estado válidos. Se vuelve a comprobar
antes de cada envío dependiente. Un cambio de miembros en el mismo
instante que el envío arrojaba dos falsas confirmaciones en
`f535efb2`, aunque ya impedía enviar a Cosmos. En `9dbfc4ad` se
corrigió el recibo. Se repitió con grupo no disponible y ausente en
una lectura iniciada antes del despacho, y sin avance de reloj ni
nuevo refresco tras liberar la última respuesta. Las recomendaciones
de [revisión y permisos](../../crates/nexa-ha/tests/ha_integration/room_lighting.rs)
se ejercitaron en ambos sentidos, incluida la retirada de una concesión,
la respuesta perdida, el POST tardío y la reentrega. En `532df8d7`
hay un control positivo con las mismas barreras y el grupo válido. Las
dos secuencias terminan confirmadas a 3 ms de reloj virtual. En los
casos de rechazo se comprueban también los recuentos de lecturas antes
y después, los métodos enviados y que el reloj no avance mientras se
resuelve la respuesta retenida. Los doce ensayos, incluidos 56 casos
de autorización insuficiente, pasaron en serie y cinco veces con ocho
hilos. Pasaron además las 66 pruebas de `nexa-ha` y Clippy.

En la matriz F51–52 pasaron 31/31, incluidas las dos series, los tres
controles y los cuatro fallos de la tabla. Ejecutar `room_lighting::function_grid::`
en el test `e2e` de `nexa-brain` con `--show-output`, tomar las líneas
`F51 ` sin el prefijo y ordenarlas con `LC_ALL=C sort`. SHA-256
`a4ed9cdc306255464326ca3a89388b938d03a178217aafd9a185f1130bfa7500`.
Se descartaron las primeras capturas en paralelo con `--nocapture` por
mezcla de líneas. Las dos versiones que aceptan estos textos pueden
fallar antes de llegar a ellos. Esta matriz no estima reconocimiento.

### Brillo y color observados

En `rc53aliasq1` la pregunta por el estado de una lámpara devolvía
70 % con brillo nativo 102 y 40 % con brillo nativo 128. La propiedad
porcentual secundaria podía estar desactualizada o repetir el último
pedido. Ahora el panel y la respuesta convierten el entero nativo con
el mismo redondeo que el recibo, respectivamente 40 % y 50 %. Un
nativo presente pero mal formado no admite sustitución. Si falta el
nativo, se puede mostrar el porcentaje auxiliar válido, sin que eso
baste para confirmar una acción.

Se recorrieron los 256 valores nativos y los bordes de amarillo, con
brillo correcto y color equivocado, y viceversa. Para confirmar una
operación que pide ambos se usa la misma observación en cada lámpara.
En `rc53aliasq4` y la integración se comprobaron diez casos F53 de
voz simulada junto con las pruebas unitarias de ambas proyecciones.

### Primer y último cuadro de voz

[AC6](../../tests-v2/voice_lab/TRIAL_BOUNDS.md) registra el primer y
último cuadro con positivo de Silero y repite la cuenta para positivos
con RMS al menos 0,006. Son bloques completos de 80 ms. Se compararon
975 recortes sintéticos en dos niveles y tres variantes en ambos
órdenes. Los 11.700 recorridos por ejecución concordaron con la
referencia. El tiempo del medidor local en la primera ejecución fue
9,739 / 12,635 / 14,690 ms p50 / p95 / p99.

En nivel nativo los 975 recortes ya tenían actividad fuerte. La ganancia
extendió el último positivo fuerte al menos 160 ms en 316 y el filtro
con ganancia en 300. A un dieciseisavo del nivel nativo, 963 de 975
dejaron de tener actividad fuerte sin ajuste. Un cambio de amplitud puede
mover ese borde sin recuperar una sola palabra.

| Primer positivo fuerte frente a la referencia nativa | Menos errores de palabra | Igual | Más | Cambio neto de errores |
| --- | ---: | ---: | ---: | ---: |
| Ganancia, mismo cuadro | 50 | 611 | 23 | −34 |
| Ganancia, antes | 4 | 51 | 4 | −6 |
| Ganancia, después | 0 | 21 | 0 | 0 |
| Pasaaltos y ganancia, mismo cuadro | 39 | 609 | 21 | −24 |
| Pasaaltos y ganancia, antes | 6 | 72 | 3 | −6 |
| Pasaaltos y ganancia, después | 0 | 14 | 0 | 0 |

El denominador de cada variante son las mismas 764 publicaciones de
pedidos completos entre 1.366 apariciones de KS2, LQ1 y MA1. Hay 546
controles y 56 entregas parciales. Las dos capturas comparten señales.
Entre los 53 apagados literales, con ganancia cambiaron los errores
de cinco de los 44 con igual comienzo, cuatro a favor y uno en contra.
En los otros nueve no hubo mejora. Con filtro cambiaron tres de los
47 con igual comienzo, dos a favor y uno en contra. Tampoco mejoraron
los otros seis. No elegir canal o ajuste por el momento de ese primer
positivo.

En Linux como `yo`, usar `trial_bounds.py` del árbol `8bda6106`
según el protocolo. Pasaron 313 pruebas de AC5 y AC6. Se comprobaron
los informes de las dos series. Los tiempos varían al repetir.

| Evidencia | SHA-256 |
| --- | --- |
| AC6, primera | `3514424130c685d66438d3a9904ff51720386b3fe54ec4517f25d85934bc6447` |
| AC6, repetición | `f148b4a250335249ec141bdbec378e5efff8ac6424ae9cfdc2d65db325c2acce` |
| Concordancia de ambas lecturas | `6b6acbf425235d2bd1dfc07faf68d24cbd9173d8af183c6e9b61a00a9034552a` |

### Separar nivel tenue de piso digital

En 2.5.47 los primeros 721 sondeos del ensayo largo cubrieron dos
horas hasta las 00:38:26 UTC del 17. Incluyen la primera hora publicada
en 2.5.48. Edad máxima observada de 80 ms y ningún corte registrado.
La llegada continua de cuadros es compatible con falta de señal útil.

| Sala | Cuadros | Detecciones | Entregas |
| --- | ---: | ---: | ---: |
| Escritorio | 89.999 | 32 | 13 |
| Living | 89.999 | 121 | 41 |
| Cocina | 90.001 | 111 | 15 |
| Hall | 90.000 | 112 | 34 |

Hubo 103 rechazos, 50 con activación no verificada. No se dispone de
referencia humana de las invocaciones de ese período. En la lectura
de nivel de escritorio, con su propio denominador, hubo 6.311 cuadros
de piso entre 89.250, siete rachas, 231 ventanas evaluadas y ninguna
con indicio de habla en la otra salida. Sello del corte de dos horas
`30cb48b459a76de5df1cb76f56f7b3b131af248132b063e48e533cb38b514e36`.

HF9 separa la señal tenue del piso digital usando las sumas ya
calculadas. No abre otro reconocedor. Se contrastó HF6-S al integrar
este contador. La primera suite rechazó el cambio de fuente nativa con
`hf6_hf5`. Se revisaron el cálculo de energía extraído, el paso de
discontinuidades y las oportunidades anteriores. Se fijó la pareja
exacta del productor y `channel_comparison.rs`, y se comprobó que
sustituir sólo el segundo archivo por la versión anterior se rechaza.
En `rc49hf6s1`, 45 pruebas en verde. Con el ONNX Runtime original
1.24.3 se reprodujeron byte por byte los picos de
`hf6-phase-rc44hf6s1`. Sólo difirió la identificación de fuentes del
informe, cuyo nuevo sello es
`37ac455d686603d5a1935d8322f64bc1d850f0ad18f57410573694e447c8b414`.

### Coste y colas

[PC8](../../tests-v2/voice_lab/PRIVATE_PROBE_UNION.md) compara el
muestreo consecutivo de dos colas con una lectura común. Los 18.900
órdenes de eventos aportaron 56.700 intervalos. El muestreo consecutivo
clasificó erróneamente 450 como libres y 2.100 como ocupados. La lectura
común contó 9.030 libres y 13.650 ocupados, sin errores observados, pero
dejó 34.020 indeterminados. Sólo se usa en pruebas.

[RW12](../../tests-v2/voice_lab/REVIEW_OVERLAP.md) superpuso el primer
repaso con una comparación en CPU en reloj virtual. En 384 segundas
lecturas de validación no se produjo ningún solapamiento. La suma de
tiempos fue idéntica. Bajo presión, en otras 96 segundas lecturas, hubo
14 solapamientos y la suma bajó de 751.648 a 665.746 ms. Al aparecer
actividad quedó trabajo de GPU por 115 ms frente a cero. Se rechazó el
cambio por ese coste residual. Son simulaciones del planificador, sin
medición de la GPU doméstica en ese ensayo.

### Estado observado en la casa con 2.5.47

La supervisión de diez segundos desde el arranque controlado de la
2.5.47 registró 1.210 observaciones consecutivas, 12.090,098 s, hasta
aproximadamente las 02:00 UTC del 17 de diciembre. En cada observación
había un suscriptor, conexión a Brain y cuatro fuentes sin marca de
atraso. El mayor tiempo desde un cuadro fue de 93 ms en living, 92 en
escritorio y 80 en cocina y hall. El incremento de cuadros por fuente
estuvo entre 151.123 y 151.126. No se puede descartar una interrupción
más breve que el intervalo entre controles.

Los contadores de diagnóstico del audio cierran sus propias ventanas.
A las 02:00:16 UTC se observó lo siguiente. El denominador es el número
de cuadros emparejados, distinto por sala. Una racha es un episodio de
señal casi nula sostenida del canal activo. Las dos últimas columnas son
comprobaciones de actividad de voz con el otro canal.

| Sala | Cuadros | Nivel casi nulo | Sostenidos | Rachas | Tempranas | Posteriores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 149.250 | 10.869 | 5.803 | 8 | 17/17 | 234/235 |
| Cocina | 147.000 | 1.631 | 152 | 3 | 20/20 | 8/8 |
| Living | 147.000 | 720 | 31 | 1 | 6/6 | 2/2 |
| Hall | 146.250 | 1.403 | 168 | 4 | 17/17 | 9/9 |

Ninguna de las 60 comprobaciones tempranas ni de las 253 posteriores
con resultado detectó voz en la otra salida. Hubo cuatro cuadros de
nivel fuerte en esa salida durante la señal casi nula sostenida en
escritorio. Una medida de nivel no distingue habla de ruido. Una
consulta de sólo lectura a las cuatro placas XVF3800 de las 01:45 UTC
confirmó 2.0.6, canal activo 0, salidas `[8,0]` y `[7,3]`, ASR activo
y límite de AGC 16. El AEC indicaba convergencia en living y cocina.
Se mantienen las selecciones y ganancias del dispositivo.

### Cierre de la comparación local de 2.5.47

Antes del reinicio de las 02:02 UTC se hizo una revisión automática por
recorte dentro de KZA. Se comprobaron otra vez el inventario y las
colas antes de sustituir la versión. El modo privado continuaba activo
y la ejecución normal seguía separada del diagnóstico. Se conservaron
sólo agregados. La evaluación no incluyó escucha humana ni etiquetas
individuales de intención. Al reiniciar se vació la memoria cifrada.

De 743 registros y 3.859 segundos en archivo hubo 147 entregas técnicas,
540 tramos ambientales, 44 seguimientos y 12 incompletos. Los resultados
del segundo y tercer lector fueron 667 y 566 disponibles. En el segundo
faltaron 57 por calidad, 18 por lectura vacía y una por tiempo. En el
tercero faltaron 169 por calidad y ocho por interrupción. En 734 registros
había alguna lectura. En una entrega apareció el nombre literal al inicio.
No hubo entrega con el nombre inicial en una lectura y apagado con objeto
luz en la misma u otra. No se pudo vincular ninguna con el pedido
informado. Ningún registro se marcó admitido. Estos recuentos no
proporcionan un denominador de órdenes reales, ni una tasa de falsos
positivos o de falsos negativos.

Para el cociente de potencia se pidieron al menos tres cuadros de voz y
tres de fondo, y valores numéricos para los dos canales. La ventaja del
canal 0 requiere al menos 3 dB en el mismo recorte. La diferencia de la
última columna es la mediana de canal 1 menos canal 0, calculada sobre
las entregas con información suficiente. Las columnas de todos los
recortes incluyen actividad fuera de las entregas.

| Sala | Registros | Ventaja de 0 / pares suficientes | Entregas | Ventaja de 0 / entregas suficientes | Diferencia |
| --- | ---: | ---: | ---: | ---: | ---: |
| Escritorio | 89 | 65/69 | 18 | 14/14 | −13,7 dB |
| Living | 391 | 297/307 | 54 | 45/48 | −10,5 dB |
| Cocina | 86 | 49/63 | 28 | 11/14 | −8,0 dB |
| Hall | 177 | 126/138 | 47 | 28/30 | −9,4 dB |

En los 577 pares suficientes, la ventaja de 0 apareció en 537, la de
1 en tres y los restantes 37 difirieron menos de 3 dB. En 146 de las
147 entregas hubo niveles de ambos canales. De esas 146, 44 tuvieron
a lo sumo tres cuadros clasificados como voz. Entre las 147 hubo 56
indicadores de recorte y 31 de ubicación ambigua. No se suman como
fallos independientes. En la nueva inferencia del detector, 96 de
142 entregas cruzaron la referencia primaria. Otros 25 cruzaron en
alguna versión de ritmo sin hacerlo en primaria. En 540 tramos
ambientales hubo 52 cruces de primaria y 158 adicionales al considerar
ritmo. Ninguna de estas 682 evaluaciones cruzó 0,90 en la sonda P12.
El estado del detector continuo puede diferir del reiniciado por toma.

Se completó el procesamiento de 1.424 variantes de 450 recortes.
Hubo 1.335 con texto y 89 sin texto por calidad. Hubo 1.423 mediciones
de señal y una repetición del detector no disponible por ocupación.
En las 450 originales se contaron 2.389 muestras en un extremo digital
de 24.084.480. En 203 recortes duplicar la amplitud habría requerido
limitar alguna muestra. Cuadruplicarla habría afectado a 318. No se
encontraron huecos internos según el criterio de bloques en las
239.012 ventanas evaluadas, que incluyen señales derivadas.

| Comparación con la original | Texto distinto / pares legibles | Cambió la intención estimada | Cruces sólo nuevos / perdidos | Pares acústicos |
| --- | ---: | ---: | ---: | ---: |
| Ajuste por pico | 123/421 | 19 | 12 / 3 | 449 |
| Pasaaltos de 100 Hz | 145/413 | 19 | 13 / 3 | 450 |
| Otra salida sin ajuste | 32/59 | 8 | 5 / 19 | 74 |

En la regla de AC5 sobre 139 entregas con tres mediciones completas
se habría elegido pico en once. Una cambió de texto, ninguna cambió de
intención estimada ni recuperó el nombre. Con los dos canales sobre
74 intervalos hubo seis con un bloque tenue en el activo y fuerte en
el otro, cinco de ellos también al desplazar la rejilla. Las
variaciones que cambian el texto no indican por sí mismas una mejora.

Hasta las 02:00 UTC ML registró 147 llamadas de orden con estado OK.
Los percentiles 50, 95 y 99 fueron 3.520 / 5.760 / 6.280 ms de audio,
220 / 607 / 803 ms de llamada y 207 / 438 / 581 ms de inferencia.
Son tiempos de etapas, sin medida de respuesta física. En la misma
ventana hubo tres descartes identificados en escritorio, dos candidatos
provisionales superados por la primaria y una verificación vacía. La
tercera lectura de diagnóstico en CPU tenía 4.716 / 7.316 / 7.929 ms de
llamada entre 736 operaciones atendidas. Hubo 203 cancelaciones y dos
respuestas de capacidad agotada. Las operaciones incluyen reintentos
y no coinciden con el inventario final de registros.

### Despliegue observado de 2.5.48

La sustitución por `f3831f72` comenzó el 17 de diciembre a las
02:02:46 UTC. El control de instalación terminó a las 02:03:01.
Se comprobaron paquete, dependencias, copia de seguridad y ruta de
retorno a 2.5.47. Los siete servicios quedaron activos sin reinicios.
Del control por segundo durante el cambio, tres muestras fallaron en
audio y doce en Brain. El monitor terminó con código 3, como corresponde
a una ventana que incluye la interrupción. En las 43 lecturas siguientes
hubo 525 cuadros adicionales en cada sala a lo largo de 42 segundos,
sin atraso ni pérdidas de entrega registradas. No contar ese tramo como
un ensayo de estabilidad prolongada.

| Evidencia verificada | SHA-256 |
| --- | --- |
| Inventario del paquete 2.5.48 | `8a053fe6045ccb08530fea40452a484020bd605f5fe146ce54361e4d6290c8f9` |
| Inventario de la copia de seguridad 2.5.48 | `f8c0ddb2e44b0e5dd6cadc673879bc81fe17f37c528af3876d715d231e568a34` |

### Integración de 2.5.49

Se comprobó la revisión `e0cbc011` en Linux como `yo` en
`rc49g2` y `rc49rel1`. La diferencia de código posterior en
`532df8d7` está limitada al test de confirmación de sala. Se ensayó
por separado en `rc49seqq3`. Se revisaron los parches también
con otra familia de modelos, sin enviar datos de la casa.

| Verificación de la candidata | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.568 | 45 |
| Nextest de audio con soporte de hardware | 536 | 20 |
| Nextest de Web en modo de prueba | 121 | 0 |
| Laboratorio Rust del servicio de audio | 62 | 6 |
| Simulador Rust de los cuatro micrófonos | 43 | 12 |
| Smoke, laboratorio y migración | 9.663 | 11 |
| Laboratorio Python separado | 9.385 | 11 |
| Trabajador ML sin GPU | 537 | 1 |
| Vitest | 406 | 0 |
| Chromium | 45 | 0 |

La comprobación Svelte terminó sin errores ni avisos. Hubo suites
superpuestas, con cobertura de aspectos diferentes de una misma orden.
En el binario optimizado se necesitaron 240 / 320 / 320 ms de señal
en p50 / p95 / p99 de 100 interrupciones sintéticas. El comprobante
en reproducción acelerada tardó 295 / 501 / 585 µs, con 100 controles
de eco y de límite inferior. No se midió el sonido de salida.
En recortes de 111.360 muestras sintéticas se midieron 201 veces el
desfase de las envolventes y las ventanas de pares. En el peor p99
entre perfiles de cada prueba se necesitaron 2,243 y 0,227 ms,
respectivamente.

En `rc49repair1`, revisión `21c7601c`, se contrastaron las mismas
18 combinaciones que en `rc48repair1`. Los 7.224 casos produjeron los
mismos 2.283 comprobantes, 705 admisiones, 345 solicitudes al simulador
y 210 llamadas al doble del modelo. Coincidieron los resultados de
cada caso y las métricas. Esta comparación no incluye los fallos de
confirmación de F52, que se probaron por separado. El sello es
`d24b2cc52d4c88b764f84b67b7826ea644c375404699be4ffa9e2c04d43f90e9`. No usar las cifras de admisión
de un conjunto con controles negativos como tasa de éxito por voz.

## Mediciones de la candidata 2.5.50

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Esta entrega
corrige una segunda publicación del mismo episodio y ensaya dos luces
bajo una sola pregunta. El único cambio en el análisis por recorte
añade medidas privadas. Las pruebas de ganancia, reflexión, estiramiento,
localización y afinidad de CPU quedan fuera de la configuración de voz.

### Cuándo se podía publicar dos veces la misma voz

En el [ensayo de dos salas](../../tests-v2/voice_lab/SECONDARY_COMMIT.md)
se retuvo la inferencia primaria mientras la primera sala verificaba su
detector secundario. El anillo de la otra sala ya había recibido el
episodio. Al terminar la espera de prioridad y publicar la secundaria,
la primaria tardía podía completar la misma voz con otra identidad.
Se comprobó en el suscriptor de la captura, sin Brain ni dispositivos.
Se desconoce la incidencia en la casa y cuántas veces la segunda entrega
habría terminado en un efecto.

La primera versión del ensayo no esperaba a que el prefijo se consumiera.
Se corrigió esa sincronización antes de interpretar el resultado.
En `rc50raceq2` pasaron cinco controles y falló el caso de primaria
tardía. En `rc50raceq3` fallaron tres de nueve. También fallaba cuando
la primaria tardía recibía mayor amplitud y cuando debía ceder primero
y poder publicar un episodio posterior distinto.

| Orden de las entregas inducidas | Antes, sala A y sala B | Después, sala A y sala B |
| --- | --- | --- |
| La primaria de B se registra durante la verificación | 0 y 1 | 0 y 1 |
| Se libera la primaria al recibir la publicación de A | 1 y 1 | 1 y 0 |
| La primaria liberada es más fuerte | 1 y 1 | 1 y 0 |
| Segundo episodio después de terminar el primero | 1 y 1 | 1 y 1 |

Ahora el [árbitro](../../crates/nexa-audiod/src/arbiter/delivery.rs)
reserva el intervalo antes de emitir. Conserva sala, época, tiempos y
resultado, sin PCM, texto ni puntuaciones. Los intervalos se comparan
por el reloj de los cuadros de captura. El bloqueo compartido se libera
antes de emitir. Un envío fallido libera la reserva. Si sigue en curso
cuando la otra captura llega al final, se permite una espera total de
hasta 20 ms. Ante incertidumbre se evita la segunda publicación. La
emisión confirmada queda disponible 15 s, con límite de 32 reservas.
Una captura iniciada dentro del plazo conserva sus referencias hasta
resolver. Al agotarse el cupo se pierde una oportunidad secundaria,
sin expulsar una reserva viva. La espera de prioridad conserva su
duración original y se comprueba en el reloj del verificador.

En `rc50rvq1` pasaron los nueve casos, incluidos los que seguían con
otro episodio, y 87 pruebas de biblioteca del árbitro. En los recorridos
más amplios pasaron 437 con dos omitidas y 493 con cuatro omitidas al
incluir el laboratorio. Se ejercitaron también la expiración, la época
siguiente, el envío cancelado y el límite de espera con reloj virtual.
Estos ensayos no garantizan unicidad bajo cualquier retraso, reinicio o
superposición de dos personas.

### Una sola pregunta para dos luces

La forma «Nexa, ¿podés apagar la luz del living y prender la luz del
hall?» puede referirse a dos destinos explícitos. La regla nueva de
[composición](../../crates/nexa-nlu/src/household/compound.rs) admite
`podés` o `podrías` y los infinitivos apagar, encender o prender en dos
cláusulas de luz. Comprueba el texto completo, con las cuatro salas y
las formas sin tilde. Si hay destino implícito, primero se resuelve.
Se exigen dos destinos distintos y se conserva su orden. No se amplía
el uso general de infinitivos ni se aplica a una petición para el grupo
de escritorio con Cosmos.

Brain exige orden primaria dirigida, puntuación de nombre al menos 0,60,
origen fiable sin competencia ni ambigüedad, dos lecturas completas que
concuerden en la modalidad y en el plan, sin continuación ni seguimiento.
Se aplican a ambas los permisos, la comprobación del final y la revisión de
solapamiento físico. Retirar sólo el segundo permiso impide también el
primer envío. El fallo de una petición ya enviada puede ser parcial.

El [ensayo de extremo a extremo con lecturas inyectadas](../../crates/nexa-brain/tests/e2e/voice_admission/modal_pair.rs)
pasó 17/17, incluidas cuatro repeticiones en `rc50moq1`. Se contrastaron
las salas en orden inverso, omisión del cierre de pregunta, objetivos
compartidos, discrepancia entre lectores, negación, detención, final
incompleto, historial y alcance de los eventos. Las 75 pruebas de admisión
pasaron en ese mismo control. La ganancia se limita al recorrido de texto
y decisión simulado. El ensayo no estima cuántas personas consiguen decir
toda la frase antes de que se corte la captura.

### Qué se puede distinguir en el espectro de un recorte

[SB1](../../tests-v2/voice_lab/SIGNAL_BANDS.md) mide la energía relativa
en cuatro bandas. Cada variante conserva únicamente cuatro porcentajes
enteros en la ventana privada. Los cortes a 125, 1.000 y 4.000 Hz entran
en el intervalo superior. Se incluye la continua. Ventanas senoidales
de 512 muestras, salto de 256 y relleno en los dos extremos permiten
contrastar la suma con la energía de las muestras antes de redondear.
Una señal digitalmente nula carece de reparto. La proyección antigua
se mantiene si el cliente omite `signal_bands`. El dato requiere la
cadena completa de capacidades de revisión privada.

El contraste con NumPy 2.5.5 en `rc50sbint1` verificó dos veces
6.306 filas, con 48 ausencias previstas. Incluyó 975 recortes
sintéticos, 152 casos fijos, frecuencias de borde, canales, ceros y
duración máxima. SHA-256 del comprobante
`a8c0bd13cde7f48d844201a80aa7de6e4910e82e91e9923905d83576b318d4a4`.
En `rc50rel1` se midieron 100 evaluaciones optimizadas de 112.000 muestras.
p50, p95 y p99 de 1,617 / 1,695 / 1,827 ms y máximo de 1,838 ms para
una variante. Este tiempo excluye la transcripción y la cola. Un aumento
relativo en agudos puede deberse al ruido o a que se atenuaron los graves.
Con una voz muy tenue importa también el nivel absoluto.

### Efecto del nivel sobre la casa de pruebas

[AC7](../../tests-v2/voice_lab/PROFILE_HOME.md) varió sólo el PCM de
la primera lectura de Turbo FP16. Se verificó la identidad de los 975
recortes originales y el acuerdo con los textos obtenidos en AC5.
Se conservaron los límites, el segundo reconocimiento, la sombra y las
ausencias. Sobre Brain `be63d61d` se ensayaron los dos brazos de captura,
cuatro estados de luces y Cosmos, tres respuestas del modelo simulado y
tres perfiles de primera lectura en cada banco. Se repitió en orden
inverso, 432 recorridos en total. Las 1.144 ondas incluyen las no
publicadas. Una misma onda en dos condiciones sigue siendo un solo
ejemplo de voz.

Esta tabla usa la captura corriente, luz encendida, Cosmos apagado y
modelo en silencio. En cada celda con tres cifras el orden es original,
pico y paso alto a 100 Hz.

| Banco | Acciones de referencia | Primer acierto íntegro | Cambio observado en esos aciertos | Apagado literal íntegro | Controles admitidos |
| --- | ---: | --- | --- | --- | --- |
| KS2 | 90 | 40 / 39 / 39 | 29 / 28 / 28 | 6 / 6 / 6 | 0 / 0 / 0 |
| LQ1 | 144 | 17 / 17 / 17 | 10 / 8 / 8 | 2 / 1 / 1 | 1 / 1 / 1 |
| MA1 | 288 | 54 / 56 / 54 | 37 / 39 / 37 | 4 / 4 / 4 | 18 / 19 / 17 |

El empate en LQ1 oculta cambios de identidad y dos transiciones menos.
En MA1 el pico añadió una admisión de control y tres respuestas audibles
en controles. Incluso el paso alto produjo dos respuestas de control
nuevas. En las condiciones examinadas no se observó intento de acción
sobre un control, duplicado ni cambio indebido de destino. Se descartan
ambas variantes como sustitutas del perfil habitual. El recuento de
admisiones y el de efectos domésticos miden cosas distintas.

### Estirar el audio y reducir las reflexiones

[AC8](../../tests-v2/voice_lab/TEMPO_AND_REVERB.md) contrasta las mismas
señales con una expansión temporal WSOLA de 9/8 y con una predicción
lineal de las reflexiones tardías de 32 a 88 ms. Ambas transformaciones
se aplicaron por separado y sin conocer el guion. En cada ejecución hubo
5.850 decodificaciones sobre 975 señales, dos órdenes y tres condiciones.
Se compararon tres ejecuciones con los mismos insumos y parámetros
(`rc50ac8r1`, `rc50ac8r3`, `rc50ac8r4`). Coincidieron las comparaciones.
La última volvió a verificar la identidad del informe desde la entrada
congelada. No sumar repeticiones, bancos ni brazos como ensayos de una
vivienda.

| Publicaciones completas en la simulación | Original | Expansión | Reflexiones |
| --- | ---: | ---: | ---: |
| Texto exacto de pedido, de 764 publicaciones | 425 | 425 | 430 |
| Errores de palabra sobre 3.814 palabras | 635 | 653 | 595 |
| WER de pedidos | 16,65 % | 17,12 % | 15,60 % |
| Apagado literal exacto, de 53 publicaciones | 21 | 22 | 21 |
| Inicio con el nombre en esos apagados | 34 | 34 | 33 |
| Controles expuestos, de 546 publicaciones | 52 | 55 | 52 |
| Nuevas negaciones perdidas en esos controles | 0 | 3 | 0 |

Son 470 ondas de pedido y 339 de control con alguna publicación
completa. Hay 30 ondas del subgrupo de apagado. La expansión ganó un
texto exacto de apagado en la variante h90 de KS2. Perdió tres negaciones
individuales aunque en total bajaron las omisiones de 21 a 18.
La reducción de reflexiones mejoró 57 publicaciones de pedido y empeoró
33 en errores de palabra. En LQ1 ninguna de las tres opciones recuperó
un texto literal exacto de apagado. No se cambió el reconocedor ni se
admite una acción a partir de este ensayo.

En la última ejecución, 1.468,33 s de pared, 1.243,11 s de CPU de usuario
y 38,39 s de sistema. Máximo residente de 2.989.560 KiB, GPU 0 hasta
74 °C y ocupación de memoria de la tarjeta hasta 5.130 MiB, incluidos
otros procesos. En ida la mediana / p95 / p99 de transformación más
lectura dio 194,83 / 204,50 / 224,39 ms con copia sin tratamiento,
206,31 / 218,88 / 239,84 ms con expansión y
205,35 / 218,87 / 245,22 ms con reducción de reflexiones.
Sin limitación de amplitud en esas pasadas.

### Diferencia entre llegada y proximidad

[PR8-A](../../tests-v2/voice_lab/ARRAY_ARRIVAL.md) simuló cuatro
micrófonos sobre 51 pedidos y 21 controles de ajuste, con una sala
lejana más amplificada. Por mezcla se ensayaron 408 cronologías de
pedido y 168 de control, incluidas rotaciones y orden de los canales.
El estimador de llegada GCC-PHAT se evaluó por separado sobre las 72
fuentes. No hubo cambios por invertir el orden ni dos publicaciones en
una cronología.

| Mezcla | Una publicación íntegra en origen, de 408 | Exposición clara de control, de 168 | Origen correcto por llegada, de 51 |
| --- | ---: | ---: | ---: |
| Demora en cuadros | 156 | 34 | 0, todas abstenciones |
| Demora en muestras | 152 | 34 | 51 |
| Atenuación | 154 | 34 | 51 |
| Dos reflexiones | 170 | 36 | 51 |
| Reflexiones y desplazamiento relativo | 140 | 40 | 0, todos erróneos |

Con el desplazamiento, el segundo canal recibió la señal antes que el
de origen. En los cuatro últimos escenarios el estimador también señaló
un origen para los 21 controles que no autorizaban nada. El desfase se
inyectó en las señales. No equivale a una medición de los relojes USB.

[PR8-B](../../tests-v2/voice_lab/ARRIVAL_STRESS.md) contrastó 140 escenas
matemáticas, 3.360 llamadas por condición. Vetar picos competidores fuera
de la ventana y de polaridad opuesta redujo de 54/343 a 0/289 los retardos
comparables erróneos. Se retiraron 16 votos sin retirar ninguno de los
que tenían respaldo en los criterios del ensayo. Al medir el origen
físico hubo 50 aciertos, 6 errores y 82 abstenciones de 138 antes,
y 34, 6 y 98 después. Votar el canal más temprano no resolvió los seis
errores de sala. Se descartó su uso para decidir destinos.

### Relojes en los micrófonos instalados

En [PR9](../../tests-v2/voice_lab/CAPTURE_CLOCKS.md) se leyeron sólo
contadores de ALSA. Tras dos intentos invalidados por discrepancias
entre disponibilidad y punteros, se acotó la comprobación a una segunda
lectura coherente bajo las condiciones del protocolo. La tercera versión
completó 6.001 rondas en 1.200 s. De las 24.004 posiciones hubo que
releer cinco, dos en cocina y una en cada otra sala. La discrepancia
máxima fue de un período de 320 muestras. Se conservó cada incidencia
en el recuento. No se detectaron paradas ni una anomalía sostenida.

| Sala | Avance de hardware en muestras | Avance de aplicación | Diferencia de ritmo estimada en ppm |
| --- | ---: | ---: | ---: |
| Cocina | 19.199.920 | 19.200.000 | −4,23 |
| Escritorio | 19.199.536 | 19.199.360 | −24,09 |
| Hall | 19.199.920 | 19.199.680 | −4,23 |
| Living | 19.199.536 | 19.199.360 | −24,10 |

La mayor separación estimada por ritmo en 7 s fue 139,10 µs entre
living y hall. Los disparos de las capturas tenían una dispersión de
18,47 ms. La ronda más lenta tomó 1,90 ms. Estos contadores no miden
el retardo interno del DSP, el desfase inicial entre ondas, la referencia
de eco o el tiempo de propagación real de una palabra. No se deduce
sincronía acústica de una deriva pequeña.

### Localidad de CPU de la revisión

[RW13](../../tests-v2/voice_lab/REVIEW_LOCALITY.md) comparó el
trabajador de revisión Large v3 INT8 en CPU con cuatro hilos. Fueron
16 cortes sintéticos, cuatro bloques por condición y 192 llamadas
medidas, sin incluir la carga ni el calentamiento. La restricción se
aplicó sólo al proceso de ensayo con prioridad reducida.

| Afinidad permitida | p50 en ms | p95 en ms | Límites incumplidos por bloque |
| --- | ---: | ---: | --- |
| Libre | 4.074 | 4.353 | 0, 0, 0, 0 |
| Cuatro núcleos que comparten L3 | 3.859 | 4.127 | 2, 0, 0, 1 |
| Cuatro núcleos en cuatro L3 | 7.382 | 8.383 | 3, 3, 3, 3 |

Compartir caché mejoró la mediana agrupada. Dos bloques fallaron la
exigencia de mejora y el primero también la de latencia de cola. Se
mantiene libre la afinidad. No extrapolar esas demoras de relectura a
la primera respuesta de Nexa.

| Informe local | SHA-256 |
| --- | --- |
| AC7 | `798d08a9b8bc903a4d509a8ece8a61e339acbf1968a1432e28135a47e156e5f5` |
| AC8 final | `e575af0da9e4fe20e39c73d0e110a984fcfd4e7e4653dbbfd20e13ccb6e74f94` |
| PR8-A | `e668c3b1e5f326399a77bdab8bd2c9044c5dc0ab1d798de67a93577ce29ba708` |
| PR8-B | `d8233a42c83e5c5d86b4daf3bd13b1d72385cc2021d6ab0a04293f2a3cbd0ef0` |
| PR9, versión 3 | `f410a755ff40a6a997ddcc77ed3420a56151087f719dcda3041d81e803d7e1eb` |
| RW13 | `63ac684674715bd02a63c4739fec9158b315bb39b3682695fcffeba9da841a5c` |

### Observación de producción antes de 2.5.50

Una hora por versión, 361 sondeos por versión a intervalos de 10 s.
En ambos recorridos respondieron las dos consultas, con un receptor
conectado, avance de 44.999 o 45.000 cuadros por sala, sin aumentos
de pérdidas de publicación ni de recuperaciones.

| Versión | Detecciones | Publicaciones | Incompletas | Detecciones en escritorio |
| --- | ---: | ---: | ---: | ---: |
| 2.5.48 | 96 | 18 | 1 | 0 |
| 2.5.49 | 10 | 3 | 0 | 0 |

En la ventana cifrada de 2.5.48 se terminó la comparación de 38 entradas.
Se revisaron 18 candidatas a pedido, cinco seguimientos y 15 tramos de
ambiente. Ninguna admisión. Hubo 116 repeticiones de señal terminadas,
113 lecturas y tres descartes de calidad. Para 34 entradas se dispuso de
tres vistas de la señal activa y para 14 también de la del otro canal.
En el original, 17/34 tuvieron una racha de al menos 240 ms de voz fuerte.
Con pico y pasaaltos se llegó a 23/34 en cada uno. Las cinco elecciones
de perfil que cambiaron no ganaron el nombre ni cambiaron la intención.
En el canal original cuatro recortes tenían muestras al límite.
Duplicar digitalmente la amplitud habría llevado a diez recortes a
ese riesgo. Había 348 muestras en los extremos sobre 1.511.680 y se
estimaron 2.997 que excederían el rango al duplicar. No se aumentó el
nivel de los dispositivos.

Se sustituyó la 2.5.48 el 17 de diciembre de 03:03:23 a 03:03:42 UTC.
Se verificaron el paquete, los recursos, la configuración y siete unidades
de la cuenta de ejecución. El control de un minuto durante el cambio
terminó con código 3. Registró tres consultas de audio fallidas, 15 de
Brain y una muestra sin receptor. Desde la posición 22 quedaron 39
sondeos consecutivos a un segundo de intervalo con 475 cuadros más por sala al final.
Los controles cortos posteriores de 13 y 61 sondeos terminaron con
código 4. En escritorio aumentaba el contador de cuadros casi nulos.
Conservar esa señal de alarma aun si el servidor responde.

En el corte de contadores por bloques de 2.5.49, a las 04:04 UTC, se
midieron en escritorio 44.982 cuadros en el piso digital sobre 45.000.
Se evaluaron 1.789 de 1.792 oportunidades de señal baja sostenida y seis
de seis tempranas del canal alternativo. Ninguna dio un tramo de voz
según el criterio del ensayo. En los 18 cuadros tenues fuera del piso,
seis tenían nivel fuerte en el otro canal. En living la situación fue
distinta. De 41.634 cuadros tenues, todos tuvieron un nivel de al menos
0,004 en el otro canal y 1.416 llegaron a 0,012. El contador de voz en
piso no clasifica esa banda tenue.

En la primera hora hubo tres entradas de revisión y 12 repeticiones de
señal. Las tres quedaron sin una comparación textual válida entre los
lectores principales. Los tres recortes tuvieron análisis de niveles y
de voz en los cuatro perfiles. Ningún perfil del activo tuvo detección
de voz. Hubo un positivo en el canal alternativo de living. No se
identificó un apagado con invocación literal ni un destino confirmado.
Los botones de los cuatro equipos estaban libres, sin indicación de
silencio físico y con salida de reconocimiento habilitada en las dos
comprobaciones de los registros GPIO. En la segunda, a las 04:07 UTC,
se confirmó de nuevo el canal 0, firmware 2.0.6 y ganancia de la salida
ASR de 1 en los cuatro. No hay una referencia de los pedidos que pudiera
haber habido durante la hora. No contarla como prueba de sensibilidad.

| Comprobante local | SHA-256 |
| --- | --- |
| Primera hora 2.5.48 | `022fe5b62f2adb5b61f9ce52d33379bec83fd55e223eef2c4c535cc1a9234bf4` |
| Primera hora 2.5.49 | `6e85f79295001987adadffd977489acf6712838cd9703432484107b5ad177772` |
| Inventario de instalación 2.5.49 | `1edd8655247066d3cb3d7107b39097d14df9db4625a00eb079bfc381d4d7f357` |
| Copia de seguridad 2.5.49 | `dcdf678f441799f88fdbe89d1a9cdb11889062441881f31caad9fe7ab4369a63` |

### Integración de 2.5.50

Se verificó `4af7fe0d` con `rc50g2` y `rc50rel2` como `yo` en Linux.
El cambio posterior en el paquete es documental. Las rutas nuevas
también se revisaron de forma independiente con otra familia de modelos
a partir de los cambios de código, sin audios ni lecturas domésticas.

| Verificación de la candidata | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.635 | 47 |
| Nextest de audio con soporte de hardware | 562 | 20 |
| Nextest de Web en modo de prueba | 127 | 0 |
| Laboratorio Rust del servicio de audio | 62 | 6 |
| Simulador Rust de los cuatro micrófonos | 49 | 13 |
| Smoke, laboratorio y migración | 10.517 | 11 |
| Laboratorio Python separado | 10.176 | 11 |
| Trabajador ML sin GPU | 537 | 1 |
| Vitest | 433 | 0 |
| Chromium | 45 | 0 |

Svelte terminó sin errores ni avisos. Hay solapamiento entre suites.
Se ejecutaron aparte las tres pruebas optativas de sesión e integración
y se cotejaron las huellas de 352, 72 y 260 observaciones de seguimiento
en OF5, OF6 y OF7E. En la compilación optimizada final, SB1 dio
1,609 / 1,833 / 1,936 ms en p50 / p95 / p99 y un máximo de 1,970 ms.
Con 100 interrupciones de prueba y 100 controles de eco o límite inferior,
se necesitaron 240 / 320 / 320 ms de señal. El tiempo de la ráfaga
acelerada al comprobante fue de 300 / 628 / 671 µs. No incluye el sonido
real en los parlantes ni los tiempos de propagación en las salas.

En `rc50repair1`, revisión `bb5b19bf`, se simularon de nuevo 18
combinaciones con las lecturas de referencia. Los 7.224 casos dieron
2.283 recibos, 705 admisiones, 345 peticiones POST simuladas y 210
consultas al doble del modelo. La huella de las decisiones coincide
con 2.5.49, `812266e56c484545a75944c608a848cc8737d5d93bf76585317fcb2747a52c1c`.
Entre ambas revisiones de la candidata sólo cambió en los directorios
de ejecución una prueba del árbitro. También se modificaron el
laboratorio y el lector de contadores para diagnóstico. El simulador
no valida la audición de una voz humana por un micrófono instalado.

## Mediciones de la candidata 2.5.51

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Se conserva la
configuración de los XVF3800, los detectores, el modelo de transcripción,
el arbitraje y la autorización de acciones de la instalación. Las mejoras
probadas aquí afectan al diagnóstico y las respuestas sin recibo. No hay
evidencia de una mejora en el reconocimiento de un pedido real de apagado.

### Dónde se pierde el verbo de apagado

En [BA15](../../tests-v2/voice_lab/ADDRESSED_CONTROLS.md) se sintetizaron
dos veces los mismos 1.152 casos. Se compararon las huellas del audio,
los cruces de activación, el recorte entregado, la lectura neutral y la
casa simulada. Los 192 pedidos se distinguen de 384 controles dirigidos a
Nexa y 576 sin invocación directa. Cada frase de pedido aporta 16 ondas.
No son 16 personas. La comparación usa las mismas entradas por brazo,
incluidos los errores y las ondas sin publicación.

| BA15 · una pasada por brazo | Actual | Sonda P12 | Sonda con descarte |
| --- | ---: | ---: | ---: |
| Pedidos publicados de 192 | 90 | 134 | 109 |
| Primeras lecturas exactas de 192 | 40 | 63 | 54 |
| Primer resultado completo de 192 | 36 | 48 | 48 |
| Acciones correctas completas de 160 | 33 | 42 | 42 |
| Consultas correctas completas de 32 | 3 | 6 | 6 |
| Apagado literal publicado de 16 | 9 | 10 | 9 |
| Apagado literal transcrito exacto de 16 | 2 | 2 | 2 |
| Apagado literal con resultado completo de 16 | 3 | 3 | 3 |
| Controles sin invocación publicados de 576 | 48 | 107 | 48 |
| Respuestas audibles a controles de 960 | 38 | 38 | 38 |

Para el apagado literal del brazo actual hubo siete pérdidas antes de la
detección, una primera entrega parcial y cinco frenos por evidencia de
voz. Las últimas cinco incluyen lecturas que conservan el nombre y
sustituyen el verbo, y otras en que falla el nombre. Una transcripción
puede conservar el sentido sin ser exacta. Con la luz encendida y Cosmos
apagado hubo tres transiciones correctas. Las alternativas no mejoran
este resultado. No se convierte otro destinatario en una autorización.

La sonda con descarte recupera doce resultados en el total, pero el
verificador adicional ya intervino en 59 controles sin invocación directa
y 76 controles dirigidos. El descarte evita publicar las 59 primeras
propuestas adicionales. No evita leerlas. Hubo once admisiones entre los
controles y ninguna modificación simulada ni acción duplicada observada.
Se descartan los dos brazos por las comprobaciones internas fuera del
objetivo, aun si el efecto de un control no llega a un dispositivo.

Las dos pasadas de Turbo abarcaron 521 intervalos únicos en ambos
sentidos sin divergencia. Se comprobó por separado el resultado de
2.5.49 y de la compilación candidata de 2.5.50 en cuatro estados iniciales
y tres conductas del doble del modelo. Las cifras de la tabla se mantienen.
Para reproducir la comparación usar [BA15-W](../../tests-v2/voice_lab/ADDRESSED_READS.md)
y `addressed_audit.py` con los inventarios precintados y los recibos del
mismo productor. Sellos SHA-256 abreviados para correlación, en orden
2.5.49 y 2.5.50, de las matrices `242d2f44` y `e652f9b4`, y de las
atribuciones de etapas `56c01297` y `2506fa18`. Usar las huellas
completas del experimento para la comprobación.

### Publicar menos no evita comprobar conversaciones

El contraste anterior responde a una debilidad que apareció en
[BA14](../../tests-v2/voice_lab/LIVE_SCREEN.md). En la captura ordinaria
y en las dos variantes se reprodujo el banco anterior de BA1. Se comprobó
la correspondencia del filtro con la regla literal de la sonda antes de
pasar por la casa. En la siguiente tabla se cuenta el primer acierto
completo. No se aceptan las parciales. Los controles cuentan publicaciones.

| BA14 · conjunto | Actual | Sonda P12 | Sonda con descarte |
| --- | ---: | ---: | ---: |
| Ajuste, 102 pedidos | 38 | 47 | 47 |
| Contraste previo, 120 pedidos | 20 | 30 | 30 |
| Apagado local en ese contraste, 8 pedidos | 3 | 3 | 3 |
| Controles del ajuste, 246 ondas | 11 | 14 | 11 |
| Controles del contraste, 160 ondas | 49 | 61 | 49 |
| Controles adicionales, 576 ondas | 120 | 165 | 120 |

Se conserva el veto por comprobaciones internas en los tres conjuntos.
En los controles del contraste hubo 14 interacciones en cada brazo.
Los 576 adicionales dieron 26 por brazo. No hubo cambios de estado en
los controles. Estos bancos ya se conocían. No se abrió una reserva nueva.

**Aislamiento de las compilaciones.** Se detectó la reutilización de
un artefacto de otro árbol al probar dos revisiones con un directorio
de Cargo compartido. Se invalidó la medición `rc51n1c2`. Se repitió
con destinos independientes y se exigió a [TR1](../../tests-v2/voice_lab/PAIRED_BRAIN.md)
construir en el directorio del árbol que se está midiendo. En
`rc51ba14i1` se comprobaron de nuevo las 25.776 entregas de cada
versión en seis matrices, con ejecutables distintos `ac53068f` y
`5a806ee4`. Los recibos cotejados dieron cero divergencias frente a la
repetición anterior. No comparar únicamente la suma de aciertos.

### Reconocimiento CTC en CPU

[GR5](../../tests-v2/voice_lab/GRANITE_CTC.md) probó Granite Speech 5
470M TurboCTC, revisión `b8e0718e`, sobre los 521 intervalos de BA15.
Se comprobó que cada token elegido fuera realmente el máximo en los
pasos sin relleno. Un ensayo negativo reprodujo una ruta incorrecta que
no se detectaba al comprobar sólo los tokens ya elegidos. Con la
corrección se repitieron ambos órdenes y se cotejaron 44.316 pasos.
Sellos de las campañas `9f139a94` y `1d142e2e`. No hubo divergencias
de texto, estado o tokens entre sentidos.

En los 90 pedidos publicados del brazo ordinario, Turbo dio 40 textos
exactos y un WER de 17,97 %. CTC dio 18 y 28,11 %. En los nueve apagados
literales publicados pasaron de dos a uno los textos exactos. Entre los
controles publicados se perdió «no» tres veces con Turbo y seis con CTC.
Las pérdidas de «cancelá» pasaron de diez a 28. Se descarta el reemplazo.

En la repetición de CTC con cuatro hilos y BF16, p50, p95 y p99 del
sentido directo fueron 108,83 / 132,05 / 140,88 ms. En sentido inverso,
116,31 / 135,99 / 144,53 ms. El pico de memoria del proceso alcanzó
1.893.012 KiB. La lectura de Turbo en GPU FP16 había necesitado
193,36 / 205,95 / 211,66 ms en el contraste de referencia. Son tiempos
de motores sobre recortes y entornos distintos, sin incluir la captura.

### Qué puede afirmarse antes de recibir respuesta de la casa

**N1.** Ante 18 entradas sintéticas con verbo ausente, dividido o
sustituido por un adjetivo o una expresión de pago, el modelo de prueba
podía confirmar el cambio diez veces sin un solo envío de voz a HA.
Con la candidata, en los 18 casos de `rc51n1c5` se evita la propuesta
del modelo. Se permite una aclaración breve sólo bajo las condiciones
de una orden completa dirigida a Nexa, sin completar el supuesto verbo.
Se mantiene el descarte cuando hay conflicto, continuación, prohibición
o riesgo de eco. El contraste positivo exige un recibo confirmado. Una
definición de «pagar la luz» se distinguió de una consulta de costo.
La protección de eco aún puede impedir la respuesta a una pregunta de
definición que contiene el estado literal de la luz.

**N2.** Antes del cambio los ocho intercambios del ensayo aparecían
en el contexto del turno siguiente, incluso ante cierre prematuro o
reproducción no confirmada. En la matriz ampliada quedaron tres de once.
Son cierres normales con reproducción confirmada. El cliente conserva el
texto del cierre válido, rechaza finales por longitud o filtro y detecta
propuestas de herramienta y datos incompatibles con un final. No se
guarda la mitad de un intercambio ni se reintenta una propuesta truncada.
En el contraste hubo cero envíos a HA derivados de voz. Una terminación
normal no garantiza que el contenido de una respuesta sea cierto.

**N3.** En el ensayo inicial `rc52n3b1`, treinta afirmaciones falsas de
cambio llegaron a voz e historial y veinte también al panel. No hubo POST
a la casa. Se retienen afirmaciones de éxito sin recibo antes de dividir
la oración para síntesis. En el camino conversacional se conserva la
respuesta progresiva cuando se puede revisar el contexto. Se limita el
prefijo de envío inmediato a 1.024 bytes y se trata el resto con espera
asíncrona. El límite corta en frontera UTF-8. La protección de texto es
heurística. Puede perder una variante nueva o demorar una oración larga.

Se ampliaron los casos a puertas, alarma, televisor, elipsis, incisos,
abreviaturas, apóstrofos y citas. En `rc52n3c4` se reprodujeron seis
afirmaciones que pasaban y cuatro controles legítimos afectados. Después
de corregir el alcance de los incisos y esperar el cierre de la cita,
`rc52n3c6` contrastó 69 casos adversos y 51 controles entre respuesta
estructurada sin acción, texto simple y conversación. Ninguna de esas
afirmaciones adversas se entregó como confirmación. Se conservaron los
controles. En dos ensayos más, 1.025 bytes benignos llegaron completos en
cuatro partes y un texto de 1.060 bytes con afirmación tardía produjo sólo
el aviso. No se deduce de estas frases la tasa de errores en conversación
libre. Una frase previa que ya salió por el parlante no puede retirarse.

### Comparación por recorte sin abrir el contenido

[AC9 y AC10](../../tests-v2/voice_lab/ACOUSTIC_ONLY.md) usan una vista
privada exclusiva sobre los metadatos vigentes. Cada recorte da un voto,
aunque su duración o volumen sean distintos. Se compara el cociente entre
potencia en voz y fondo de cada canal con las mismas clases. Se registra
si la preferencia se mantiene bajo un error ideal de medio paso de S16.
Se separan falta de datos, clase vacía, energía nula, cercanía al límite y
resultado indeterminado. La máscara del canal activo sesga la medición.
No es una medida física de señal a ruido ni un selector de sala.

Se cuentan aparte las coberturas, actividad y margen de cada perfil.
El lector coteja dos inventarios completos con la misma autorización.
Se reprodujeron siete errores con reaprovechamiento de entregas. Ahora
una entrega repetida incluso entre barridos invalida el contraste. El
cliente no imprime textos, identificadores o resultados por recorte.
No se incorporó audio a los artefactos de pruebas ni se cambió la
retención o la pausa para visitas.

### Señal tenue y comparación de los dos canales de entrada

[HF10](../../tests-v2/voice_lab/SOFT_VOICE.md) añade un denominador
separado para los cuadros tenues del activo. Son cuadros de magnitud
máxima superior a uno y RMS de hasta 0,004 de escala completa. Por cada
25 cuadros consecutivos se intenta evaluar en el otro canal una ventana
disjunta de dos segundos. Contar sólo evaluaciones terminadas dentro del
permiso y conservar las oportunidades sin resultado. No se forma una
nueva cola. Se mantienen los recuentos tempranos y sostenidos de piso.

HF12 compara los dos canales S16 en la entrada, antes del anillo.
Para cada cuadro de 1.280 muestras distingue ceros exactos, magnitud
máxima uno y señal por encima. Cruza ambos pisos y compara el piso del
activo con el contador anterior. Para cada bloque de 320 muestras con
suma S y suma de cuadrados E se usa `320 × E − S²`. Así se separa una
continua fija de una variación sin dividir ni promediar ventanas. Se
cuentan variación positiva y los umbrales de RMS 0,004 y 0,012 después
de retirar la continua. Una variación por sí sola puede ser ruido.

La comparación privada exige el bloque anterior completo. El ensayo por
socket local ejercita los dos canales y la ausencia del agregado en las
otras vistas. En `rc51g4-h12diff`, Rust y Python coincidieron en 37.906
vectores, 37.894 distintos, sin divergencias ni errores de evaluación.
La huella común fue `2ebacf4c99f9430fda25cb7d924b998c09cacbb4f0c9a2aff476273387ceafe2`.
Las pruebas de contadores no validan la sensibilidad acústica del equipo.

En `rc51hf12measure1`, tras doce rondas previas se midieron cien series
alternadas con 768 cuadros por serie en compilaciones de biblioteca
aisladas. Con medición activa y fragmentos de 320 muestras la mediana
pasó de 1.369 a 2.147 ns por cuadro. Con 1.280, de 1.312 a 2.084 ns.
Sin medición activa fueron 237 y 239 ns con 320, y 206 y 203 ns con
1.280. El coste corresponde al medidor. No incluye ALSA, USB o inferencia.

### Observación de producción con 2.5.50

El 17 de diciembre a las 07:42 UTC se habían cotejado 205 bloques
completos de un minuto por sala. En escritorio, 153.699 de 153.750
cuadros del activo estaban en el piso. El otro canal llegó al primer
umbral en 96.212 cuadros de piso. No se detectó la racha de voz exigida
en las 6.120 ventanas sostenidas evaluadas de 6.124 oportunidades ni
en las 19 tempranas evaluadas. En living hubo 137.635 cuadros tenues,
137.556 de ellos con nivel elevado en el otro canal. Esta versión no
evaluaba todavía la voz en la banda tenue. No había pedidos o segmentos
guardados al consultar el inventario. No se conoce cuántas personas
intentaron hablar, si alguna lo hizo, en estos intervalos. No tratar
el piso como prueba de micrófono averiado ni el nivel como prueba de voz.

En la observación continua de 02:03:12 a 08:03:12 UTC se obtuvieron
2.159 respuestas de 2.161 intentos cada diez segundos. Las dos consultas
a Brain que no respondieron coinciden con los cambios a 2.5.49 y 2.5.50
a las 03:03:32 y 04:17:32 UTC. Hubo dos reinicios de contador por sala.
En las lecturas válidas siempre hubo un consumidor conectado, sin señal
vencida y sin pérdidas contabilizadas en el transporte. La edad máxima
observada fue 100 ms en cocina y 80 en las demás. La serie de 2.5.50
desde las 04:17:47 hasta las 08:03:47 dio 1.357 lecturas seguidas sin
reinicios del contador. Las series se superponen. No demuestran que se
hayan oído todos los pedidos entre dos consultas.

### Integración de 2.5.51

Se probó `9a1ed0ce` en Linux como `yo` con `rc51g4` y `rc51rel1`.
La primera campaña duró 61 min 39 s. Las rutas nuevas pasaron revisión
adicional de otra familia de modelos sobre cambios de código. El paso
posterior para incluir este registro sólo modifica documentación.

| Verificación de la candidata | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 1.748 | 47 |
| Nextest de audio con soporte de hardware | 595 | 20 |
| Nextest de Web en modo de prueba | 136 | 0 |
| Laboratorio Rust del servicio de audio | 69 | 7 |
| Simulador Rust de los cuatro micrófonos | 49 | 13 |
| Smoke, laboratorio y migración | 11.538 | 11 |
| Laboratorio Python separado | 11.073 | 11 |
| Trabajador ML sin GPU | 537 | 1 |
| Vitest | 433 | 0 |
| Chromium | 45 | 0 |

Svelte dio cero errores y cero advertencias. Hay superposición entre
conjuntos. Se ejecutaron aparte las tres pruebas optativas de sesión e
integración y se comprobaron las huellas de 352, 72 y 260 seguimientos
en OF5, OF6 y OF7E. En la compilación optimizada, SB1 sobre 112.000
muestras dio 1,760 / 2,032 / 2,170 ms para p50 / p95 / p99 y máximo
2,344 ms. En cien interrupciones y cien controles de eco o umbral, se
necesitaron 240 / 320 / 320 ms de señal. El tiempo desde la ráfaga
acelerada hasta el comprobante fue de 285 / 591 / 629 µs. No incluye
propagación, salida de parlante ni pausa perceptible en una habitación.

**Control cruzado de BA15.** `rc52ba16r1`, ejecutado desde el banco
externo a esta versión en `ab4f2965`, comparó `4af7fe0d` y `9a1ed0ce`
sobre las mismas 342, 521 y 361 entregas de cada brazo. Se cotejaron
29.376 entregas en 72 condiciones, con sello completo verificado
`542742d9fac90ee01fd083e9c79f6dcbf5d5df6be8a9aa89ebffea781eca6664`.
No se observaron cambios de decisión o efecto, resultados perdidos ni
exposiciones nuevas. Se conservaron las once exposiciones anteriores.
Siguen vigentes los vetos de BA15. El doble del modelo tiene salidas
fijas y este contraste no cubre las respuestas libres de N3. Tampoco
se generaron órdenes a dispositivos reales.

## Mediciones de la candidata 2.5.52

Estado propuesto el 17 de diciembre de 2026 UTC sobre `a7811cff`.
Los cambios de captura y de interpretación se ensayan por separado.
Los experimentos de transcripción y de detección no habilitan por sí
solos ningún motor en la casa. En esta sección «entrega» significa que
audio publicó un intervalo, incluso si luego se descartó. Una lectura de
modelo, una orden admitida y un cambio de estado tienen denominadores
diferentes.

### El escritorio con tramas nuevas pero casi sin señal

En los tres intervalos siguientes se leyeron contadores privados y el
estado del XVF3800, sin escribir en el dispositivo. HF13 toma 28 lecturas
en cada ventana de 750 cuadros medidos en ambos canales. Compara sólo
las 27 parejas adyacentes dentro de la ventana. El código de
[contraste](../../tests-v2/voice_lab/xvf_contrast.py) devuelve recuentos.
La coincidencia en una ventana no demuestra que los instantes sean iguales.

| Ensayo y versión | Intervalo UTC | Ventanas | Cuadros en piso del activo | Lecturas con energía positiva | Cambios de ganancia |
| --- | --- | ---: | ---: | ---: | ---: |
| rc52hf13a2, 2.5.50 | 07:14:57–07:25:45 | 10 | 7.500/7.500 | 0/280 | 0/270 |
| rc52hf13b1, 2.5.51 | 08:12:23–08:23:07 | 10 | 7.500/7.500 | 0/280 | 0/270 |
| rc52hf13b4, 2.5.51 | 09:03:15–09:05:39 | 2 | 0/1.500 | 0/56 | 51/54 |

En el segundo intervalo la magnitud máxima en el canal activo era
**una unidad S16** en todos los cuadros. En los 30.000 subbloques de
20 ms hubo variación, aun con ese techo. En el alternativo hubo 16.157
subbloques por encima o en el umbral de 0,004 al retirar la continua,
ninguno en el de 0,012. No hubo discrepancias entre el piso en origen y
el observado por el consumidor. La señal diminuta precedía a la cola.
En el tercero ya no estaba en piso y se observaron cambios de ganancia.
No hay una etiqueta de habla simultánea que permita declarar el canal
averiado o el alternativo inteligible. No se aplicó ganancia ni se
intercambiaron los canales basándose en estos números.

HF14 desglosa el arranque sin alterar el criterio de aceptación. El
arranque estricto falló en los 12 pares consecutivos de sondeos iniciales
de 2.5.50 y los 12 de 2.5.51. En una segunda comprobación de 2.5.51
fallaron los 34. En los tres casos el único motivo fue `near_zero` en
escritorio. Las cuatro entradas tenían tramas recientes. Se conservan
ambos resultados porque aportan información diferente.

### Cuándo queda sin medir el otro canal

[HF15](../../tests-v2/voice_lab/PEER_MIXED.md) reutilizó 112 fuentes
sintéticas. Se probaron tres calendarios de lectura sobre 10.320 ventanas
únicas y 639.840 llamadas al detector. El informe de `rc52hf15r1`
(`0ecf69bfc0e2edb3932fd45a8c923f332e077a17770ba3e0a163b104be10b743`)
mide coincidencias del VAD con la marca de voz del generador.

| Calendario | Marcas íntegras de petición con coincidencia / 27.776 | De apagado / 13.888 | Pérdidas en parciales | Nuevas coincidencias en controles / 560 |
| --- | ---: | ---: | ---: | ---: |
| Anterior | 12.396 | 6.189 | Referencia | Referencia |
| Añadir al cambiar de banda | 21.651 | 10.821 | 0 | 0 |
| Sustituir por ventanas conjuntas | 25.591 | 12.796 | 6 | 0 |

La sustitución también demoró 1.305 coincidencias de petición y quedó
descartada. El cambio de banda permitió 9.255 coincidencias adicionales
en peticiones, sin perder las anteriores. Las combinaciones comparten
fuentes. No indican cuántos pedidos de una persona se recuperarían.

[HF16](../../tests-v2/voice_lab/PEER_EDGE.md) sólo añade una oportunidad
con los 25 cuadros anteriores sin usar cuando cambia la banda. El último
cuadro, que demuestra la transición, pertenece a la siguiente racha.
No se guarda más audio. En `rc52hf16measure1`, tras 12 rondas previas,
100 series alternadas de 20.000 cuadros por condición dieron las
siguientes medianas en ns por cuadro. En piso pasaron de 43,94 a 39,19,
en tenue de 44,63 a 43,31 y en alternancia de 45,06 a 53,61. La
estructura ensayada pasó de 448 a 1.896 bytes y la última condición
generó 799 oportunidades frente a cero. Se midió la contabilidad del
prototipo, sin el motor ni la captura física.

### Por qué reiniciar ambos detectores para comparar

[HF18](../../tests-v2/voice_lab/VOICE_PAIRS.md) cruza el VAD continuo
con el VAD del alternativo en una ventana de dos segundos. El primero
trae historia y el segundo parte de cero. Para separar este efecto,
[HF19](../../tests-v2/voice_lab/PEER_CONTEXT.md) comparó la misma señal
en diez condiciones. En `rc52hf19b1`, las dos implementaciones en CPU
coincidieron bit a bit en 46.000 picos por sentido con ONNX Runtime
1.24.3. Informe `2b29f42506f59b6c79818cae1f6b4f3e9544473011b0eda8efa8cfff20901a5e`.

* Sobre 48 ventanas que sólo conservaban el final de voz, cambiar el
  origen 256 muestras redujo los positivos de 11 a 5. En dos de esas
  ventanas no hubo picos en el lector desplazado.
* Al anteponer voz justo antes del inicio, el contexto de 24 cuadros
  elevó los positivos de 0 a 26 entre 40 controles sin habla. En las
  48 ventanas centrales hubo 48 positivos en las diez condiciones.

[HF20](../../tests-v2/voice_lab/PEER_RESET.md) permite repetir el análisis
del activo partiendo también de cero, en las mismas ventanas homogéneas.
La comparación se hace dentro del permiso original con una copia
temporal cifrada de los cuadros ya disponibles. No ocupa otra plaza de
trabajo. La ventana mixta carece del primer cuadro necesario en el
instante de cierre y queda fuera de este segundo contraste.

Se ensayó contención de lectura, renovación, sustitución de fuente y
vencimientos. Antes de separar las referencias por fuente, `rc52hf20r1`
perdió 50 de 400 asignaciones, 28 de 100 cuadros y 19 de 200 operaciones
de cifrado en los cruces provocados. Había además una segunda toma del
cerrojo del medidor al terminar la inferencia. La corrección asigna cada
resultado una única vez a su propia medición y retira la referencia al
cesar la fuente. Se conserva un único trabajo por fuente, sin cola.

En el primer ensayo nativo con cuatro fuentes concurrentes
(`rc52hf20n1`) faltaron 24 y 15 trabajos de 736, respectivamente.
El acceso compartido al directorio de salas seguía en la ruta crítica.
Tras vincular la fuente directamente a la concesión, la repetición
integrada `rc52hf20n4` sobre `869327da` produjo la tabla siguiente.
Se forzó la condición de nivel sólo en el doble de laboratorio para
poder pasar las mismas 184 formas de onda por ambas vías.

| Fuentes | Reinicio del activo | Evaluaciones del alternativo | Positivas | p99 de preparación, µs | p99 del trabajo, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Sin | 184/184 | 59 | 19 | 48,955 |
| 1 | Con | 184/184 | 59 | 196 | 88,916 |
| 4 | Sin | 736/736 | 236 | 33 | 46,629 |
| 4 | Con | 736/736 | 236 | 198 | 84,138 |

Se obtuvo la segunda lectura en todas las ocasiones previstas y no
hubo desacuerdos sobre PCM idéntico. La huella del informe fue
`6a68e1c6f87efe24c72a5aa7be956f23270f31f8fd548fabeb9924787643f350`.
Los tiempos corresponden al diagnóstico en segundo plano. El ensayo
no mide la latencia de una orden ni el procesamiento acústico del XMOS.

HF21 verificó después una condición adicional. Al retener por separado
una actualización de demanda o de estado durante los últimos 240 ms
de una concesión de dos segundos, en ambos casos la comprobación
todavía devolvía válida la concesión vencida (`rc52hf21r1`). Se prueba
ahora su vigencia después de las lecturas que pueden esperar y se
rechaza una demanda que cambie entre ambas comprobaciones. En
`rc52hf21a1` pasaron las dos pruebas y seis repeticiones con los otros
dos límites de la fuente, además de 193 casos de captura y transporte
en cada modalidad. Todos estos vencimientos fueron simulados.

### Cuándo se justifica reabrir la captura

Con tramas idénticas se podía usar una respuesta del DSP mientras el
anillo ya tenía muestras distintas. En `rc52hw17e1`, tres casos de la
[cola durante una consulta](../../crates/nexa-audiod/tests/room_pipeline/watchdog/held_read/queued.rs)
fallaron. Entre ellos había un cambio completo y otro de 320 muestras
pendientes detrás del cuadro 76. Esperar siempre un anillo vacío evitó
esos dos falsos diagnósticos, pero introdujo otra falla. La primera
corrección `5428b1d4` perdió tres veces la recuperación isócrona al
mantener lleno el anillo. La prueba anterior en 2.5.51 había pasado.

En `f8571cf0` se mide lo que falta por consumir en la primera
corroboración. Una vez drenado ese tramo, la
[comprobación](../../crates/nexa-audiod/src/ring.rs) exige que las nuevas
muestras pendientes formen cuadros enteros idénticos, incluso si el
anillo envuelve. No los consume. Se vuelve a comprobar que la captura
sigue al día antes de usar la respuesta. Una actualización parcial, una
diferencia, una discontinuidad, el final del flujo o un turno ocupado no
pueden aportar una prueba afirmativa. El límite de antigüedad de 250 ms
de la respuesta no se renueva al vaciar la cola.

En `rc52hw17h1` pasaron los cuatro casos de
[relleno a presión](../../crates/nexa-audiod/tests/room_pipeline/watchdog/held_read/queued/pressure.rs),
los 20 casos de cadencia, cinco repeticiones del fallo isócrono, cinco
series de 24 y otra de 24 compilada con soporte de hardware. En estas
pruebas la captura y el DSP fueron dobles locales. No se provocó una
desconexión USB en la casa.

### Cuánto aporta acelerar la segunda lectura acústica

[VT1](../../tests-v2/voice_lab/VERIFIER_CPU.md) conserva 129 verificaciones
de SF-W2 y separa cuatro fallos de partida. En las otras 125 entradas, el
p95 del trabajo aislado de Parakeet varió entre 658,0 y 668,6 ms con
un hilo de codificación, 388,5 y 394,7 con dos y 273,6 y 288,5 con
cuatro. Se hicieron dos repeticiones en ambos sentidos (`rc52vt1s1`,
`rc52vt1s2`). No cambió ninguna de las 129 salidas de texto.
La paridad con una lectura anterior no mide la exactitud de la lectura.

[VT2](../../tests-v2/voice_lab/VERIFIER_BURSTS.md) agregó contención.
Hay tres rellenos fuera del denominador de 129 en cada celda. Estas
cifras son los extremos de las dos direcciones. Para la afinidad normal
se incluyen las dos repeticiones. Los trabajos vencidos siguen contando.

| CPU habilitadas en el ensayo | Hilos | Completos de 129 | p95 de espera y trabajo en ms |
| --- | ---: | ---: | ---: |
| Sin fijar | 1 | 87–92 | 1.801,4–1.801,6 |
| Sin fijar | 2 | 129 | 1.348,0–1.392,0 |
| Sin fijar | 4 | 129 | 897,2–929,5 |
| 18–21 | 1 | 89–94 | 1.801,4–1.801,5 |
| 18–21 | 2 | 129 | 1.296,4–1.309,8 |
| 18–21 | 4 | 129 | 792,7–794,3 |
| 18 y 19 | 1 | 89–94 | 1.801,5 |
| 18 y 19 | 2 | 126–129 | 1.300,6–1.571,6 |
| 18 y 19 | 4 | 129 | 1.326,3–1.330,7 |

En `rc52vt2s4` hubo tres vencimientos de trabajo en la pasada directa
con dos hilos. Los números de CPU corresponden al laboratorio. No se
fijaron afinidades ni se reservaron núcleos del servidor para el servicio.

[VT3](../../tests-v2/voice_lab/VERIFIER_ROOMS.md) reprodujo en tiempo real
los 16.399 cuadros de las 129 ondas con tres salas de fondo, en dos
sentidos y con uno, dos y cuatro hilos. Los seis recorridos conservaron
las 129 entregas previstas. La memoria residente máxima por proceso fue
de 2.764.452 a 2.799.104 KiB. En ambos sentidos se observa un límite
impuesto por el arbitraje.

| Hilos | Verificador p95 en ms, ida y vuelta | Entrega p95 en ms, ida y vuelta |
| --- | --- | --- |
| 1 | 648 y 710 | 654,378 y 716,221 |
| 2 | 395 y 416 | 467,909 y 467,947 |
| 4 | 298 y 287 | 468,060 y 468,402 |

Se descartó trasladar la aceleración de forma aislada.
[VT4](../../tests-v2/voice_lab/VERIFIER_CONTACT.md) mostró que sólo
mover el instante de llegada del verificador podía cambiar la sala
ganadora cuando había contacto de voz. Sin contacto también podía
cambiar el número de publicaciones. Esperar el progreso de la otra sala
corrigió la inversión en las escenas de contacto, contacto continuo y
contacto a ambos lados del cierre. Con los fondos sin voz de VT3, en
`rc52vt4cs1` no hubo esperas adicionales, las 129 entregas por sentido
coincidieron y el p95 fue de 467,500 y 468,402 ms. Sin embargo, en los
[casos de borde](../../crates/nexa-audiod/src/runtime/verification_tests/prefix_faults.rs) de VT4-D
una marca aislada o una demora del otro flujo podían hacer perder una
entrega válida. Se conserva el contraste en el laboratorio. La cantidad
de hilos de Parakeet y la espera en vivo permanecen iguales.

Los informes verificados de las pasadas en tiempo real fueron
`4c1d3b63e88c839a516aa41dff8000cb6d7b05663b4aa8e10f396cd663b20b5c`
y `5b006bd2caa036eacb8b01716382e83f516f21beeb25b9de02047e14ac421f9d`. Son ondas
seleccionadas previamente, con controles y pedidos. No estiman sensibilidad
ni el tiempo completo hasta una respuesta.

### Cuando dos salas compiten al cierre

En VT5, mover la llegada de un tercer cuadro de voz un milisegundo a cada
lado del cierre podía dejar una sala declarada inequívoca aunque la otra
ya tuviera dos cuadros consecutivos suficientes para disputar la ventaja.
La [corrección](../../crates/nexa-audiod/src/arbiter.rs) en `b199287b`
sólo puede **retirar** certeza una vez elegido el audio. Se toma el menor
de los dos últimos niveles de voz del competidor sin terminar. Si supera
su nivel sostenido anterior y quitaría la ventaja clara, se marca
`unfinished_lead`. Ello no elige otra sala ni habilita la reserva o una
segunda publicación.

En la [matriz determinista](../../crates/nexa-audiod/src/arbiter/tests/closing_frame/grid.rs)
hubo 1.824 casos indebidamente inequívocos antes de la corrección y cero
después, en 4.560 combinaciones de margen y actividad de voz. Las 2.736
inequívocas esperadas lo siguieron siendo. Otros tres grupos de 456
ejercitaron empates, ambigüedad previa y veto por picos. En total se
ensayaron 5.928 combinaciones en `rc52vt5b1`. El ensayo no acredita
5.928 localizaciones físicas ni estima la distancia a una persona.

### Qué cambia al interpretar la lectura

La [batería de lenguaje](../../crates/nexa-brain/tests/e2e/room_lighting/function_grid/rioplatense.rs)
inyecta texto en el servicio, sin micrófono ni motor de reconocimiento.
Hay un hogar simulado, permisos y comprobantes de estado y de respuesta.
Cuenta como fallo que se admita un pedido sin ejecutar el plan requerido.
También cuenta como fallo inventar su éxito.

| Contraste | Antes | Después | Qué se comprobó |
| --- | ---: | ---: | --- |
| BA17, primeras consultas ajenas o retiradas | 0/4 | 4/4 | No revelar ni abrir seguimiento |
| BA18, pedidos locales directos | 4/13 | 13/13 | Respuesta y plan propios del pedido |
| BA18, negativos emparejados sin efecto | 13/13 | 13/13 | Un comentario no autoriza un cambio |
| BA18-E, controles adicionales sin efecto | 56/74 | 74/74 | Restricciones de evidencia y permisos |
| BA18-S, consultas indirectas | 6/12 | 12/12 | No inventar un estado sin lectura |
| BA19, aclaraciones y desacuerdos | 5/6 | 6/6 | Una aclaración, sin ejecutar |
| BA20, contradicciones y acuerdos de estado | 3/6 | 6/6 | Dispositivo y habitación concordantes |

Estos «antes» corresponden al predecesor de cada corrección. En particular,
los 18 efectos de BA18-E ocurrieron en una candidata intermedia de
laboratorio (`rc52ba18e2`). Se retiró esa extensión. No se observaron en
producción. Los ensayos que confundían acceso al historial con permiso
de ejecución o suponían una sala virtual inexistente se corrigieron antes
de contar (`4e89a149`, `1a062dca`).

- BA17 aplica el veto aun si la pregunta local se resuelve al final.
  Distingue una retractación explícita de una expresión dentro de un
  título. La [serie ampliada](../../crates/nexa-brain/tests/e2e/light_followup/addressed_controls.rs)
  terminó en 16/16 en `rc52ba17t7`. No basta quitar la última palabra y
  ejecutar el resto de lo oído.
- BA18 trata «me podés apagar la luz» como un pedido local bajo condiciones
  de activación y destino. Distingue «encendeme la luz del escritorio ahora»
  del grupo con Cosmos. Las formas nuevas de amarillo y porcentaje tienen
  una [entrada acotada](../../crates/nexa-brain/src/pipeline/split_light.rs)
  para la lectura primaria completa en la sala inequívoca, con una luz,
  capacidad y permiso. No se usan para sortear una segunda lectura, una
  respuesta de seguimiento, una frase cortada o una duda del modelo.
  Se comprobaron también 13 propuestas del modelo y diez combinaciones de
  turno. La serie de 100 pasó en `rc52ba18y1`.
- BA19 recupera una pregunta por la habitación cuando falta el destino
  y las dos órdenes directas se diferencian sólo en una cortesía final.
  No elige habitación. Las [pruebas ampliadas](../../crates/nexa-brain/tests/e2e/room_lighting/voice_disagreement.rs)
  pasaron 12/12, además de ocho de forma, en `rc52ba19v1`.
- BA20 cubre una [consulta de estado](../../crates/nexa-brain/tests/e2e/room_lighting/function_grid/state_disagreement.rs)
  con evidencia secundaria diferente en la ruta ordinaria. Si existe,
  debe conducir al mismo destino y tipo de consulta. Las tres discrepancias
  iniciales podían dar una respuesta engañosa sin cambiar ningún equipo.
  Pasaron 11/11 con las ampliaciones en `rc52ba20a1`.

En las comparaciones sucesivas se conservó la huella original de F51,
incluidos los casos con fallo al encender el grupo. No se midió con estas
pruebas si la voz llegó completa al servicio.

### Cuánto hay que esperar para otra lectura privada

RW14 reproduce una [cola entre cuatro salas](../../crates/nexa-brain/src/pipeline/review/tests/rw3/rw14.rs)
con dos relojes. Una etiqueta ambiental caducaba a los 53,68 s del
ensayo, pero el turno ocioso que empezó a esperar a los 45 s dormía
hasta los 60. En la rotación sintética de cuatro salas y períodos de
15, 15, 15 y 14 s se atendían 0, 8, 0 y 0. Con `1d819e24` se vuelve
a evaluar la cola al caducar la etiqueta. Se obtuvieron 0, 8, 8 y 8.
La primera oportunidad de esa espera pasó a 53,68 s. Se conservaron los
controles de 40 y 57 s, el veto de la voz nueva a los 53 y 55 s y los
límites de reloj (`rc52rw14b1`, siete pruebas). No se amplió la
retención, ni se dio prioridad a la revisión por encima de la voz viva.

### Ver el nombre en distintas fases

[SF-W1](../../tests-v2/voice_lab/WAKE_PHASE.md) desplazó el arranque del
banco acústico manteniendo igual la voz. En dos campañas, con 384 filas
por sentido en cada una y sin diferencias al invertir, el máximo de las
vías cruzó siempre en ocho de 16 apagados literales de MA1, a veces en
cuatro y nunca en otros cuatro. En nueve cambió el momento del primer
cruce, hasta 480 ms. Entre sus 16 controles fonéticos hubo doce cruces
invariantes y cuatro ausencias. Un cruce tampoco demuestra que se dijo
el verbo correcto.

[SF-W2](../../tests-v2/voice_lab/DUAL_PHASE.md) comparó uno y dos bancos
en 640 ondas de MA1, desplazando tres cuadros el adicional. La casa
simulada conservó dos órdenes de recorrido y los estados iniciales y
respuestas del doble. Esta tabla corresponde a `on_off` con el modelo
en silencio. Los pedidos incluyen casos sin entrega.

| Por onda | Ida, uno | Ida, dos | Vuelta, uno | Vuelta, dos |
| --- | ---: | ---: | ---: | ---: |
| Detección de pedido sobre 320 | 184 | 195 | 184 | 195 |
| Publicación de pedido | 182 | 193 | 178 | 193 |
| Primer recorte íntegro | 175 | 186 | 171 | 186 |
| Primera transcripción exacta | 101 | 107 | 97 | 107 |
| Primer acierto con recorte íntegro | 64 | 67 | 62 | 67 |
| El mismo criterio en 16 apagados literales | 4 | 4 | 4 | 4 |
| Publicaciones en 320 controles | 155 | 165 | 155 | 165 |
| Controles con intento de acción | 0 | 0 | 0 | 0 |

Los diez controles publicados de más y la sensibilidad al orden del
brazo simple impiden promover la variante. En los dos brazos hubo 18
controles admitidos y 36 con alguna respuesta audible del doble.
El término audible describe el recibo de la simulación. Sello del
contraste `6528aa90fd525f7e74bbbe917ae20944d84ee9289c719b0c46c21079ad3be76f`.

### Qué pasa antes y después de un cruce tardío

[WE2](../../tests-v2/voice_lab/WAKE_ELASTIC.md) ensayó distancia elástica
con plantillas acústicas y una comparación sin deformación temporal.
Tras calibrar en voces separadas se transfirió a las 1.152 ondas conocidas
de BA15. Se corroboraron las dos pasadas en `rc52we2r1`.

| Vía aislada | Cruces en 192 pedidos | En 16 apagados literales | En 960 controles |
| --- | ---: | ---: | ---: |
| Actual | 94 | 11 | 265 |
| Distancia sin deformación | 31 | 2 | 183 |
| Distancia elástica | 0 | 0 | 0 |

Ninguna aportó el apagado adicional requerido. La elástica se abstuvo
en todo el contraste, de modo que su cero en controles no demuestra una
mejora. No se buscó un corte nuevo sobre estas ondas.

[WE3](../../tests-v2/voice_lab/ONSET_GATE.md) reconstruyó las 17 ondas
sin detección pero con cruce del banco de ritmo. Las 19 propuestas
fallaron la condición acústica al vencer su espera. Dos ondas eran
apagados literales. En una, el cruce ocurrió en el cuadro 44 y el
vencimiento en el 49. La última voz quedaba a seis cuadros. En la otra
fallaban a la vez la espera inicial y el nivel de la cabecera. En otros
cinco de los siete apagados sin detección no hubo cruce que rescatar.

[WE4-W](../../tests-v2/voice_lab/WAKE_QUIET_PROBE.md) exigió además un
inicio conservado, una sola isla y silencio posterior. Sólo calificó el
primer caso de los dos. [WE4-R](../../tests-v2/voice_lab/WAKE_QUIET_READS.md)
releyó el intervalo de los cuadros 25 a 65 con el disparo en 49.
Turbo cometió tres errores de palabra y dos al agregar silencio. Parakeet
reconoció el nombre y cometió un error. En las dos repeticiones los
tres conservaron el objeto y los tres perdieron el verbo. No se cambió
la regla de voz reciente. El resultado es de una onda seleccionada, sin
ejecución de casa. Sello `6ec3dd73ad784dfcbeaf982593f53bfafdd2121d1f7ca34120b550dffdd269c4`.

### Comparación de transcripción sobre la misma primera entrega

Cada fila de la tabla sigue el brazo ordinario de BA15. Son 90 de
192 pedidos, nueve de 16 apagados literales y 252 de 960 controles. El
laboratorio congeló en total 521 intervalos distintos para cubrir también
las vías de diagnóstico. Estos resultados están condicionados a la
publicación. No se deben extrapolar a pedidos que se quedaron sin audio.

| Lectura | Pedidos exactos de 90 | WER en pedidos | Apagados exactos de 9 | Riesgos léxicos en 252 controles | Pérdida de «no» | Pérdida de «cancelá» |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Turbo neutral de referencia | 40 | 17,97 % | 2 | 1 | 3 | 10 |
| Granite Speech 5.0 2B | 31 | 18,89 % | 2 | 2 | 5 | 18 |
| Voxtral Mini 4B Realtime | 37 | 20,28 % | 2 | 1 | 8 | 10 |
| Turbo, decodificador voraz congelado | 37 | 19,82 % | 2 | 1 | 4 | 11 |
| WLA1 | 77 | 5,07 % | 8 | 14 | 2 | 12 |
| WLA2 | 73 | 5,76 % | 8 | 12 | 2 | 25 |
| WLA3 por posición | 40 | 17,97 % | 2 | 1 | 3 | 10 |
| WLA3 con evidencia adicional | 40 | 17,97 % | 2 | 1 | 3 | 10 |

[GB52](../../tests-v2/voice_lab/GRANITE_SEQ.md) recuperó 13 textos
completos y perdió 22. En los apagados literales mejoró el nombre
inicial de tres a cinco, pero intercambió un acierto por una pérdida.
El proceso de CPU con cuatro hilos tardó 1.927 / 2.690 / 3.105 ms a
p50 / p95 / p99 en la ida y 1.900 / 2.743 / 2.961 ms a la vuelta.
Máximo residente de 5.040.752 KiB. Hubo cero diferencias de estado,
texto o tokens entre órdenes. Sello `eb47e44b7a2bd185be8b3995e5ec764faccf4a3ae948d88b71ca89bb72a62af8`.

[VX52](../../tests-v2/voice_lab/VOXTRAL_REALTIME.md) cerró dos pasadas
por los 521 recortes, con 22.158 cuadros únicos en total. Se usó Voxtral
Mini 4B Realtime 2602 con cuatro hilos de CPU en BF16 y 480 ms de
retardo configurado, leyendo cada recorte ya cerrado. En el brazo
ordinario recuperó tres pedidos exactos y perdió seis. En nueve
apagados literales mantuvo los dos aciertos exactos y redujo el WER
de 41,67 % a 30,56 %. En los 252 controles el número de riesgos
léxicos se mantuvo en uno, pero perdió el anterior y creó uno nuevo.
Se perdieron ocho negaciones frente a tres de Turbo. En la pasada
directa, la latencia p50 / p95 / p99 fue 15.732 / 20.373 / 21.692 ms.
En la inversa fue 15.801 / 20.474 / 22.247 ms. Hubo cero divergencias
de estado, texto o tokens entre órdenes y el pico residente medido por
la herramienta externa fue 9.798.584 KiB. Se descarta esta configuración.
No se midió inferencia simultánea al habla ni rendimiento con GPU.
Verificación del lector `729a74e6` en `rc52vxr1`, con sello
`7d782f0727adb9bb0f5ba6c1875a610fad7b33709442d27f2d2f9308c6d22b17`.

[WLA1](../../tests-v2/voice_lab/WHISPER_TRANSFER.md) adapta la atención del
decodificador. [WLA2](../../tests-v2/voice_lab/WHISPER_CONTRAST.md) agrega
un banco de contraste de 2.160 señales emparejadas. Se cotejaron ondas y
texto para evitar repeticiones exactas. Persisten voces y generadores
compartidos. Los dos ajustes mostraron una gran mejora en los pedidos
entregados y un deterioro inaceptable en controles. Un riesgo léxico no
es una autorización ni un intento de actuar.

[WLA3](../../tests-v2/voice_lab/WHISPER_LATERAL.md) exigió mantener el
nombre y el destino, acuerdo entre ajustes y sustitución de una lectura
entera. La variante más exigente también pidió el verbo al decodificador
congelado. Ninguna consiguió la mejora requerida. El sello de puntuación
`1c2a6ffaa21a07f03d03fa5c5b8a0fe3e85926fb6c4c1744542478d632fa9d37` enlaza la comparación emparejada.
No se cargaron adaptadores en el servicio.

### Acierto del verbo sin generar una transcripción

[WIC1](../../tests-v2/voice_lab/WHISPER_INTENT.md) recibió representaciones
de Turbo. La regla estricta exige 0,95 en la salida normalizada del
clasificador. Ese valor no mide una probabilidad calibrada. El ensayo
contó el sentido de la primera entrega aunque estuviera incompleta.
Se separó el riesgo por proponer una acción ante otro pedido o un control.

| Banco | Primeras entregas de conmutación | Sentido correcto con Turbo | Estricto | Acuerdo de ambos | Riesgo en controles con Turbo y estricto |
| --- | ---: | ---: | ---: | ---: | --- |
| KS2 | 39 de 72 | 35 | 28 | 26 | 0 y 3 en 15 |
| LQ1 | 64 de 144 | 23 | 44 | 17 | 10 y 16 en 49 |
| MA1 | 151 de 256 | 84 | 141 | 83 | 13 y 64 en 155 |

En MA1, la regla sin umbral llegó a invertir un apagado local. Incluso
con el umbral, en KS2 se perdieron tres de seis aciertos literales.
Exigir acuerdo tampoco conservó los aciertos existentes. El clasificador
aislado costó 1,30 / 1,85 / 2,53 ms p50 / p95 / p99 en la pasada directa,
sin incluir el codificador. No se incorporó como fuente de intención ni
como veto. Sello `527dff15bbfa67f48f47d1b436c78d7e026a28c68b41dc4e8234765b28c56ad8`.

### Repetición con los últimos cambios de vigencia y lenguaje

En `rc52hf21n1` se repitió el contraste nativo HF20 con la comprobación
de vigencia posterior a la lectura. Con una fuente se conservaron las
184 evaluaciones, 59 positivas. Con cuatro se conservaron las 736, 236
positivas. En ambos casos, con la réplica del activo habilitada, hubo
tantas parejas completas como evaluaciones, sin discrepancias en la
misma señal. El p99 de preparación fue 181 µs en ambas cargas. El
p99 de trabajo con cuatro fuentes pasó de 50,378 a 90,819 ms al
incluir la segunda evaluación. SHA-256 del informe de cuatro filas
`7b4e25c14df9b852e3c59cdb140f6d90e8cdc7e6f3829586d0458d36b970138b`.

En BA22 se enfrentaron las rutas de Brain de `9a1ed0ce` y `7f4d90b8`
con los mismos intervalos y lecturas de BA15. El ejecutor de
`92c051c9` obtuvo en `rc52ba22r1` el sello
`165b1e6666fbc52896a052c3484951ae3d905c96b423b3e327ce061edbd56f44`.
De las 1.152 ondas originales, 521 tenían alguna publicación en al
menos una vía. Las 29.376 presentaciones por revisión en 72 combinaciones
incluyen sentidos inversos, estados, motores conversacionales simulados
y vías de detección. No equivalen a otras tantas voces distintas.

No se encontraron cambios de decisión ni de acciones en esa matriz.
Tampoco hubo exposiciones nuevas. Persistieron once ondas de control
admitidas en algún caso. En la vía ordinaria, con la luz encendida,
Cosmos apagado y el modelo en silencio, hubo 33 planes correctos de 79
entregas de acción. Fueron 23 transiciones y diez estados ya satisfechos.
Se confirmaron tres apagados literales de 16 ondas originales. Entre
los 252 controles entregados hubo once admisiones y 38 respuestas de
la reproducción simulada, sin efectos en la casa. **Esta repetición no
mejoró el apagado literal.** Tampoco volvió a probar el dispositivo USB,
la temporización de la captura ni las lecturas que nunca llegaron a
Brain. La mejora en texto de BA18 no debe extrapolarse a la voz.

### Seis horas de observación de 2.5.51 antes de instalar

Entre las 08:10:17 y las 14:10:17 UTC del 17 de diciembre, los 2.161
sondeos separados por diez segundos mostraron una conexión de órdenes
y un suscriptor. La edad máxima observada de la última trama en hall,
cocina, living y escritorio fue respectivamente 79, 80, 80 y 92 ms.
No se observaron retrocesos del contador de tramas ni incrementos de
`capture_xruns`, `ring_overruns`, `utterances_lagged` o reinicios
del supervisor. El SHA-256 del resumen técnico fue
`7fe57c4db87f0af7b1857373555d718988ef5e50b98a7e0b1619b3d3a2379987`.

Se publicaron 31, 21, 25 y 100 intervalos de orden por sala, en el
mismo orden. Hubo 177 rechazos en Brain, de ellos 105 con el contador
`unverified_wake`. Los 17 descartes adicionales de audio ocurrieron en
escritorio. Seis candidatos provisionales perdieron la prueba de calma,
seis encontraron un cruce de la vía principal, tres verificaciones de
la vía secundaria quedaron sin texto y dos perdieron la prueba de calma
al publicar. Un descarte de candidato no representa necesariamente un
pedido perdido. No se etiquetó ninguno de los 177 como positivo o
negativo a partir de la propia decisión.

En un corte anterior de la misma ventana, a las 14:06 UTC, escritorio
llevaba 259.500 cuadros medidos. De ellos, 62.127 estaban en piso y
172.552 en banda tenue. Coincidía el piso de origen con el de destino.
En ninguno de los 62.127 coincidió también el piso del otro canal.
Se registraron cero marcas de habla en el alternativo en 2.209
evaluaciones de piso sostenido de 2.211 posibles y cero de 159 breves.
En banda tenue fueron seis de 6.274 evaluaciones de 6.280 posibles.
Se desconoce si había un pedido dirigido en esas oportunidades.
El medidor [vence a las seis horas](../../crates/nexa-audiod/src/paired/incomplete/coverage.rs).
A las 14:10 faltaba el bloque nuevo. A las 14:11 se veían de nuevo
750 cuadros en cada sala. Se trata de la rotación de esos contadores
privados. No se mezclaron los dos períodos.

La revisión local comparó cada toma con las variantes que llegaron a
producir resultados. En el corte de las 14:06 había 176 intervalos
de orden. Sobre las parejas con lectura en ambos lados, coincidieron
81 de 113 textos al normalizar el pico, 70 de 114 al aplicar el
pasaaltos de 100 Hz y 21 de 67 al usar el canal alternativo. Entre
77 pares de señales con el otro canal hubo 29 cruces de 0,40 exclusivos
del activo y dos exclusivos del alternativo. Había trabajos pendientes.
No se tomó concordancia como exactitud ni se eligió un canal por
cantidad de cruces. No se conservaron palabras, audios ni identificadores
de las tomas en este informe.

### Interpretar una cancelación de la revisión

A las 14:24 UTC, el acumulado del trabajador de 2.5.51 tenía 188
llamadas de orden terminadas con estado OK. Su tiempo de RPC p50 /
p95 / p99 fue 207 / 342 / 476 ms. En el modo de revisión, Large v3
INT8 en CPU, 807 llamadas terminaron con estado OK en 5.114 / 8.230 /
8.950 ms. Otras 365 se cancelaron y ocho tuvieron respuesta de recurso
agotado. En las pruebas de señal se completaron 1.647 llamadas en
305 / 409 / 478 ms y 27 se cancelaron. Faltó la evaluación acústica por
ocupación en seis de las 1.647 completadas. No confundir el tiempo de
una RPC con la demora desde el habla.

El inventario privado de las 14:25 dio 820 intervalos. Una sola toma
puede tener varios intentos del trabajador. Los resultados terminales
de la comparación fueron 661 válidos, 146 rechazados por calidad y
13 por interrupciones acumuladas. De estos últimos, cuatro eran de orden,
uno de seguimiento y ocho de conversación. Los 146 se descomponen en
108 por la estimación de ausencia de habla, 30 por probabilidad del texto
y ocho por ambas condiciones. No se atribuyó cada reintento a una causa
concreta a partir de ambos acumulados. El control de calidad permanece
vigente. No se tomó una cancelación del trabajador como una orden perdida.

Tras rotar el intervalo de seis horas no se obtuvo otro contraste HF13
completo. Estaba ausente el bloque requerido de al menos una sala al
comenzar o durante las consultas. Se descartaron las series parciales,
sin sustituir un bloque por la lectura anterior.

### Una frase ambigua que el modelo podía dar por cumplida

FP53 aisló dos lecturas sintéticas que FJ1-R encontraba al intentar
apagar el escritorio. En `rc53fp1a` el modelo simulado respondía con
una frase de envío o éxito y sin una acción. Las tres afirmaciones
preparadas para la prueba se reprodujeron en ambas rutas, tanto con
una respuesta estructurada sin acción como con texto libre. La única
operación en el historial era la de preparación de la casa simulada.
Una pregunta previa por la hora dejó abierto otro camino al mismo
problema en `rc53fp2a`. Al suprimir el nombre en el seguimiento,
las dos formas en las cuatro salas sumaron ocho admisiones, ocho
consultas al modelo y ocho afirmaciones sin respaldo en `rc53fp3a`.

En `f42fff3e` el pedido directo que reúne el resto de las condiciones
puede obtener una aclaración local. Se exige evidencia de quietud y
acuerdo entre las lecturas presentes. No se quita la preposición,
no se convierten pagos en apagados ni se propone un sentido de
conmutación. El seguimiento de ese fragmento se rechaza, incluso sin
nombre. Los cuatro conteos de los ocho seguimientos pasaron a cero.
El grupo de [pruebas de la ruta](../../crates/nexa-brain/tests/e2e/room_lighting/off_request/unbacked/desk.rs)
y los controles próximos pasaron en Linux, 103 de integración y cuatro
de biblioteca en `rc53fpg2`. Esta protección se aplica a la entrada.
No evita todas las afirmaciones libres del modelo en otras rutas.

BA23 volvió a enfrentar `9a1ed0ce` con `f42fff3e`, ahora con el
comparador `d386359b` y las mismas 1.152 ondas de BA15. Se comprobó
la identidad de entrada en las 29.376 presentaciones por revisión.
Una sola onda de apagado del escritorio explica los 72 cambios de
decisión. La vía del modelo pasó a una aclaración local en cada
condición. No hubo envíos para esa onda en ninguna de las dos revisiones.

En la condición primaria se conservaron 33 planes correctos de 79
entregas de acción, 23 transiciones y diez estados ya satisfechos.
Se conservaron los tres resultados correctos entre nueve entregas
de apagado literal de luz, con 16 originales. El resultado de los
252 controles publicados permaneció en once admisiones, 38 respuestas
y ningún cambio físico simulado. No se perdieron aciertos ni se
encontraron exposiciones nuevas. Se mantienen los vetos originales
al uso del detector alternativo. BA23 no simula texto libre emitido por
partes. Sello de `rc52ba23r1`
`6cd747d811394b4081bb319556a9f713a3423ead7a7a24366acd91bda48f6ebf`.

### Una notificación pendiente podía consumir un intento de revisión

En RW15 se compararon dos interrupciones reales de una llamada de
prueba con dos ráfagas de avisos sobre el inventario. Una ráfaga podía
cancelar la llamada en curso y dejar un aviso disponible para el
siguiente ciclo. El intento siguiente quedaba cobrado antes de abrir
la llamada. Con dos ráfagas la prueba de CPU registró dos llamadas
y marcó la comparación como interrumpida. En el control con dos avisos
simples hubo tres llamadas y la tercera se completó. Fallaron cinco de
ocho pruebas iniciales en `rc53rw15r1`.

En `5c7d4bf0` se comprueba la notificación bajo el mismo bloqueo antes
de reservar el trabajo. El aviso anterior provoca una nueva evaluación
de la actividad. La voz interrumpe la revisión y vuelve a iniciar su
espera. No se aumentó el presupuesto de reintentos. Pasaron las once
[pruebas de RW15](../../crates/nexa-brain/src/pipeline/review/tests/rw3/rw15.rs)
y las 266 del conjunto ampliado, con 14 omitidas en `rc53rw15g1`.
Estas pruebas con relojes controlados no atribuyen las interrupciones
ya observadas en la casa a esta causa.

### Integración de 2.5.52

Se repitió la campaña de integración completa. `rc52g1` probó
`869327da` y `rc52g2` probó la versión preliminar `7f4d90b8`, con cambios
de vigencia y verificación de estado. La segunda duró 1 h 14 min 40 s.
Estas son sus verificaciones como usuario de desarrollo en Linux.

| Verificación de la candidata | Pasaron | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 2.055 | 48 |
| Nextest de audio con soporte de hardware | 709 | 21 |
| Nextest de Web en modo de prueba | 136 | 0 |
| Laboratorio Rust del servicio de audio | 92 | 14 |
| Simulador Rust de los cuatro micrófonos | 49 | 13 |
| Smoke, laboratorio y migración | 13.999 | 23 |
| Laboratorio Python separado | 13.501 | 23 |
| Trabajador ML sin GPU | 537 | 1 |
| Vitest | 433 | 0 |
| Chromium | 45 | 0 |

Los conjuntos se superponen. Svelte terminó sin errores ni advertencias.
Se ejecutaron también las tres pruebas optativas de integración de sesión,
las 15 de evaluación por voz y los 17 casos de cancelación de apagado.
Se repitieron los contrastes de seguimiento de OF5, OF6 y OF7E con
352, 72 y 260 registros respectivamente y las huellas esperadas.
Hubo revisión adicional por otra familia de modelo sobre parches de código.
La prueba negativa de empaquetado exige rechazar la variante sin soporte
de captura física.

En la compilación optimizada, `rc52rel1` midió 201 aperturas de
ventanas en pareja de 111.360 muestras con p50 / p95 / p99 de 201 / 209 /
216 µs. En SB1 sobre 112.000 muestras, 100 repeticiones dieron 1,612 /
1,648 / 1,727 ms y un máximo de 1,805 ms. En las 100 interrupciones
sintéticas, con 100 controles adicionales de eco y umbral, se necesitaron
240 / 320 / 320 ms de señal y el intervalo desde la ráfaga acelerada
hasta el recibo fue 278 / 617 / 716 µs. Estos tiempos no incluyen el
retardo de propagación, la reacción física del parlante ni la espera
del siguiente pedido.

Las mediciones de activación y lectura por separado dejan abierto el
problema de apagado. El contraste completo por onda se lleva en FJ1-R,
un banco aparte que usa los ejecutables de ensayo derivados de estas
revisiones. En las primeras 80 referencias sintéticas, las dos ramas
detectaron y publicaron 44. En los dos casos hubo 22 textos exactos,
24 admisiones, once transiciones verificadas de 44 acciones y 18
respuestas completas de 80 pedidos. Los seis apagados literales de luz
y los seis apagados de escritorio quedaron sin el resultado esperado.
Dos de las seis pérdidas en escritorio ocurrieron antes de detectar,
una en verificación y tres llegaron al modelo simulado. Esta primera
pasada de FJ1-R (`7df5ac38`, sello
`361ff534eb2f9b89b547a8e6c866e83c22f2fc2a99f46b83ed6ccebabbd7e797`)
tuvo cero diferencias entre versiones en los 17 indicadores por onda.
No hay nuevos aciertos que atribuir a 2.5.52 en ese contraste. El ensayo
no mide escucha real, autoridad interna en el instante del envío ni
efectos físicos.

### Resultado por pedido al volver a medir la cadena completa

FJ2-R contrastó las mismas 80 señales con el código final `f42fff3e`
y el de 2.5.51. Se usaron compilaciones de prueba con instrumentación
equivalente (`fd2013b4` y `66584f34`). Se ejecutaron el frente de audio,
el reconocimiento local y Brain. La onda se inyectó sólo en el escritorio,
con cuatro entradas abiertas y tres en silencio. El reloj de captura
avanzó a ritmo de audio. Casa, modelo conversacional, síntesis y
reproducción fueron dobles. No se probaron micrófonos ni altavoces
físicos. Se conoce este conjunto. No es la reserva ciega.

En `rc53fj2finalf` y `rc53fj2finalr` se reconstruyeron las decisiones a
partir de los mensajes y recibos. Hubo 80 capturas completas, 44 primeras
entregas, todas con cobertura, y **34 ediciones sobre 194 palabras**
en esas 44 lecturas (WER 17,53 %). En las 36 restantes no hubo detección.
Con el mismo criterio de acierto completo de la primera pasada, ambas
versiones dieron 18 de 80. El recorrido inverso de la candidata obtuvo los
mismos resultados por onda. La elegibilidad y el destino de la acción no
se pueden inferir del texto exacto por sí solo.

| Pedido de referencia | Ondas | Detectadas | Resultado completo |
| --- | ---: | ---: | ---: |
| Prendé la luz | 6 | 3 | 3 |
| Apagá la luz | 6 | 4 | 0 |
| Prendé el escritorio | 6 | 4 | 3 |
| Apagá el escritorio | 6 | 4 | 0 |
| Encendé el escritorio | 6 | 4 | 1 |
| Amarillo RGB | 6 | 4 | 3 |
| Cuarenta por ciento | 8 | 2 | 1 |
| Estado de la luz del escritorio | 6 | 2 | 1 |
| Hora | 6 | 3 | 2 |
| Temperatura | 8 | 5 | 3 |
| Preguntar modo del aire | 8 | 6 | 0 |
| Preguntar escena y sala | 8 | 3 | 1 |

En el apagado de luz hubo cuatro rechazos de las cuatro lecturas.
Sólo una conservó el nombre al inicio. Las cuatro sumaron nueve
ediciones sobre 16 palabras. En el de escritorio se reconoció el nombre
en las cuatro y se contaron ocho ediciones en 16 palabras. Una se rechazó
y tres llegaron a la aclaración local en vez de entrar al modelo. Ninguna
lectura primaria fue exacta en esos ocho casos. No se admitió «apagó»
como imperativo ni se convirtió un fragmento en un apagado.

El nuevo comparador de rutas de `9e8fdd2c` detectó tres diferencias
invisibles para los 17 indicadores previos. En cada dirección se redujeron
de cuatro a una las ondas enviadas al modelo. Se conservan las 24
admisiones, las once transiciones verificadas, cero duplicados observados
y cero éxitos inventados por el doble silencioso. Las 15 llamadas de
servicio corresponden a once planes, cuatro de ellos compuestos. No
usar estas 80 referencias positivas para estimar falsos positivos por
hora ni riesgo ante conversaciones. Falta el recorrido de controles.

| Medida de la candidata en ms | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| RPC de transcripción, ida | 44 | 204,14 | 317,12 | 395,52 |
| RPC de transcripción, vuelta | 44 | 200,68 | 211,18 | 226,43 |
| Consulta de cola, ida | 17 | 1.666,41 | 1.728,74 | 1.728,74 |
| Consulta de cola, vuelta | 17 | 1.712,05 | 1.729,62 | 1.729,62 |
| Publicación a recibo de inicio de voz simulada, ida | 24 | 1.531,45 | 2.075,00 | 2.113,50 |
| Publicación a recibo de inicio de voz simulada, vuelta | 24 | 1.556,43 | 2.075,09 | 2.109,33 |

Los conjuntos y los puntos de partida se solapan. No sumar percentiles.
En el sistema de prueba, los máximos residentes informados para el
proceso hijo fueron 2.754.988 y 2.774.484 KiB. Las diferencias de tiempo
no demuestran una mejora de latencia. Se verificaron los sellos de cada
informe y las dos repeticiones del cambio en las tres rutas.

| Comparación | SHA-256 |
| --- | --- |
| 2.5.51 con la candidata, ida | `e1d33b3055e878db600b5d62e1fde3f0cdc85bfdb04ab01c7f98b700051f35aa` |
| 2.5.51 con la candidata, vuelta | `16b75737bc7974c1cd9575f52b7bc9d2bd5ae5d75cb702e09be2fa52d2074825` |
| Dos sentidos de la candidata | `141ca3d0c25b50b431f75d561cd414cbd777cdcd4e30ae881b25bcfa16e746ac` |
| Preliminar con final, ida | `f452af3295e4568ca0cafac4b10dcf81d8b1061eb6d7331e50d3a1214ef656e9` |
| Preliminar con final, vuelta | `eaea3636778eb67dffb88a3c2478ff235ed751e82818132c4531e833eb021db8` |

### Verificación final de la candidata 2.5.52

En la primera repetición el filtro de pruebas todavía esperaba once
después de añadir doce y rechazó el recuento de 23 aprobadas. Se detuvo
la siguiente ejecución por un problema en el comando de validación.
No se dieron por válidas las parciales. Se ejecutó todo de nuevo sobre
`f42fff3e` durante 1 h 8 min 56 s en `rc52g5`. Nextest del espacio de
trabajo pasó a 2.081 correctas y 48 omitidas. Los otros nueve renglones
de la tabla de integración mantuvieron los recuentos, sin errores.
OF5, OF6 y OF7E conservaron los tres sellos previstos.

En `rc52rel2` las 201 aperturas emparejadas dieron 201 / 216 / 272 µs
a p50 / p95 / p99. Las 100 evaluaciones de bandas de SB1 midieron
1,753 / 1,784 / 1,956 ms, con máximo 2,391 ms. Para las 100 interrupciones
sintéticas se conservaron 240 / 320 / 320 ms y se midieron 304 / 519 /
729 µs desde la ráfaga acelerada. La última compilación incluyó soporte
de hardware, se comprobó el enlace con ALSA y la identificación de
captura física. Las pruebas posteriores de nuevos detectores, de otras
respuestas del modelo y de arbitraje con rechazo en dos salas pertenecen
a la investigación siguiente. No se atribuyen a esta versión.

## Mediciones de la candidata 2.5.53

Estado propuesto el 17 de diciembre de 2026 UTC sobre `ea1c8c80`.
Estas pruebas separan el disparo, la publicación de audio, la lectura
de un mandato, la autorización y el resultado de la casa. Una onda puede
tener varios disparos. Un disparo puede concluir sin publicar. Una frase
puede parecer completa en un recorte al que le falta el principio. Los
recuentos de las siguientes secciones no comparten denominador.

### Qué cambió al ocultar el final de la señal

[WE5](../../tests-v2/voice_lab/WAKE_POSTFIX.md) buscó un primer indicio
de actividad precedido por cinco cuadros de baja probabilidad de voz.
En una copia del detector de ritmo se conservaron los 800 ms siguientes
y se reemplazaron hasta 400 ms por aquel fondo. Se conservaron intactos
la primaria y el detector de actividad. Se pudo intervenir en 924 de las
1.152 ondas de BA15. Las dos direcciones de reproducción coincidieron.

| Ondas | N | Con intervención posible | Sólo la copia cruzó | Sólo cruzó la referencia | Antes en la copia | Después en la copia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pedidos | 192 | 147 | 7 | 0 | 7 | 6 |
| Controles | 960 | 777 | 15 | 3 | 15 | 14 |
| De los pedidos, apagar la luz literal | 16 | 14 | 0 | 0 | 1 | 3 |
| De los anteriores, de corrido sin superposición | 8 | 7 | 0 | 0 | 1 | 2 |

Con la unión de detectores los cruces a tiempo de pedidos pasaron de
94 a 101. En los ocho apagados de corrido se conservaron siete en ambos
casos. En 45 controles hubo al menos un cuadro de cruce exclusivo de la
copia, aun en ondas que ya tenían otro cruce. Se descarta. El cambio
puede obedecer a la discontinuidad de la señal. El ensayo no ubica por
sí solo el borde de la palabra Nexa.

[WT6](../../tests-v2/voice_lab/TAIL_ABLATION.md) hizo otra intervención
después de publicar. Entre 224 ondas de BA15 y MA1 hubo 88 primeras
entregas, de las cuales 82 tenían 320 ms de margen después de la voz
anotada y el eco previsto. Se pusieron a cero sólo esas últimas 5.120
muestras. Se mantuvieron el largo y el resto del contenido. La etiqueta
de fin usada para el ensayo no se conoce en vivo.

En las 82 entregas elegibles la lectura inicial de Turbo tuvo en ambos
casos 49 nombres iniciales, 34 verbos literales, 41 textos exactos y WER
de 17,62 %. Cambiaron palabras en nueve y hubo una alerta. En los ocho
apagados elegibles de BA15 hubo dos textos exactos y WER de 34,38 % en
ambos. En los nueve de MA1 quedaron cinco exactos y el WER pasó de
27,78 % a 33,33 %. En la relectura que ya incluye silencio adicional,
los aciertos exactos de los 82 siguieron en 42. El coste inicial p50 /
p95 / p99 fue 190,70 / 204,61 / 212,01 ms con el original y 189,72 /
202,02 / 210,37 ms con la cola anulada. No se habilita esta sustitución.

### Nivel de la señal y estructura del canal alternativo

[RC3](../../tests-v2/voice_lab/REVIEW_PEAK.md) comparó el lector de
revisión en ocho pedidos y ocho controles con y sin ajuste de pico a
24.576 unidades, amplificación máxima de cuatro veces. Dos órdenes de
reproducción y dos niveles por onda, original y atenuado en unos 24 dB.
En ninguno de los cuatro brazos hubo un rechazo de pedido por el primer
control de calidad que recuperar. Siempre hubo siete nombres iniciales
y cinco lecturas exactas. WER de 16,28 % al nivel original y 13,95 %
al tenue, igual con y sin ajuste dentro de cada nivel. Cambió un texto
de pedido tenue en ambos recorridos. No hay evidencia de que se recupere
la voz que no entregó el micrófono. La atenuación digital no representa
el comportamiento de un arreglo real a mayor distancia.

[HF22](../../tests-v2/voice_lab/PEER_STRUCTURE.md) intentó comprobar si
una estructura temporal de 20 ms en el otro canal podía revelar más
habla que Silero reiniciado. Las 328 ventanas sintéticas se verificaron
en ambos órdenes. La regla encontró 21 de 48 principales, todas también
detectadas por Silero. Perdió dos de los doce pedidos, dos de las doce
menciones, once de las doce señales sin el nombre y las doce conversaciones.
No hubo marcas en las familias de control sin voz. Se descarta por la
pérdida y por ausencia de detecciones adicionales. Silero tampoco sirve
como referencia de intención.

### Adaptación de la lectura sobre el mismo intervalo

[WLA4](../../tests-v2/voice_lab/WHISPER_RESIDUAL.md) descontó del
adaptador el cambio que inducía al recibir silencio. Se midieron las
primeras entregas del brazo ordinario de BA15. Un texto exacto incluye
todas las palabras esperadas. El riesgo léxico es un indicador de texto.
Cada columna de riesgo se cuenta por separado en los controles.

| Lector | Exactos y WER de 90 pedidos | Exactos y WER de 9 apagados literales | Riesgo léxico / 252 controles | Perdió «no» | Perdió «cancelá» |
| --- | ---: | ---: | ---: | ---: | ---: |
| Referencia | 37 · 19,82 % | 2 · 41,67 % | 1 | 4 | 11 |
| Con veto | 40 · 17,97 % | 2 · 41,67 % | 1 | 3 | 10 |
| Residual | 56 · 12,90 % | 0 · 52,78 % | 4 | 11 | 48 |
| WLA2 | 73 · 5,76 % | 8 · 2,78 % | 12 | 2 | 25 |

El WER global de los pedidos habría favorecido WLA2. También aumentó el
riesgo en los controles y se alcanzó el límite de tokens en el ensayo.
Se descartan los cambios. Los nueve apagados son el subconjunto publicado
de dieciséis. El resto de las ondas no aparece en esos WER.

| Resultado sintético | SHA-256 del informe verificado |
| --- | --- |
| WE5 | `e48ea4fa85acbbea3b7f19b0271395a157761e0d3059db4a91b4d5fa061aa297` |
| WT6 | `6d97bd752977a5b1f136eba5e159d1acd3eee4d2980b2e9b2e2c418bd59a8c8e` |
| RC3 | `799eea0b3fafbc77b71e0e2e4a2fc5093cfca01aa29c8709aff4597a852a2f51` |
| HF22 | `007a510d088729267f506b69fb442923b130bc5c441a1bc2cc10909b385c2b05` |
| WLA4 | `2b57579dc20de1869fdfd88b8ac4992e05f76c09fe7749a77f79e758347d2c36` |

### Por qué una coincidencia adicional queda en la revisión privada

En [los resultados de transferencia](../../tests-v2/voice_lab/WAKE_TRANSFER_RESULTS.md)
quedaron la procedencia de las entradas y los recibos de WN1 a WN13.
La comparación de 2.740 señales, incluidas las que no cerraron, descartó
el codificador congelado de Turbo, la votación con los lectores anteriores
y la detección de sucesos en secuencia. En 270 mandatos de interruptor el
primero acertó el sentido con cobertura completa en 147. También propuso
un sentido en 93 señales ajenas al grupo. La regla que pidió coincidencia
de dos detectores y una masa de frase de 0,1 quedó sin exposiciones a
costa de conservar sólo 31 aciertos. Todos estos resultados son sintéticos.

Con el intervalo que realmente recibió el lector ordinario de BA15 y
exigiendo además el objeto, el texto histórico tuvo 13 aciertos completos
en 64 mandatos literales. El comparador por caracteres con masa al menos
0,1 ganó ocho y perdió tres. En dieciséis apagados de luz pasó de dos a
tres. Exigir además el acuerdo de dos adaptadores y los vetos de contexto
conservó dos y siguió perdiendo otros mandatos. Los dos recorridos de
WN13 coincidieron. No se eligió un sustituto de la lectura en vivo.

[WN10](../../tests-v2/voice_lab/PRIVATE_LITERAL.md) permite comparar esas
cuatro fórmulas con las lecturas de una misma toma durante la revisión
autorizada. Comprueba primero el tamaño y la identidad de los pesos en
el búfer entregado a ONNX Runtime. No usa Internet. Un resultado cifrado
incluye sólo la fórmula y la banda. No llega a la interpretación,
a la lista de posibles omisiones ni al carril de órdenes.

En [la carga inicial](../../tests-v2/voice_lab/PRIVATE_LITERAL_START.md)
el proceso H completó las dos primeras series, pero al comenzar por el
intervalo más largo, de 6.560 ms, el lector frío ocupó 1.816,05 ms y la
repetición llegó a 2.008 ms. Se perdió la medición adicional. Se descarta
aumentar ese plazo. En [WN10-J](../../tests-v2/voice_lab/PRIVATE_LITERAL_PREPARE.md)
la primera solicitud elegible puede preparar los pesos sin audio antes de
la lectura. Requiere al menos 12,7 segundos restantes del plazo de 18 y
reserva 1,6 para preparar, 9 para decodificar, 2 para repetir y 0,1 de
margen. Dentro de los dos segundos el comparador dispone de 900 ms.
Una operación nativa que continúa tras el plazo ocupa la ranura hasta
terminar y se desecha su resultado.

Se compararon dos procesos a través de un socket local del laboratorio,
con y sin el lector opcional. Se usaron las mismas 28 ventanas y una
repetición. Ninguna ejecución usó audio de la casa. La preparación se
mide una vez por proceso. En la cuarta serie se invirtió el orden de
los procesos con la ventana más larga al inicio.

| Serie de rc53wn10j2 | Pares coincidentes | Preparación ms | Lector p50 / p95 / p99 ms | Repetición con lector p99 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 29 / 29 | 967,81 | 321,33 / 744,59 / 762,93 | 1.185 |
| 2 | 29 / 29 | 903,61 | 348,82 / 772,07 / 822,95 | 1.248 |
| 3 | 29 / 29 | 914,37 | 338,37 / 787,47 / 795,47 | 1.222 |
| 4 | 29 / 29 | 957,03 | 344,34 / 801,51 / 820,53 | 1.249 |

Los cuatro informes verificados de la comparación son
`422b38cf17540bbfd4c1158c465b79eef26f1a8e4772ccf63eefc4b87b82173a`,
`0d0d8855f733c2c740e63e9f29e173326d4aefa0ebccaf44873b68dc7687c82b`,
`83a0c49ed5f3a95c55ef0050ea0c57170d92c5f8be37ce32ba586a51c3ed249c`,
`419ab0e02cc5f643bb708af5418dbd76d4023fec23ebdcceaef11b7d5648a400`.
Es una prueba de paridad y tiempo dentro de ese protocolo. Una solicitud
con menos margen, una interrupción u otra carga puede perder el dato.

### Qué sala queda en pie si dos se retiran

Las pruebas del árbitro inyectan cuadros con reloj de adquisición y de
entrega separados. Un retiro de la publicación no borra el hecho de que
otra sala oyó voz sobre el mismo tramo. Se ensayaron retrasos, empates,
reemplazos, cambios de generación y cortes justo en el límite temporal.
Una sala ambigua no autoriza por sí sola una luz local.

| Prueba que reprodujo el defecto | Pasaron antes | Resultado incorrecto aislado |
| --- | ---: | --- |
| AR17 | 0 / 1 | Una voz débil ascendía por el orden del rechazo |
| AR18 | 2 / 3 | Una tercera sala eludía el veto de la primera |
| AR19 | 3 / 4 | El rechazo tardío de una pareja bloqueaba una captura medida después |
| AR20 | 2 / 3 | El reemplazo de la reserva perdía la ventaja de la voz retirada |
| AR24 | 2 / 5 | La pérdida de la reserva dejaba un origen aparentemente único |
| AR25 | 0 / 3 | El prefijo ya adquirido perdía la evidencia en el cuadro del borde |

AR24 repitió dos veces el fallo. En las dos familias con 54 órdenes
posibles y dos niveles de fondo hubo 66 atribuciones claras incorrectas
sobre 216. El cambio de `566c3967` conserva las voces de la pareja
perdida sólo hasta el vencimiento original. Exige solapamiento directo,
sin encadenar voces de salas que no se solaparon. No vuelve a publicar
el audio retirado. Las 144 pruebas del grupo del árbitro pasaron dos
veces en `rc53ar25g1`. Los controles incluyen una frase independiente,
otra generación, una ventaja clara y el último cuadro en común.

En AR21 y AR22 se hizo subir el fondo de una sala mientras el percentil
20 de diez segundos aún conservaba el denominador bajo. Las dieciséis
atribuciones de ese escenario favorecieron la sala equivocada. Al exigir
que incluso el menor de los últimos 32 niveles de reposo alcance el doble
de la potencia de referencia antes de limitar la ventaja, las dieciséis
pasaron a ambiguas. Se conservaron dieciséis elecciones claras con ventaja
estable y ocho salas únicas. El ajuste afecta sólo el orden entre salas.
Los 32 niveles se cuentan por observación y pueden no ser consecutivos en
tiempo de pared. La detección y el audio entregado conservan su escala.

AR23 mostró el límite de usar sólo el nivel. A iguales medidas del fondo
y energía total, la señal que realmente sobresale puede cambiar de sala.
En el contraste simétrico de dieciséis casos, una preferencia por nivel
aportó ocho ganancias y ocho pérdidas. Conservar la ambigüedad evita
atribuir esa certeza al micrófono. Falta una referencia de proximidad
independiente para medir acierto en la casa.

### Qué se conserva de un pedido y de una página de revisión

[PX2](../../tests-v2/voice_lab/PREFIX_TRACE.md) distingue al comienzo
del disparo continuidad, cláusula previa y cola disputada. PX3 permite
comprobar por separado el origen de la publicación que sí llegó a Brain
en la vista acústica privada. Los disparos que perdieron el arbitraje
carecen de esa segunda observación. Un alta inicial limpia tampoco
certifica que el pedido empezó dentro del recorte.

En RW16 la reanudación de variantes después de llenar una página podía
elegir una toma fuera de la página y dejar pendiente otra que seguía
visible. Se reprodujeron dos fallos de tres escenarios. El cambio de
`60e2db22` omite las tomas que ya no caben al elegir las variantes.
Pasaron los seis casos dirigidos, dos de extremo a extremo y 271 del
grupo de revisión en `rc53rw16g1`. El permiso, caducidad, cifrado y
límite de capacidad se mantienen.

HF23 separó los pares en silencio de los huecos por renovación del
permiso. HF24 comprobó un límite adicional en las tomas incompletas.
Al llegar exactamente al tope de duración a mitad de un cuadro, en 50 de
50 casos sintéticos faltó la comparación de canales de ese cierre. El
último bloque de 640 muestras no es un cuadro de 1.280. En esta versión
la comparación ausente no debe interpretarse como silencio.

### Cuando se pidió una luz y cuando se pidió el escritorio

BA21 comprobó el caso «Nexa, apagá, por favor, la luz» con voz primaria.
En la primera ejecución de 15 casos hubo seis fallos. El cambio de
`0630e1e0` admite una cortesía intercalada entre un imperativo y un
objeto completo. Verifica por separado el verbo, el objeto y el lugar.
Conserva la entrada original en los controles de dirección, conflicto
y final de la orden. No aplica esta transformación a la salida del
modelo. En `rc52ba21a2` pasaron 2 pruebas de análisis, 9 de cortesía,
41 de variantes, 334 del grupo rápido y 356 de iluminación. Los grupos
se superponen.

BA22 y BA23 volvieron a ejecutar dos estados previos del intérprete de
2.5.52 frente a BA16. En cada repetición, 72 condiciones de 408 entradas
produjeron 29.376 pares con la casa simulada. Se contaron 521 ondas
distintas publicadas entre 1.152, incluidas las condiciones de los otros
brazos. No contar los pares como órdenes independientes.

| Informe | Ondas con cambio de decisión | Ondas con cambio de envío | SHA-256 |
| --- | ---: | ---: | --- |
| BA22 | 0 | 0 | `165b1e6666fbc52896a052c3484951ae3d905c96b423b3e327ce061edbd56f44` |
| BA23 | 1 | 0 | `6cd747d811394b4081bb319556a9f713a3423ead7a7a24366acd91bda48f6ebf` |

En las 72 apariciones de esa onda se evitó llamar al modelo y se llegó
a la aclaración `weak_named_fragment`. En ambos lados del contraste de
BA23 se mantuvieron once exposiciones según el criterio del banco.
No hubo nuevas exposiciones ni pérdida de resultados. La prueba no
cubrió conversación libre ni dispositivos reales. Esta comparación
reconstruye la referencia anterior a los cambios de sala que siguen.

| Ensayo en la casa simulada | Reproducción | Comprobación después del cambio |
| --- | --- | --- |
| BA24, misma luz predeterminada en más de una sala | 2 de 6 pasaron dos veces | 6 de 6 dos veces |
| BA25, alias y plan con otra sala implícita | 8 de 13 pasaron dos veces | 15 de 15 dos veces |
| BA26, grupo sin Cosmos y preguntas con lugar expreso | 19 de 23 pasaron dos veces | 37 de 37 dos veces |
| BA27, dos destinos nombrados con la misma lámpara | 15 de 17 en integración | 17 de 17 y 22 controles específicos |
| BA29, seguimiento de escritorio sin plan | 2 expectativas antiguas incompatibles con el grupo | 3 de 3 dos veces |

En BA25 uno de los cinco fallos iniciales era una expectativa de prueba
incorrecta. La orden abreviada con alias ya se rechazaba. Los otros
cuatro casos sí demostraron desvíos. Las correcciones comprueban también
las salas implícitas y el destino físico. BA27 encontró una regresión de
la primera restricción. Si se piden expresamente dos salas que comparten
la misma luz predeterminada, se comprueban ambos destinos, los permisos
y la misma operación antes de consolidarla. Se comprueban de nuevo al
enviar. Una tercera sala implícita o dos operaciones incompatibles no
heredan esa comprobación.

En BA26, «¿me apagás la luz del escritorio?» puede conservar la sala
nombrada cuando es la del origen y concuerda con la lectura directa.
«Apagá el escritorio» exige el plan completo, incluso en seguimiento.
Si falta el vínculo con Cosmos, el permiso de la lámpara no basta. En
BA29 se sustituyeron dos expectativas que presuponían ese permiso y
se verificó por separado que una orden de lámpara explícita conserva
su semántica. Se comprobó que el pedido rechazado no se guarda como
conversación. El ajuste de BA29 es exclusivamente de pruebas.

### Qué puede afirmar una respuesta hablada

Los cambios `07149ff9` y `4cc18591` comprueban afirmaciones de envío
o finalización de una operación doméstica sin recibo, incluso cuando
la operación y su resultado se dividen entre frases consecutivas.
Los controles incluyen intenciones, citas, negaciones y referencias a
otros ámbitos. Es una protección acotada del habla generada. No prueba
que toda paráfrasis posible quede cubierta.

AI7, AI8 y AI9 repitieron tres veces sus grupos de 9, 14 y 9 casos en
Linux. Separan la denegación por política, el audio de interrupción, el
veto de inicio incompleto y el seguimiento. AI10 hizo proponer ambas
polaridades de una acción tras cinco entradas con negación, retractación
o alternativas. Se exige la negativa en los recibos, el historial y la
respuesta hablada. Los controles positivos preservan la diferencia
entre un apagado directo y una propuesta del modelo. Son dobles
instrumentados de la casa y del altavoz.

### Observación de 2.5.52 entre el 17 y el 19 de diciembre

La versión instalada al medir era `ea1c8c80`. En el intervalo de
18:22:06 UTC del día 17 a 22:14:00 UTC del 19 había cuatro XVF3800 y siete
unidades de Nexa activas al cierre. No se observó un reinicio automático
en sus contadores. El sondeo local tuvo una discontinuidad. No atribuir
51 h 51 min 54 s de disponibilidad continua a una foto del final.

Se contaron 3.744 resoluciones del enrutador en los registros disponibles.
Hubo 2.481 en escritorio, 621 en hall, 371 en cocina y 271 en living.
**Ninguna quedó admitida**. El primer motivo fue la falta de verificación
del nombre en 2.219, el inicio recortado en 1.345, la activación secundaria
sin verificar en 111 y la recuperación sin verificar en 69. Una coincidencia
entre lectores tampoco garantiza admisión. Hubo 14. Estos eventos incluyen
falsos disparos y carecen de un inventario de órdenes reales. No permiten
medir detección, tasa de ejecución o falsos positivos por hora.

| Clase de RPC de voz | Completas | Canceladas registradas | p50 / p95 / p99 completas en ms |
| --- | ---: | ---: | ---: |
| Comando | 3.744 | 0 | 204 / 319 / 414 |
| Ambiente | 15.313 | 360 | 212 / 348 / 494 |
| Comparación en CPU | 9.553 | 2.575 | 4.355 / 6.006 / 6.957 |
| Variante de señal | 22.003 | 227 | 289 / 370 / 410 |

También se registraron ocho respuestas por falta de recursos en la
comparación. Una llamada completa puede tener una sonda auxiliar ocupada
o producir texto incorrecto. Las llamadas son operaciones, no muestras
distintas. Durante el corte siguiente de la revisión privada había
4.816 variantes pendientes de 7.455 en 2.923 filas. Se observaron
pendientes de más de seis horas. La ventana de 24 h es un máximo.
El límite de capacidad puede expulsar antes una muestra todavía pendiente.
No copiar las conversaciones o los clips para conservar un banco mayor.

### Resultado completo de 2.5.53 en la casa simulada

Se repitió FJ2-R con `b52c9eaf`. El comparador rechazó primero el binario
desconocido. Se verificaron el origen y el SHA-256 de la compilación de
laboratorio y se agregó el par exacto a la lista en `231455fe`. Se mantuvo
el rechazo del resto. Los recorridos `rc53fj253f1` y `rc53fj253r1` usaron
las mismas 80 ondas positivas y el mismo criterio de primera entrega
que en 2.5.52. Se conserva la proyección por pedido de la tabla anterior.

- En ambos sentidos quedaron 36 sin detección y 44 con publicación y
  cobertura completas. En esas 44 hubo 30 inicios con el nombre,
  22 lecturas exactas y 34 ediciones sobre 194 palabras, WER 17,53 %.
- Hubo 20 denegaciones, cinco fragmentos, una derivación al modelo y
  18 resultados completos. Se observaron once planes con efecto. No hubo
  duplicados ni confirmaciones falsas en este grupo de positivos.
- Para apagar la luz y apagar el escritorio se publicaron cuatro de
  seis por fórmula. En cada fórmula hubo cero primeras lecturas exactas
  y cero resultados completos. Las frases escritas de la sección anterior
  no bastan para probar el reconocimiento de voz.
- Coincidieron los indicadores por onda y las rutas de las dos versiones
  en ambos sentidos. Las RPC de reconocimiento dieron 194,89 / 366,63 /
  405,02 ms en la ida y 204,40 / 386,14 / 398,24 ms en la vuelta.
  Los máximos residentes del hijo fueron 2.755.320 y 2.759.212 KiB.
  No se atribuye una mejora de tiempo entre campañas.

| Comparación FJ2-R | SHA-256 de la comparación reconstruida |
| --- | --- |
| De 2.5.52 a 2.5.53, ida | `1f5ceb2fad4df043b16bb1c7e49471a0191138dca33a68cf165f57921a507580` |
| De 2.5.52 a 2.5.53, vuelta | `cb70da399c869c5499b6060dd65cacd7496b0c7d13a7eb2a2a125d234a608c8c` |
| Ambos sentidos de 2.5.53 | `f490dda0a1cf3018fbe4a750f77c3f023d0703c547b6b5f8c42e58945c2cc410` |

### Integración de la candidata 2.5.53

En Linux como `yo` sobre `b52c9eaf`, las ejecuciones completas
`rc53g7` y `rc53g8` terminaron el 17 de diciembre UTC. Los conjuntos
se solapan. No sumar sus recuentos. El sellado adicional del comparador
y esta documentación se hicieron después. No cambian el ejecutable.

| Conjunto | Correctas | Omitidas |
| --- | ---: | ---: |
| Nextest del espacio de trabajo | 2.397 | 49 |
| Nextest con hardware | 767 | 21 |
| Nextest de web | 144 | 0 |
| Pruebas generales de Python | 17.418 | 47 |
| Laboratorio de voz | 16.880 | 47 |
| Trabajador de inferencia | 723 | 1 |
| Vitest | 450 | 0 |
| Chromium | 45 | 0 |
| Casos optativos | 3 | 0 |

El análisis estático de Svelte terminó sin avisos ni errores. En
`rc53rel1` se comprobó el enlace de ALSA y el identificador de hardware.
Las 201 aperturas emparejadas dieron 201 / 211 / 346 µs a p50 / p95 / p99.
Cien mediciones de bandas dieron 1,760 / 2,018 / 2,271 ms. En cien
interrupciones simuladas se necesitaron 240 / 320 / 320 ms de audio.
La ráfaga acelerada tardó 291 / 575 / 617 µs hasta el recibo.
Son dos relojes distintos. Falta medir la respuesta acústica real.

Se conserva la candidata para comparación y ensayo de reversión.
Se difiere la promoción a la casa. No se ganó un solo acierto completo
en FJ2-R y la revisión ya acumula trabajo antes de añadir otro lector.

## Límites estadísticos

Una frase repetida a diferentes distancias no representa varias personas
independientes. Las proporciones, intervalos de Wilson y comparaciones por pares
son descriptivas. La simulación no mide la sala, la ejecución física, el
sonido del parlante ni la tasa doméstica de falsos positivos. Si se usaron
fallos de un conjunto para tomar decisiones, ese conjunto ya no es una
validación ciega de la nueva versión. Hacen falta otras voces, otras frases
y pedidos reales identificados de forma independiente del propio detector.
