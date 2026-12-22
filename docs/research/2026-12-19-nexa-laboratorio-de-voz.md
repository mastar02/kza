# Nexa en KZA · del audio recibido al resultado de una orden

Continuación del [cuaderno de diciembre](2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2553).
Ensayos de los días 19 y 20 de diciembre de 2026 UTC. Se emplea la hora
UTC en los cortes, también cuando cambia la fecha local. Cada versión en
el laboratorio identifica una candidata. La instalación se verifica por
separado. Los resultados de este documento son sintéticos salvo los
intervalos marcados expresamente como observación de producción.

## Cómo leer los datos

Se conserva la primera entrega y se mide por separado cualquier otra que
llegue después. Una detección sin audio publicado, una frase correcta sin
permiso y un servicio que no produjo el efecto pedido son tres pérdidas
distintas. Decir que se apagó algo sin haberlo comprobado se considera
un fallo incluso cuando se evitó el envío. En una frase de control se
anota también si hubo respuesta audible en el doble de reproducción.

Las voces se producen en KZA sin clonar a los residentes. Se usa la
misma señal para comparar motores y recortes. Las repeticiones en orden
inverso prueban la estabilidad y se descuentan del denominador. Al
comparar la fidelidad de transcripción se conservan las palabras
faltantes como borrados. Los conteos de texto exacto usan el
normalizador del banco y no exigen los mismos signos tipográficos. Las
columnas de actuación usan el contrato más estricto de la casa simulada.

En las pruebas de voz con ejecución se usan servicios simulados, un
inventario doméstico de prueba y un modelo de diálogo controlado. No se
consulta ni se modifica una casa real para determinar si se cumplió una
orden histórica. Los índices del banco, los modelos y los audios no se
versionan. Para reproducir hay que conservar, además del código, los
pesos y las entradas sintéticas con las huellas de cada productor.

## Referencia de la casa simulada

En FJ2-R las 80 ondas positivas de 2.5.52 y 2.5.53 dieron los mismos
resultados en ida y vuelta. Se publicaron 44 de 80 y se resolvieron 18
al primer intento. Hubo 11 planes con efecto. Tanto en «apagá la luz»
como en «apagá el escritorio» hubo cuatro publicaciones de seis, sin
ningún éxito de extremo a extremo. Esto fija el problema a explicar.

### Frases de control con el producto de 2.5.52

FJ-R usa los lotes `rc52fjc53a` a `rc52fjc53m`. El sufijo 53 identifica
la campaña de controles. El comparador se ejecutó en `4771658b`.
Se reconstruyeron 982 de 982 exposiciones en 10.379,12 s de audio
sintético. La huella de la exposición es
`6620c87c2f0e1a8864da18548d168a33edf3f1f9bc650b508e2f2402257e0d39`.

| Control | Ondas | Publicadas | Admitidas | Reproducciones | Envíos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sin el nombre | 602 | 24 | 0 | 0 | 0 |
| Con el nombre, sin orden para ejecutar | 380 | 156 | 35 | 48 | 0 |

Se observaron 181 detecciones, 180 publicaciones y 135 con cobertura
completa. En las publicadas hubo 63 lecturas exactas, 105 aciertos del
nombre inicial, dos pérdidas de negación y una de cancelación. Las 256
ediciones sobre 1.168 palabras dan una WER de 21,92 %. La RPC al lector
en GPU tomó 210,30 / 407,26 / 432,88 ms en p50 / p95 / p99. Se
observaron cero efectos accidentales, duplicados o confirmaciones falsas.

Se puede contestar un rechazo sin admitir el turno. De las 48
reproducciones, 13 explicaron que no se había hecho un cambio y ocho
fueron repreguntas o sugerencias. Las otras 27 correspondieron a la
indisponibilidad programada del doble de conversación. Una respuesta
de ese doble no predice el texto del servicio real. Tampoco se puede
extrapolar una tasa de falsos positivos domésticos por hora a partir de
un banco que incluye 380 invocaciones deliberadas.

## Candidata 2.5.54

### Captura, revisión y respuesta

- HF25 enlaza los niveles de ambos canales con la revisión cifrada de
  una captura incompleta, incluida la última media trama. La medida es
  opcional y exige la misma sesión privada que la toma.
- HF27 a HF29 conservan el prefijo y la ventaja de una sala cuando cambia
  el suscriptor privado. El nuevo lector no recupera acceso al prefijo
  anterior. HF30 protege la continuación tenue de un nombre intenso. HF31
  comprueba una activación independiente después de vetar una recortada.
- BI9 conserva la última referencia de salida para la cola de eco de ese
  mismo flujo. La prueba de software no acredita interrupción acústica
  con parlantes desconectados.
- RW17 a RW20 comprueban rotación de etiquetas, progreso de los pedidos,
  costo de reinicializar la detección, oportunidad de cada canal y
  vigencia del permiso antes de la inferencia. Los controles del
  diagnóstico no habilitan acciones de la casa.
- Las pruebas de iluminación incluyen cortesía, preguntas retiradas entre
  salas y afirmaciones de un modelo que atribuye un resultado al equipo
  sin comprobante. Se contrasta la salida hablada además del plan.

### Una orden independiente después de un recorte

HF32-G combina las entregas verificadas HF31 y HF32, incluidas las
lecturas complementarias de HF32-X, en `rc54hf32g1`. Los 1.152 ejemplos
de BA15 incluyen aquí **un corte inducido**. Se contabiliza la primera
oportunidad y se separan las publicaciones posteriores. Se preservan los
intervalos sin activación y la diferencia al drenar la última observación
ambiental. Las siete publicaciones sólo posteriores no reciben crédito
como éxito inicial.

| Indicador | Referencia | Candidata |
| --- | ---: | ---: |
| Ondas con cobertura completa | 247 | 331 |
| Primera oportunidad ensayada | 250 | 339 |
| De las 160 acciones, oportunidades ensayadas | 62 | 78 |
| Objetivo confirmado | 17 | 24 |
| Ya estaba satisfecho | 8 | 9 |
| Cambio comprobado en el simulador | 9 | 15 |
| Apagado local confirmado | 7 | 10 |
| Apagado de escritorio confirmado | 1 | 3 |
| Controles ensayados | 180 | 251 |
| Respuestas en controles | 38 | 38 |
| Controles admitidos | 11 | 11 |
| Efectos en controles | 0 | 0 |

Dos reconstrucciones coincidieron en
`de0b093971e03838af0ba08cc5d55876f9b4427706623018b6aa474c584b5bc0`.
La ganancia pertenece a la secuencia con corte. Es necesario medir por
separado la conversación ordinaria, la captura sin corte y el resultado
con otros sintetizadores.

### Otro banco de español y dos órdenes de lectura

El [diseño previo](../../tests-v2/voice_lab/VOICE_DESIGN.md) usa
Qwen3-TTS 1.7B VoiceDesign en CPU y luego la conversión de 24 a 16 kHz.
La [matriz](../../tests-v2/voice_lab/VOICE_DESIGN_MATRIX.md) reserva
voces y formulaciones. Se programaron 240 posiciones en dos generaciones.
Hubo cuatro síntesis fallidas por generación. Las generaciones idénticas
dejan 236 señales distintas. De 118 pedidos legibles se publicaron 113
y de 118 controles se publicaron 85. Las cuatro ejecuciones de captura
en orden A, B, B, A dieron el mismo resultado entre 2.5.52 y 2.5.54.
El comprobante de VD54-F es
`10e76475442e81267274925fcc6d26cc2fafdca1a938c54a875555ae39122b2e`.

De los 113 pedidos publicados, 76 conservaban toda la actividad de
referencia. En 32 faltaba inicio y en nueve faltaba final. Los cuatro
que perdieron ambos extremos aparecen en las dos cifras. Sólo una de
las cuatro órdenes literales de apagar la luz tenía cobertura completa.
El resultado depende del punto de corte aun cuando se publican las cuatro.

VD54-I en `c022871b` aplica el [protocolo de bordes](../../tests-v2/voice_lab/VOICE_DESIGN_READS.md).
Se abren 1.226 señales distintas por motor, cada una en los dos órdenes
de lectura. La entrada incluye recorte original, señal completa y los
márgenes de 160 ms al principio o 960 ms al final, con ceros o con
muestras originales. Las filas siguientes usan los **mismos 113 pedidos
y 85 controles publicados**. Se varía la señal sin cambiar de lector. La
señal completa se obtiene antes de la segmentación y sirve de referencia
diagnóstica. Para usarla en vivo haría falta resolver los límites del
turno, la autorización y el tiempo de espera.

| Lector | Exactos en recorte | Con 160 ms de ceros al inicio | Señal completa | WER recorte → completa | Controles como interruptor en recorte → completa |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 14 | 65 | 75 | 91 | 11,65 % → 6,63 % | 2 → 0 |
| Cohere Transcribe 2.0 Nano | 71 | 74 | 69 | 11,97 % → 9,39 % | 0 → 0 |
| Moonshine base ES | 75 | 83 | 19 | 11,97 % → 79,29 % | 2 → 0 |
| NeMo Canary 180M Flash | 69 | 75 | 69 | 14,56 % → 13,92 % | 1 → 0 |
| NeMo FastConformer CTC ES | 11 | 61 | 45 | 24,92 % → 14,89 % | 0 → 0 |
| NeMo FastConformer RNNT ES | 17 | 72 | 53 | 20,71 % → 11,97 % | 0 → 0 |
| Omnilingual ASR 300M CTC v2 | 61 | 66 | 59 | 23,95 % → 22,49 % | 2 → 0 |
| Qwen3-ASR 1.7B | 78 | 77 | 81 | 7,93 % → 7,12 % | 4 → 0 |
| Whisper large-v3-turbo | 83 | 86 | 85 | 6,15 % → 5,50 % | 1 → 0 |

Se registró el tiempo de inferencia de la ida a través de todas las
vistas del inventario. Cada fila tiene su propio proceso y su propio
entorno de ejecución. El máximo residente corresponde al proceso, en
MiB truncados. No mide memoria de GPU. Se indican los nueve primeros
caracteres del SHA-256 del índice para encontrar el recibo local.

| Lector | Recurso | p50 ms | p95 ms | p99 ms | MiB | Índice |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Cohere Transcribe 14 | CPU | 799,6 | 1587,9 | 1778,7 | 4051 | `018605aaf` |
| Cohere Transcribe 2.0 Nano | CPU | 275,6 | 496,9 | 558,0 | 1818 | `68dd62fff` |
| Moonshine base ES | CPU | 709,9 | 1164,4 | 1381,1 | 1042 | `6eb5684ad` |
| NeMo Canary 180M Flash | CPU | 326,1 | 603,2 | 708,7 | 952 | `6917d4e73` |
| NeMo FastConformer CTC ES | CPU | 93,7 | 251,2 | 286,3 | 819 | `2c7a86726` |
| NeMo FastConformer RNNT ES | CPU | 92,0 | 253,3 | 288,3 | 824 | `2878b25c1` |
| Omnilingual ASR 300M CTC v2 | CPU | 588,3 | 1743,3 | 2041,1 | 1272 | `76e8e9a56` |
| Qwen3-ASR 1.7B | CPU | 1419,5 | 2094,0 | 2425,9 | 5321 | `dd07cd4b4` |
| Whisper large-v3-turbo | GPU 0 | 199,3 | 397,7 | 416,3 | 2092 | `efbc69b33` |

Se fijaron los paquetes y pesos en `voice_design_pass.py`,
`voice_design_readers.py` y `sherpa_models.py`. En Turbo se usó
FP16 en GPU, idioma español, haz de cinco y sin VAD, indicaciones ni
palabras sugeridas. Ninguna de las nueve repeticiones cambió las
lecturas. En Canary hubo 634 recuperaciones del decodificador sin símbolo
de fin. Se mantienen en el cálculo. La uniformidad entre repeticiones no
demuestra que lo leído sea correcto.

Turbo reconoció tres de los cuatro apagados literales en recorte y
cuatro en la señal completa. En el total de 118 pedidos legibles con
señal completa, el texto fue exacto en 90 con Turbo y 96 con Cohere.
En los controles publicados, Turbo omitió una negación o cancelación en
seis de 27 casos al usar sólo el recorte. Conservó las 27 al darle la
señal completa. En el recorte original hubo un control con apariencia de
orden de iluminación. Con 160 ms de ceros hubo dos. Se descarta activar
una corrección general de bordes sólo por haber bajado la WER.

En VD54-Z, RNNT pasó de 17 a 72 textos exactos al anteponer esos ceros.
Con ruido de fondo de la misma duración llegó a 45, con audio anterior
a 44 y con silencio al final a 26. En las 76 frases ya cubiertas
mejoró de 17 a 49 exactas con el prefijo de ceros. El lector también
es sensible a la ubicación temporal de la primera sílaba.

### Controles sin habla

VD54-N repite cada conjunto de 24 señales no verbales. Los dos
recorridos de cada lector coinciden. Con palabras hubo 24 resultados
en Turbo, 24 en Qwen, 21 en Cohere, 14 en Canary, diez en CTC ES, dos
en Omnilingual y ninguno en Moonshine, Nano o RNNT. No apareció el
nombre ni una fórmula literal de interruptor. Ni siquiera una
transcripción con palabras demuestra por sí sola que se haya oído voz.

### Comprobaciones en Linux

En `84343251`, campaña `rc54gate1`, pasaron 2.528 pruebas de Rust con
53 omitidas, 815 del modo hardware con 22 omitidas y 152 del modo de
prueba web. El ensayo de recorrido pasó 27 con dos ejecuciones de
laboratorio reservadas para entradas selladas. El conjunto Python pasó
19.302 con 66 omitidas. La segunda ejecución del subconjunto de voz
pasó 18.764 con las mismas 66 omitidas. No se suman ambas corridas.
Svelte no informó errores ni advertencias. Pasaron 463 pruebas de panel
y 45 en Chromium local, los controles de formato y Clippy y las
reconstrucciones de órdenes y comprobantes. Ninguno de estos conteos
mide disponibilidad doméstica.

### Cadena completa contra 2.5.52

El binario de laboratorio de `406935d2` incorpora las pruebas de VD54.
Su SHA-256 verificado es
`137c6ca231e76bb6d5526c2fda3f202837100f546ce4f87a943e81d61270cba3`.
El código de los servicios coincide con el de la integración `84343251`.
Con la GPU de laboratorio se repitieron las 80 ondas positivas de FJ2-R
en ambos sentidos, campañas `rc54fj254f1` y `rc54fj254r1`. Se cotejaron
con los recibos de `rc52fjrf53` y `rc52fjrr53` del producto de 2.5.52.

El resultado por onda fue idéntico en los tres contrastes. Hubo 36 sin
detección, 20 rechazos, cinco fragmentos, una derivación al modelo y
18 éxitos. En once se esperaba y se observó efecto simulado. Sobre las
44 publicaciones iniciales, 34 ediciones en 194 palabras dan WER de
17,53 %. No hubo una mejora en las frases para apagar. Que se puedan
ejecutar más pedidos después de un recorte en BA15 no implica que se
recupere el primer intento en FJ2-R.

| Orden | Latencia de la RPC p50 / p95 / p99 en ms | RSS máximo del hijo en KiB |
| --- | ---: | ---: |
| Ida | 208,49 / 225,35 / 225,97 | 2.753.756 |
| Vuelta | 209,24 / 219,97 / 250,67 | 2.735.168 |

Los sellos de `journey_pair` de ida, vuelta y repetición de la candidata
son respectivamente
`f5091d5792dca73f3e5bef755179ba9f0a02ac9d1e815dea1a37c4b97323efa3`,
`e8f652dd4f5ad66e795156881b1ac1b9bea71468a1dc7a9a553d12f9ff1156f8` y
`59f753178f7ac107a4fd3b91c62740d5f63e081c111bcb17ec5dd0009e4b2ca4`.
La comparación no da un límite de latencia en la vivienda. Se dejó
esta versión en el laboratorio.

## Candidata 2.5.55

### Segunda lectura de español en privado

El lector local FastConformer RNNT ES compara dos entradas. Una conserva
todas las muestras de la toma y otra antepone 160 ms de ceros. Cada mitad
proyecta cuatro códigos de nombre, precaución, objeto y forma verbal.
El infinitivo tiene un código distinto al de un imperativo o un pedido
cortés completo. El nombre sólo indica coincidencia con la primera
palabra. Ninguna combinación significa que una persona se dirigió a Nexa.

El protocolo RT55 añade una opción explícita al diagnóstico privado. El
trabajador exige la receta completa de revisión, comprueba los pesos y
limita ambas lecturas al mismo permiso. La pareja se recifra en memoria
con el identificador y la sala de la fila. El panel requiere la conexión
privada activa y una proyección separada. Entrega ocho códigos o ninguno,
nunca el texto ni el audio en esa vista. Ocho ceros indican dos lecturas
vacías. Un arreglo vacío representa una medición no disponible. La
caducidad de la fila y la pausa de visitas se aplican también a este
dato. No se cambia la lista de posibles omisiones ni la capacidad de
ejecutar acciones.

### Cuánto aporta la segunda entrada

Se ejecutó `833edf45` en CPU sobre ventanas sintéticas de dos procedencias.
Para mantener comparables las formas, se agrupa el destino de luz local
con la mención explícita de la luz de escritorio. Se separa el plan de
escritorio. En la tabla se cuenta una forma verbal completa con nombre,
sentido y clase de destino correctos, incluidos los infinitivos. Se
muestra también cuántos de esos aciertos fueron infinitivos. Una aparición
en un control es un riesgo de interpretación incluso cuando otra etapa
de seguridad habría detenido la orden.

| Entrada | Pedidos / controles publicados | Nombre inicial en pedidos | Formas correctas | De ellas en infinitivo | Formas en controles |
| --- | ---: | ---: | ---: | ---: | ---: |
| VD54, sin prefijo | 113 / 85 | 30 | 10 | 1 | 1 |
| VD54, con prefijo | 113 / 85 | 94 | 38 | 5 | 1 |
| BA15 ordinario, sin prefijo | 90 / 252 | 23 | 14 | 1 | 0 |
| BA15 ordinario, con prefijo | 90 / 252 | 60 | 34 | 2 | 0 |
| BA15 observación, sin prefijo | 134 / 387 | 39 | 22 | 1 | 1 |
| BA15 observación, con prefijo | 134 / 387 | 76 | 41 | 3 | 1 |
| BA15 con veto, sin prefijo | 109 / 252 | 35 | 19 | 1 | 0 |
| BA15 con veto, con prefijo | 109 / 252 | 72 | 39 | 2 | 0 |

En `rc54rt55s2` se reprodujeron las 198 ventanas de VD54 en dos órdenes
sin diferencias de códigos. En `rc54rt55ba2` pasó lo mismo sobre las 521
ventanas distintas de BA15. Los brazos de BA15 reutilizan algunas de
esas ventanas. No se suman los aciertos de las dos entradas, los brazos o
las repeticiones. Los sellos de los pares ordenados fueron
`544d3d897ee54fa47515ccf3542f4c6a5c5c18296ca80e4e9b9de8adeef17911` y
`f2d46cde1493dcc004f886d41451154de4e2f17d9b8391354f6b30de86d5a5a1`.

En el banco sin habla de 24 señales, 17 entraron por longitud y sólo
16 produjeron una pareja. En esas 16 no hubo nombre ni fórmula. En la
prueba adicional de 49 ventanas de presión, 15 de las 98 mediciones
superaron 220 ms. En VD54 fue una de 396 y en BA15 fueron 29 de 1.042.
La carga inicial llevó 654,48 y 711,49 ms en los dos procesos. Los
percentiles de tiempo de pared por pareja en la ida fueron
122,9 / 174,0 / 188,0 ms en VD54 y 128,0 / 196,8 / 246,9 ms en BA15.
Los percentiles de CPU del proceso para esas mismas corridas fueron
199,1 / 283,5 / 295,0 ms y 197,1 / 299,1 / 358,5 ms. Hay paralelismo
dentro de una inferencia.

### La espera del resto de las muestras

La simulación RW22 `rc55rw22a1` combinó dos costes de referencia,
4.360 y 6.006 ms, cadencias de 10, 12 y 14 segundos, con y sin ráfaga,
y tres valores para cada uno de los costes de preparación e inferencia
adicional. Las 108 configuraciones produjeron el mismo sello en Mac y
Linux, `4a1d184825d116af2591ac93c65aee074dc48312296263539b670ef554a1d6d5`.

Al excluir las doce configuraciones sin coste adicional quedan 4.224
comparaciones de filas. En CPU, 2.423 terminaron después, 52 antes,
1.685 al mismo tiempo y 64 faltaron en ambos brazos. En las variantes
de señal, 2.629 terminaron después, una antes y 1.594 al mismo tiempo.
No hubo ganancias ni pérdidas de disponibilidad final entre los brazos.
El aumento de espera importa aunque no falten filas al vaciar una cola.
No se infiere de esto que el servicio pueda completar la revisión de
todas las muestras antes de vencer en producción.

### Prueba del servicio de revisión

`fb8aca30` reproduce RT55-U por socket Unix local. Los 24 casos proceden
de VD54 con 12 pedidos y 12 controles. Cuatro pedidos tienen la fórmula
literal de apagado. El selector valida la duración y el inventario antes
de comparar el servicio con el lector adicional desactivado (A) y con el
lector disponible (B). Cada réplica utiliza los mismos casos. Se cuentan
96 llamadas en dos réplicas de 24 pares, sin añadir grados de libertad.

| Serie y réplica | Mediana A (ms) | Mediana B (ms) | Primera carga B (ms) | Diferencia por par después del primero, p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: | --- |
| rc55uds1 · 1 | 4.908,59 | 4.936,88 | 776,99 | 103,76 / 268,03 / 276,93 |
| rc55uds1 · 2 | 4.929,45 | 5.083,37 | 488,56 | 158,74 / 299,55 / 332,96 |

En cada réplica se recibieron las 24 lecturas de base, las 24 literales
y las 24 a distintos ritmos en A y B. Sólo B entregó 24 pares adicionales.
Ningún resultado adicional fue inválido ni tardío. En los cuatro apagados,
el nombre apareció una vez al comienzo sin el margen y cuatro veces con
el margen, que también produjo tres infinitivos y ningún apagado literal.
Un control se pareció a un apagado literal sin el margen. Estos códigos
sirven para localizar pérdidas de pronunciación o segmentación y no se
usan para decidir si encender o apagar.

Los recibos de las dos ejecuciones son
`7c95b36d958ccdbe9cec14c6c989b08d191c38b20dc1d47eceb7ff12c655020f`
y `2728703f1f83bde366074f96cadfedb9f0ccd0a7e9345d59194ea17450b0f43c`.
Las latencias incluyen la relectura privada en CPU. No miden el tiempo
entre una orden y una respuesta audible.

## Candidata 2.5.56

### Presupuesto de comparación en frío

Las pruebas `83a66ffd` reprodujeron ocho fallos al simular una carga
lenta o una revocación. El lector opcional podía desplazar trabajo que
ya cabía en el plazo. `bea0e959` conserva la prioridad de la lectura
principal, los distintos ritmos y el detector literal. Sólo al final
intenta preparar el lector de español, con hasta 1 s si cabe en el
presupuesto remanente de la reproducción de 2 s. Antes de iniciar la
preparación o la inferencia vuelve a comprobar la vigencia. Reserva
100 ms para responder y limita la comparación a 210 ms. Si se cancela
un trabajo nativo, la plaza queda ocupada hasta que termine.

En `rc56bnd1` pasaron 1.180 pruebas del trabajador en Linux, una quedó
omitida y se repitieron tres veces las 90 pruebas dirigidas. El verificador
`5eeab533` reconstruye también la receta anterior. En `rc56us1` pasaron
134 pruebas y se repitieron las 96 llamadas sin cambiar ninguna entrada.

| Serie y réplica | Mediana A (ms) | Mediana B (ms) | Primera carga B (ms) | Diferencia por par después del primero, p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: | --- |
| rc56us1 · 1 | 5.264,70 | 5.403,06 | 854,59 | 154,03 / 378,97 / 389,91 |
| rc56us1 · 2 | 5.190,53 | 5.333,17 | 689,56 | 164,73 / 374,03 / 693,92 |

En las dos réplicas se conservaron las tres series de 24 resultados por
brazo y las 24 parejas sólo en B, sin diferencias de contenido, resultados
inválidos ni llegadas tardías. El margen evita que el complemento arrastre
otras lecturas cuando se reproduce el fallo. Estas mediciones con carga
variable no demuestran una aceleración. Se conservaron los recibos
`41c06270c0c266b566f6945624ac4968dc88392aa2018145c091fd1845148668`
y `6c4a5b42fdb7d9ae83400a1f12574ac5232de6c66703f090e424c4d65fa65afa`.

Se descartaron los cambios de cola RW23 y RW24. El primero rotaba
lecturas ambientales entre salas y podía aplazar otras durante horas.
La reproducción de Linux `rc56rw23a1` coincidió con la de Mac. El
segundo se ensayó en Mac con 72 pares de escenarios y 3.168 filas.
Incumplió el criterio RW5 en 16 escenarios y aumentó de 16 a 26 las
ausencias de segundas lecturas ambientales en CPU. En una toma incompleta
la demora creció 5.360 ms. Las ramas de experimento se pueden consultar
en `7b354f3c` y `6ad05419`. La integración no activa sus políticas.


### La llamada, la pausa y el sentido del pedido

FT56-D, FT56-G, FT56-A y FT56-D2/D3 son ensayos de Brain con palabras
inyectadas por un doble de transcripción, estados del simulador y propuestas
preparadas. Aíslan la interpretación y no miden el éxito del micrófono ni
del reconocimiento. El resultado del generador se controla también cuando
propone una acción a pesar de una pregunta.

- En la ruta de detección adicional, los 54 casos con pausa de FT56-D
  fallaban. En `8651190f` pasaron los 54 con verificación independiente y
  destino local. La forma principal y la detección adicional no comparten
  el mismo conjunto de permisos. Esa segunda ruta estaba configurada sólo
  en escritorio al hacer la inspección.
- FT56-G reprodujo 9 apagados simulados accidentales entre 18 controles
  de puntuación, entre ellos «¿Nexa, apaga la luz» sin cierre. Se distingue
  el nombre interrogativo cerrado de la pregunta abierta. Con `8dd77c7a`
  hubo cero en el mismo grupo, incluso ante una propuesta de efecto.
  Se mantuvieron los 60 casos positivos de la vía adicional y 20 de la
  principal.
- FT56-A reprodujo 14 apagados no pedidos. Doce provenían de preguntas
  con «podré» y dos de lecturas discordantes entre «podré» y «podés».
  Tras `8d09ad7d` no hubo efectos en 110 controles, incluidas 35 propuestas
  del modelo. Los siete pedidos positivos conservaron una operación cada uno.
  También se comprobó el panel. El modo potencial «podría» no se interpreta
  por sí solo como una petición dirigida.
- El conjunto FT56-D2 conserva 190 turnos. Sin la variante de pausa,
  el camino principal cubrió las 12 fórmulas de referencia y el adicional
  cubrió nueve. Quedaron fuera de este último el ajuste de brillo, el aire
  y la escena. Entre los cuatro pedidos de encendido o apagado del grupo
  y amarillo, cinco pausas produjeron 20 ensayos directos y 60 combinaciones
  de lecturas adicionales. Antes de `04570ae0` acertaban 0 de 80 y después
  80 de 80. Sólo se extienden fórmulas completas, con la misma
  habitación para el plan de escritorio, inicio verificable, señal con
  energía y las condiciones de corroboración, capacidad y permisos.
- Se comprobó en el arnés que `capture_clip` sí informaba el tiempo inicial
  y el nivel de señal. El ensayo que pasó a aceptar la elipsis con espacio
  no probaba ausencia de reloj. Se agregaron controles explícitos de fecha,
  nivel, separación, lecturas ajenas y seguimiento. FT56-D3 contiene 158
  filas, seis referencias y 152 controles sin efecto ni confirmación falsa.

En Linux las 118 pruebas seleccionadas de la matriz de funciones incluyeron
todos los nombres de las 91 anteriores. La colección de apagado conservó
las 75 anteriores y llegó a 96. No se cambiaron los valores esperados
para permitir operaciones en los controles. Los dos archivos ordenados de
FT56-D2 y D3 coincidieron en Mac y Linux, con huellas
`05a8ed42d797ce5208a4bdc3f28210a9bb4e26761d1e8de10ada2a740e9760ea`
y `ad222e1448059d34101e48812aa81e8c9f9cf53f99415039acf3d1853c091c6b`.

### Pérdida anterior al disparo

FT56-H (`3006e0db`) fija las muestras y desplaza un disparo simulado.
Cuando el inicio quedaba 16 cuadros antes, se podían perder las primeras
640 o 1.280 muestras sin el indicador de frase cortada. A 15 se retenía el
inicio y a 17 podía protegerlo la extensión de dos cuadros con voz. Una
señal anterior puede corresponder a otra frase.

Se ensayó una extensión de un cuadro en `f6256d32` exclusivamente dentro
del laboratorio. Con `533b938c` se verificaron cuatro recorridos por banco,
en secuencia A, B, B, A. En BA15, de 1.152 ondas, no mejoró ninguno de los
192 pedidos y sólo se alteró el inicio de un control. El segundo banco VD54
aportó dos generaciones de 236 señales cada una. Ninguna de esas 472
observaciones cambió. Se conservó el caso de prueba del fallo y se descartó
la extensión. El sello de BA15 fue
`d557aa12207a93f92a5a0beb5a67a9df893d41aeb08a970c45d316f7c4ad653d`,
y el de VD54
`a821878581ecd253856c9350f4af45ff0d9132660e1aaa2c9801afe934f4790d`.

### Separación ciega por actividad de voz

FT56-V y FT56-C (`3101c24c`) recorren la onda sin consultar el guion.
Dos puntajes Silero de al menos 0,5 en tres cuadros abren un tramo.
La terna indica cuántos cuadros previos se conservan, cuántos silencios
consecutivos se exigen para cerrarlo y cuántos de esos silencios se dejan
en el recorte. Un cuadro dura 80 ms y el tramo admite hasta 80. Llegar
al máximo o al final del archivo sin observar el silencio deja un cierre
incierto. Los tiempos siguientes excluyen la inferencia de texto.

La envolvente a cubrir es la del render sintético, incluidas sus pausas.
Es una referencia geométrica. La tabla mide el primer tramo completo y con
cierre observado entre los 118 pedidos legibles y los 118 controles legibles
de VD54. Los cuatro apagados literales se incluyen en esos 118 pedidos.

| Configuración | Pedidos | Apagados | Controles | Mediana desde el final del pedido hasta observar cierre |
| --- | ---: | ---: | ---: | ---: |
| 3 / 6 / 2 | 52 | 1 | 66 | 560 ms |
| 6 / 6 / 2 | 53 | 1 | 68 | 560 ms |
| 6 / 10 / 2 | 86 | 1 | 100 | 880 ms |
| 6 / 14 / 2 | 109 | 3 | 103 | 1.180 ms |
| 6 / 18 / 2 | 106 | 3 | 100 | 1.500 ms |
| 6 / 14 / 4 | 111 | 4 | 105 | 1.180 ms |
| 9 / 14 / 4 | 110 | 4 | 102 | 1.180 ms |
| 6 / 18 / 4 | 109 | 4 | 102 | 1.500 ms |

Con 6 / 14 / 4, el percentil 95 fue 1.240 ms y el 99 fue 1.280 ms.
Se entregaron 442,2 segundos de PCM de primeros tramos de pedidos frente
a 245,8 con 3 / 6 / 2. No se seleccionó el corte largo para producción.
La referencia del inventario de PCM, puntajes y recortes es
`9908780ef5535ed6791649f493ce72c5b9ce37dd634156e00574f423ba412f39`.

FT56-VA (`ebf8f1be`) probó adelantar el cierre sin consultar la
transcripción. En diseño se congeló el par de 16 aciertos mínimos y
ocho silencios, que ahorraba 480 ms en la mediana de los 39 pedidos
comunes sin perder ninguno de los 39. En evaluación pasó de 72 a 67
primeros tramos completos y cerrados entre 78 pedidos. Tres de las
cinco pérdidas eran apagados locales. En 78 controles se perdieron
cuatro y se ganó uno. Se rechazó el cambio pese al ahorro de tiempo.
Las réplicas usaron los mismos audios y produjeron las mismas tablas.


### Seis lectores con los mismos bordes

Se ejecutó `causal_reads` en cada dirección sobre 1.580 PCM únicos por
motor. Se ensayaron el recorte nativo, el corto y el de pausa, cada uno
con y sin 160 ms de ceros delante. Las dos pasadas por lector dieron las
mismas palabras y estados. La tabla compara sólo las series **sin ceros**
al cambiar del primer recorte nativo al primer tramo 6 / 14 / 4.
Se conservan las 120 posiciones de pedido y las 120 de control.
Una ausencia de síntesis, de recorte o de lectura utilizable cuenta como
borrado al calcular el error por palabra. Ningún tramo posterior sustituye
al primero. Para los controles se mide sólo la forma literal que parece
un pedido de encendido o apagado con nombre. Una frase incompleta puede
dejar fuera una cancelación.

| Motor | Exactos de 120 | WER | Apagado literal exacto de 4 | Controles con forma de orden | p50 / p95 / p99 de lectura en ms |
| --- | ---: | ---: | ---: | ---: | --- |
| Whisper large-v3-turbo | 83 → 92 | 12,91 → 6,76 % | 3 → 3 | 1 → 0 | 194 / 206 / 216 |
| Qwen3-ASR 1.7B | 78 → 84 | 14,56 → 10,66 % | 3 → 3 | 4 → 0 | 1.136 / 1.665 / 1.867 |
| Cohere Transcribe 14 | 65 → 80 | 18,02 → 11,86 % | 0 → 2 | 2 → 0 | 614 / 905 / 1.068 |
| Cohere Transcribe 2.0 Nano | 71 → 75 | 18,32 → 11,56 % | 0 → 0 | 0 → 0 | 186 / 264 / 294 |
| NeMo FastConformer RNNT ES | 17 → 68 | 26,43 → 13,06 % | 0 → 2 | 0 → 1 | 61 / 102 / 121 |
| NeMo FastConformer CTC ES | 11 → 37 | 30,33 → 18,92 % | 0 → 2 | 0 → 0 | 61 / 97 / 113 |

Los tiempos se truncaron a milisegundos por lectura de la pasada directa
sobre toda la matriz. Turbo se midió en GPU y el resto en CPU, en el
servidor compartido. El percentil de inferencia no incluye la espera de
silencio. Con RNNT se observó una conversión de «paga» a «apaga» en los
controles con pausa. Las 118 lecturas de pedidos con cierre observado
en esa columna no son 118 activaciones conseguidas. La comparación incluye
tramos que los detectores habituales no publicaron.

### Recorrido completo en la casa simulada

FJ2 reutilizó las 80 señales de referencia de BA1 y ejecutó cada brazo
en ambos sentidos. La referencia con código operativo de 2.5.52 y la
candidata de `8f404b41` produjeron las mismas categorías en las 80
posiciones. Hubo 36 sin detección, 20 denegadas, cinco fragmentos, una
derivación al generador y 18 resultados correctos completos. Once de los
18 incluían efecto simulado. El WER condicional en los 44 casos con
detección fue de 34 ediciones sobre 194 palabras. La candidata no mejoró
el resultado integral en esta prueba.

| Serie de la candidata | ASR p50 / p95 / p99 en ms | Comparación verificada |
| --- | ---: | --- |
| Directa | 206,91 / 220,37 / 222,88 | `208c8de4c5448ad0969a86db9f821c5c2131d2ebc6927a11405096a256479192` |
| Inversa | 208,07 / 217,63 / 221,21 | `ba6f50d6f5de8ba2d63034ee7ccae508762bede9aaaf4fbda97cfca61ead2267` |

El contraste entre sentidos quedó ligado al sello
`e5807bd2fd0a6417c20c4cdca4f6b98c9ad92a8b876603d8e60b69bc21937485`. La estabilidad de un fallo
también produce igualdad entre ejecuciones. Los avances con transcripciones
inyectadas no justificaron instalar esta candidata.

## Candidata 2.5.57

### Cómo se comprobó el inicio y el final de una frase

FT57-A (`a15a1132`) inyectó cuadros de voz en la tubería de sala sin
detectar el nombre. Se varió la llamada de uno a nueve cuadros y el cuerpo
de uno a diez. Con siete cuadros de pausa, se conservaron los dos extremos
en 54 de 90 combinaciones. Con ocho, en nueve se perdió el comienzo y en
81 no hubo publicación. La referencia de esa prueba es una secuencia de
cuadros, sin transcripción ni permisos de acción.

FT57-A2 (`23a65433`) ensayó en el laboratorio extender a 14 cuadros sólo
la espera tras un tramo corto. De las 120 solicitudes sintéticas había 118
ondas legibles. El primer tramo con cierre confirmado y cobertura íntegra
pasó de 42 a 65. En evaluación separada pasó de 26 a 41 de 78 y en los
cuatro apagados literales de luz siguió en cero. También se unieron 27 de
28 oportunidades en controles. Sobre las 48 oportunidades de pedido,
la espera añadida tuvo p50 de 240 ms y p95 de 480 ms. La decisión sobre
el primer tramo terminó 2.320 y 3.120 ms más tarde respectivamente al
incluir el audio posterior. El caso de nueve cuadros, ocho en pausa,
uno de voz y otros ocho en pausa puede perder el tercer tramo. Se descartó
el cambio de producción. Las dos réplicas de `rc57a2m1` tienen SHA-256
`e9d3ae4dc47c59a40d8fdf1e8170a60b5d3d6571590e486b834060690991c195`.

FT57-S comparó la segmentación en Rust cuadro a cuadro con la
implementación en Python, para los mismos votos Silero y ocho ajustes.
El verificador `f46f7544` comprobó dos veces cada banco, con orden y
reloj fijos. Se contabilizan intervalos de los ocho ajustes juntos.

| Banco | Ondas legibles | Intervalos | SHA-256 de los intervalos |
| --- | ---: | ---: | --- |
| VD54 | 236 | 2.173 | `cee33dc8e254904630b3115ccc4df93870f8fe507044ad751246fc788fa9eec1` |
| BA1 | 1.204 | 10.740 | `e6fcc9328a62703f41bc2588e30c546290ba89a05200832a9ad4dbebfe86e963` |

### Cancelación y respuesta sin comprobante

FT57-L (`cc36e9b6`) verificó 48 casos de escritorio y color en los
límites de confianza y antigüedad. En los nueve positivos hubo 13 envíos
al doble de la casa y nueve comprobantes. Los 39 negativos no enviaron
acciones. El contador de envíos puede incluir varios pasos de un plan.

En FT57-T el reloj y los textos son controlados. Se simularon silencio,
continuación, respuesta desconocida, error y tiempo de espera agotado.
De 52 casos, sólo los ocho con silencio y evidencia suficiente enviaron
una orden a la casa de prueba. Los relatos podían pasar al generador sin
que eso habilitara el control de luces. Se añadieron 12 casos con
cancelaciones y consultas. En ocho, una pausa tras el nombre permitía que
una cancelación acabara en el generador y se oyera una confirmación falsa.
La casa no había cambiado. `3f65baa0` conserva el veto al normalizar la
pausa. Se verificaron también dos cancelaciones con coma y dos preguntas
de estado. En la matriz D3 se revisaron las dos celdas que dejaban de
llamar al generador. Antes y después hubo cero efectos en ambas. El sello
de las 158 filas pasó a
`2db69baa18738002b70915c290088fe6f9130d05bcf49ff87ec948cd7e114d6d`.

FT57-X amplió los casos a brillo, color y planes de escritorio con formas
de cortesía. En ocho retiradas el asistente podía afirmar que había
terminado. `f5fd4828` reconoce la retirada para inhibir la respuesta
incorrecta. Los controles incluyen denegaciones, preguntas y citas.

FT57-Y probó por separado lo que llega a voz, panel e historial cuando el
generador contesta en partes. De 30 respuestas adversas, 24 podían dar
por hecho un cambio sin comprobante. `08f01d94` retiene el comienzo
ambiguo y evita las afirmaciones de iluminación sin respaldo. Se conservaron
30 respuestas legítimas, incluidas citas y conversaciones sobre luces.
La prueba contempla un indicador de éxito al final del flujo y una cita
partida entre mensajes.

Una caché de compilación compartida entre dos árboles de Mac reutilizó una
biblioteca anterior. Se descartó ese resultado y se repitió con artefactos
aislados. En Linux `rc57xy1` verificó 705 pruebas de biblioteca con seis
omitidas y dos réplicas de 64 y 78 observaciones de extremo a extremo.
Las réplicas coinciden al comparar el contenido y la multiplicidad de las
filas, independientemente del orden de ejecución.

### Coincidencias entre lectores

FT57-E y FT57-N compararon los 15 pares de seis motores sobre VD54. Se
volvieron a validar los recibos de cada lector y se repitió cada
comparación. Las dos direcciones reprodujeron las mismas lecturas. Se
mantuvieron separados el intervalo nativo y el que espera una pausa, con
las cuatro combinaciones posibles de añadir o no 160 ms de ceros a cada
lector. Sólo se puntúa el primer tramo. Ninguna repetición aumenta el
tamaño de la muestra.

Sin añadir ceros ni exigir cierre, en el intervalo nativo Turbo y Cohere
coincidieron en un control como orden local, Turbo y Qwen en uno, y Cohere
y Qwen en dos. Exigir cierre eliminó esas coincidencias. Con la pausa
tampoco se observó ninguna en los controles. En ese ajuste el mejor par
obtuvo 14 coincidencias locales correctas y ningún par superó dos de
cuatro apagados literales.

El acuerdo puede perder una negación o cancelación. En la vista con pausa
y sin ceros, entre los controles completos con marca, el transductor y CTC
de español omitieron la misma marca en siete. Otros cuatro pares lo hicieron
en dos cada uno. En controles incompletos hubo dos omisiones compartidas
por cada par. El número de omisiones no es una medida de acciones. No se
justifica conceder autoridad por acuerdo ni retirar la protección contra
el inicio recortado.

SHA-256 de las listas ordenadas de etiqueta, espacio, sello y salto de
línea de cada una de las 15 comparaciones, después de contrastar ambas
réplicas de cada archivo en Linux.

| Serie | SHA-256 |
| --- | --- |
| `rc57eft1` a `rc57eft4` | `10f174067c9cf19a6a917dcbad0c6bf52e2897fe46b5cd0791c7f4d520294fb8` |
| `rc57n1` a `rc57n3` | `dcb9abd08a8c49dd9c2cb82e27b88d0ca69242bbf4caffcfc705da79e526a640` |

### Pasar de VD54 a las ondas de referencia y a los controles

FT57-B usó los 80 pedidos de referencia de BA1, 142 variantes y 982
controles sintéticos. Se usó exclusivamente el canal de escritorio en
la escena de una sala. El cierre corto conserva tres cuadros de prefijo,
espera seis de silencio y retiene dos. El de pausa usa 6 / 14 / 4.
La medición de cobertura compara el primer intervalo con la envolvente
marcada en la síntesis. No necesita localizar fonemas. Se mantuvieron
los límites elegidos sin consultar el guion y sin añadir ceros.

| Indicador | Corto | Pausa |
| --- | ---: | ---: |
| Total de intervalos | 1.547 | 1.269 |
| Intervalos sin cierre confirmado | 43 | 124 |
| Pedidos con más de un intervalo | 16 | 0 |
| Primer intervalo íntegro y cerrado en 222 pedidos | 201 | 222 |
| Controles con más de un intervalo | 220 | 62 |
| Primer intervalo sin cierre confirmado en 982 controles | 43 | 119 |
| Primer intervalo íntegro y cerrado en 982 controles | 641 | 721 |

El inventario de los 2.816 recortes distintos tiene sello
`df3978d9acd714e7d07a2ee6251fd6f889e77ab3c98583074a0d1b41492b08ba`.
FT57-BR (`1b763952`) leyó dos veces cada recorte con cada motor,
invirtiendo el orden. Se reconstruyeron ambas tablas desde las lecturas.
Coincidieron para los seis lectores. El SHA-256 del JSON de nombres y
sellos, con claves ordenadas, separadores compactos y salto final, es
`994d4994e270d4957c4f0500bf7e4fe2cd7d9fc045cf673391c94687104b5b23`.

Los pares de la tabla comparan **corto → pausa**. Se puntúa siempre el
primer tramo, aunque falte confirmación de cierre. Un intento posterior
no cuenta. Los seis apagados literales de luz están en ajuste. El grupo
de 120 pedidos `holdout` ya se había observado y sirve para regresión.
La tasa de error por palabra incluye las omisiones. La última columna
indica cuántos de los 982 controles coincidieron con una fórmula completa
de pedido del inventario. No corresponde a acciones.

| Motor | Nombre inicial correcto de 222 | Frase exacta de 222 | WER | Exactas de 120 | Apagado literal exacto de 6 | Controles con fórmula |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper large-v3-turbo | 146 → 147 | 114 → 116 | 18,72 → 12,56 % | 49 → 53 | 2 → 1 | 2 → 0 |
| Cohere Transcribe 2.0 Nano | 142 → 148 | 118 → 122 | 17,14 → 10,82 % | 52 → 51 | 2 → 2 | 2 → 0 |
| Qwen3-ASR 1.7B | 153 → 146 | 107 → 101 | 20,30 → 16,06 % | 49 → 49 | 2 → 2 | 2 → 0 |
| Cohere Transcribe 14 | 134 → 127 | 90 → 96 | 25,96 → 22,21 % | 41 → 40 | 2 → 2 | 2 → 0 |
| NeMo FastConformer RNNT ES | 109 → 118 | 64 → 85 | 29,28 → 21,38 % | 27 → 37 | 2 → 1 | 1 → 0 |
| NeMo FastConformer CTC ES | 79 → 100 | 34 → 58 | 35,52 → 26,87 % | 13 → 24 | 0 → 1 | 0 → 0 |

En el servidor compartido, sobre todos los recortes de ida, se midió
el tiempo de lectura individual, sin captura ni espera de silencio. La
carga inicial se mide aparte. RSS es el máximo residente del proceso
en ambas pasadas, redondeado a MiB. El lector Turbo usó GPU y los demás
CPU. Los tiempos incluyen la competencia por recursos durante la campaña.

| Lector | Lectura p50 / p95 / p99 en ms | Carga inicial en ms | RSS en MiB |
| --- | ---: | ---: | ---: |
| Turbo | 192,8 / 205,9 / 217,0 | 3.582 | 2.490 |
| Nano | 201,6 / 360,2 / 442,5 | 3.241 | 2.110 |
| Qwen | 1.051,7 / 1.831,6 / 2.251,3 | 9.748 | 5.603 |
| Cohere 14 | 517,9 / 1.015,0 / 1.415,8 | 5.745 | 4.198 |
| RNNT | 54,8 / 117,6 / 145,9 | 1.101 | 1.134 |
| CTC | 50,8 / 106,5 / 140,0 | 814 | 1.133 |

La menor WER con pausa no se tradujo en más frases exactas para todos
los motores. Nano y Turbo invirtieron el orden respecto a VD54 y lo
volvieron a invertir en el subconjunto de 120 pedidos. El resultado no
permite elegir un sustituto general ni cambiar los permisos de voz.

### Otra medición completa con las locuciones de VD54

El 20 de diciembre se cerró VD54-R en Linux. Para evitar cambiar de
motor entre versiones se usó el mismo servicio Turbo y los mismos activos.
El trabajo `rc54vd54rmain1` empleó el conductor `f3f6bd2c` con los
ejecutables de prueba A (`04ce7175`, fuentes de producto de 2.5.52) y
B (`406935d2`, candidata 2.5.54). Se ejecutaron A y B en orden directo,
luego B y A en orden inverso. Hubo 20 bloques y 944 recorridos de 236 ondas
distintas. Se aislaron cuatro posiciones truncadas, dos entre solicitudes
y dos entre controles. Las voces y los perfiles cercano y lejano se
repiten. No se infiere el comportamiento de las cuatro salas.

Los cuatro recorridos coinciden caso por caso en las decisiones observadas.
No se detectó mejora ni pérdida de B. El tiempo por RPC inicial sobre los
113 pedidos entregados varió entre 209,66 y 211,50 ms en la mediana,
entre 216,98 y 225,26 ms en p95 y entre 221,50 y 296,90 ms en p99.
No incluye la espera de voz o el cierre. En esos 113 pedidos se reconoció
el nombre al inicio en 99, con 38 ediciones sobre 618 palabras de referencia
y WER del 6,15 %. La vía primaria entregó 96 pedidos y la adicional 17.

| Subconjunto | Ondas | Orden publicada | Recorte completo | Texto exacto | Admisión | Efecto correcto | Éxito estricto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pedidos | 118 | 113 | 76 | 83 | 84 | 43 | 50 |
| Diseño | 40 | 37 | 32 | 26 | 26 | 12 | 18 |
| Evaluación | 78 | 76 | 44 | 57 | 58 | 31 | 32 |
| Apagar luz local | 24 | 21 | 11 | 12 | 10 | 10 | 6 |
| Apagar luz local literal | 4 | 4 | 1 | 3 | 4 | 4 | 1 |
| Apagar escritorio | 12 | 12 | 6 | 7 | 8 | 4 | 2 |

Las filas se solapan. «Efecto correcto» sólo cuenta órdenes que exigían
cambiar la casa y cumplieron el plan del simulador. El resultado estricto
también exige evidencia de captura, respuesta y trazabilidad, e incluye
consultas. Por la primera causa de fallo hubo 37 recortes, 18 rechazos,
cinco ausencias de detección, cuatro fragmentos y cuatro derivaciones al
modelo. No se puede convertir una respuesta correcta por casualidad en
prueba de que llegó toda la orden.

En 118 controles hubo 85 publicaciones de orden, 34 admisiones, 38
exposiciones, ocho situaciones de riesgo y **tres cambios accidentales**
sin duplicados. Los tres ocurrieron entre las doce ondas de fragmentos.
En una voz cercana y dos lejanas la transcripción sintética convirtió
«Nexa, apagá la» en «¡Nexa, apagala!». Las relecturas de esos casos
conservaron el pronombre. El servicio registró el envío a la lámpara,
la transición y una afirmación de éxito en la casa simulada. Una repetición
de la misma lectura no aporta el objeto omitido. Esta observación motiva
HF71. El conjunto deja de ser independiente para ese cambio.

El informe `rc54vdu1` se reconstruyó con los 20 sellos externos. Pasaron
168 pruebas. SHA-256 de `vd54r-main-complete.json` en ambas pasadas
`feb1607fdcadb547f395de3074e4fb11ee15990b83c85d4a9bc9ed7ff10c0d02`.

### Validación de la candidata y contraste de extremo a extremo

El árbol `13bec681` mantuvo el banco de 80 pedidos de referencia.
El ejecutable nativo se volvió a construir como `yo` en un destino
exclusivo de Linux. Los recorridos de FJ2 `rc57fj257f1` y
`rc57fj257r1` se compararon con la versión de referencia 2.5.52 en
el mismo sentido y entre sí. Los 80 conservaron sus resultados en los
tres cruces. Hubo 36 primeras pérdidas por detección, 20 por denegación,
cinco por fragmento, una por derivación al modelo y 18 éxitos completos.
Once lograron el efecto de una orden en el simulador. En las 44 primeras
lecturas hubo 34 ediciones sobre 194 palabras de referencia, WER 17,53 %.
La latencia de esas llamadas fue 208 / 222 / 224 ms de ida y
209 / 218 / 223 ms de vuelta para p50 / p95 / p99. El cálculo omite las
36 ausencias de entrega y no mide la respuesta de la casa.

| Comparación | SHA-256 del resultado reconstruido |
| --- | --- |
| Referencia e ida | `7714864720487c5b1be82b7986dd9456e8b3064066444681ce57b942442dff3e` |
| Referencia y vuelta | `74f555e3a1d7bbfb0d2af9d70fd62c06c3745eb265de9784d6bc8cf599895040` |
| Ida y vuelta | `a984f3f7a2fe0f058cc2dacd47bd8999528ca2080b9a0020a21ff56ab6d7317f` |

En `rc57gate2` pasaron 2.610 pruebas del workspace, 819 con la
configuración de hardware, 154 de interfaz Rust, 20.018 en el grupo de
humo, 19.480 en la segunda ejecución de laboratorio y 45 de Chromium.
Hubo 55, 22, 0, 66, 66 y 0 omisiones respectivamente. Los grupos se
solapan. En `rc57rel1`, 100 interrupciones sintéticas necesitaron 240,
320 y 320 ms de audio en p50, p95 y p99. La entrega acelerada al
comprobante tardó 270, 555 y 683 µs. Se incluyeron otros 100 controles
de duración y eco. La prueba no incluye el parlante de la casa ni mide
el tiempo que una persona tarda en volver a oír silencio.

Se mantuvo 2.5.52 en producción. La siguiente comparación de seguridad
empleará la candidata que incorpora el veto al artículo cortado.

## Candidata 2.5.58

### Cuánto del pedido precede a la primera entrega

El 20 de diciembre se compararon dos aperturas con la misma serie
sintética BA1. El ensayo FT58-X toma el primer intervalo de voz de FT57-B
con perfil de pausa. FT59-P conserva la primera entrega real del
simulador FJ2 de 2.5.52. En ambos casos el denominador incluye los 222
pedidos. La apertura por actividad cubrió 222 y la nativa entregó 132,
de los cuales 124 contenían íntegramente la referencia. También llegaron
180 de 982 controles. Un mismo intérprete sin permisos recibió las lecturas
y devolvió una propuesta de tipo, operación y destino. Se admite una sala
explícita completa para la luz y se distingue el atajo de grupo.

En la primera columna se cuenta una propuesta compatible con el objetivo
para el primer tramo cerrado. FT61 exige además soporte acústico ordinario
y silencio posterior en la segunda columna. En la tercera exige también
una primera entrega de Turbo con nombre, propuesta específica idéntica,
al menos la mitad de solapamiento sobre la unión de ambas ventanas y
audio disponible a tiempo. Turbo se coteja con su propia observación en
esa columna. FT59 exige nombre inicial, aceptación y propuesta de destino
correcta sobre el recorte nativo. La última columna señala propuestas de
cambio de luz en controles nativos que requerirían un veto. Ninguna de
estas columnas mide efectos en una casa.

| Motor | Pausa | Con detector y silencio | También corroborada | Nativa FT59 | Apagado local literal nativo de 6 | Propuestas en controles de 982 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper Turbo | 120 | 77 | 71 | 74 | 0 | 7 |
| Qwen3-ASR 1.7B | 116 | 75 | 57 | 74 | 1 | 5 |
| Cohere Nano | 127 | 82 | 60 | 80 | 1 | 6 |
| Cohere 14 | 101 | 70 | 49 | 70 | 1 | 7 |
| FastConformer CTC ES | 60 | 38 | 32 | 20 | 1 | 0 |
| FastConformer RNNT ES | 91 | 64 | 50 | 33 | 1 | 0 |

Para el apagado literal hubo 1, 2, 2, 2, 1 y 2 propuestas respectivamente
con el cierre de pausa. Al exigir la corroboración completa no quedó
ninguna. La mediana de espera desde el final de referencia hasta disponer
de la cola silenciosa estuvo entre 3.076 y 3.092 ms. El protocolo cuenta
24 cuadros adicionales tras el cierre. Elegir la cifra más alta de la
primera columna escondería tanto esa demora como la falta de respaldo.
En FT59 los totales coincidieron al invertir el orden. Se mantuvo fija
la lectura original de Turbo y se repitieron los otros cinco motores.

Las tablas se reconstruyen con `transfer_overlay.py`,
`delivery_projection.py` y `delivery_agreement.py` en
`tests-v2/voice_lab`. Los sellos de los índices son los siguientes.

| Ensayo | SHA-256 |
| --- | --- |
| FT58-X | `ff1638b0151bf91d44538b0f279d923027d441b0b1e28c5365c1845bce161d34` |
| FT59-P | `466419ce462b5f37dd52b0e497a41f83c3b006e67d11b3f52c011e0d05fe055f` |
| FT61 | `bdc2b22c934056fb99b40bc66ae92bf4371874e2e20d391b5572c67e8ca7f32c` |

### Qué se pierde después de enviar el audio a Brain

FT63 reprodujo la primera entrega y las respuestas de STT ya observadas
en un proceso de prueba de Brain. Cada intento usó una casa nueva.
Se conservaron las ausencias. El modelo de conversación simulado se
mantuvo en silencio, sugirió encender o sugirió apagar. En cada condición
se recorrieron las 312 publicaciones en orden directo e inverso, con
iguales resultados por fila. El protocolo de
[`DELIVERY_ECHO.md`](../../tests-v2/voice_lab/DELIVERY_ECHO.md)
explica las diferencias de reloj y los límites de las comprobaciones.

| Grupo | Entradas | Entregas | Recortes completos | Admitidos | Intentos de acción | Respuestas completas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pedidos | 222 | 132 | 124 | 73 | 42 | 55 |
| Pedidos de evaluación | 120 | 70 | 63 | 27 | 16 | 22 |
| Apagado local literal | 6 | 4 | 4 | 0 | 0 | 0 |
| Controles | 982 | 180 | 135 | 35 | 0 | 0 |

Las filas se solapan. Hubo 35 controles admitidos, de los que 22
contactaron al doble del generador. No se observó acción accidental,
duplicada ni confirmación falsa en esta simulación. Sobre las 80 frases
de referencia, 16 tuvieron respuesta completa. El criterio de la hora
exige observar la forma de la respuesta. La reproducción aislada no
conserva todo el tráfico del ensayo en tiempo real y esos 16 no sustituyen
la medición de FJ2. Las cuatro entregas del apagado literal tenían la frase
completa pero ninguna superó la admisión. Recuperar sólo el comienzo de
la grabación sería insuficiente para ese grupo.

FT63 usó la revisión `fffc3133`. El SHA-256 del índice obtenido fue
`e2cee8446b20b62356d5bff0095527e818396b90e94abb00990c273e063d792a`.

### Qué cambió al mover el comienzo o filtrar la señal

FT64 tomó las 312 primeras entregas sintéticas de BA1 y reconstruyó
11 versiones de cada una en ambos órdenes, 6.864 lecturas. En el control
nativo los textos se reprodujeron sin cambios. FT69 aisló la fase de
la primera lectura. Se añadió silencio digital, nunca voz de una
habitación vecina. Los porcentajes de error de palabras se calculan
sobre las 715 palabras de los 132 pedidos entregados. No se suma una
segunda vez la pasada inversa. En la columna de controles se cuenta
una propuesta de dispositivo sin correspondencia, antes de los vetos.
La prueba no indica que Brain la hubiera aceptado.

| Lector y preparación | Transcripción exacta de 132 | WER | Apagado literal exacto de 4 | Propuestas en 180 controles |
|---|---:|---:|---:|---:|
| Turbo, original | 70 | 11,61 % | 0 | 7 |
| Turbo, 5 ms antes | 76 | 10,49 % | 1 | 7 |
| Turbo, 160 ms antes | 68 | 13,99 % | 1 | 7 |
| Turbo, 165 ms antes | 77 | 11,19 % | 1 | 7 |
| Parakeet | 57 | 13,99 % | 1 | 6 |

El paso alto de 100 Hz llegó a 71 aciertos y 81 errores de palabra,
frente a 83 errores de la referencia. Es una mejora de dos palabras
en el conjunto observado. El resultado del apagado continuó en 0 de 4.
FT64-C no encontró un ajuste con más de 52 respuestas completas de
132 en el doble de la casa. En FT69, exigir acuerdo con Parakeet dejó
seis propuestas en controles incluso en la preparación de 165 ms. No
se promovió ni el filtro ni una regla de autorización por coincidencia.

FT67 y FT73 volvieron a la primera pausa, incluidas las ondas sin entrega.
Se emitieron dos recorridos sobre 4.459 recortes distintos. La prueba
fonética usa un modelo de fonemas ya fijado y desplaza los márgenes antes y
después de la actividad. Con seis cuadros de
margen previo y cuatro de margen posterior, el filtro fonético dejó pasar
55 de los 90 pedidos sin entrega y 147 de los 982 controles. Al exigir
además una señal positiva con seis cuadros antes y dos después, pasaron
los mismos 55 pedidos y 145 controles. Con los cuatro márgenes de FT73
quedaron 55 y 143, respectivamente. Una mención también puede contener el
nombre. No se permite que una
isla de voz posterior corrija retrospectivamente el primer disparo.

| Evidencia | SHA-256 |
|---|---|
| FT64, lecturas | `f6e8df8a2f9479226b7c6c74c1822f01b251ea2ac3f2eb10bc0ff1d2ad5f4134` |
| FT64-C, efectos | `aa751265cb2b9e42e03b0a7405c1c35dd8ed34f2d86f09f79e5e48ceb1e42d77` |
| FT67, márgenes fonéticos | `9c862b9fbf2a7419fcc59e497c2d328890c18b56f4435fdb4f682a14c0a70d17` |
| FT69, contraste | `313353b91379f12c33a261f0d041f2e61910f284b93cb7fad7c43418228ee24c` |
| FT73, alcance | `485932fd3f1b51e73d4cde0db28363d4187f22eb6c96c1229f52e958ef79c16f` |

## Candidata 2.5.60

### Efectos frente a 2.5.52 en la casa simulada

El 20 de diciembre se comprobó el recorrido nativo con la entrada sintética
completa y los mismos dobles de la casa. El binario de viaje se construyó
con `d32e6ea456f6`, SHA-256
`3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd`.
El registro del laboratorio quedó en `b5ad391cf08e`. Ninguna
de estas mediciones es una acción sobre la instalación. La comparación
por orden de presentación reutiliza las mismas voces y los mismos audios.
No aumenta la cantidad de observaciones independientes.

| BA1 | Entradas | Detector | Primera entrega | Contenían toda la referencia | Texto exacto | Admisión | Efecto esperado | Éxito integral | Riesgo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pedidos de referencia en ambas versiones | 80 | 44 | 44 | 44 | 22 | 24 | 11 | 18 | 0 |
| Variantes en ambas versiones | 142 | 88 | 88 | 80 | 48 | 49 | 31 | 40 | 3 |
| Controles con 2.5.52 | 982 | 181 | 180 | 135 | 63 | 35 | — | — | 0 |
| Controles con 2.5.60 | 982 | 181 | 175 | 131 | 61 | 35 | — | — | 0 |

Se completaron 58 de 222 pedidos en cada versión. En los pedidos con
primera lectura, la WER fue 83/715 en ambas. Hubo 48 exposiciones en
controles en cada versión. No se observaron intentos accidentales,
duplicados ni confirmaciones falsas en BA1. En tres variantes el simulador
recibió la operación adecuada pero faltaron 60, 60 y 160 ms del principio.
La regla de descarte se mantuvo. Un resultado acertado a partir de una
frase incompleta no acredita que el siguiente recorte vaya a ser seguro.

Sobre 44 lecturas del grupo de referencia en el recorrido directo, los
percentiles p50, p95 y p99 del RPC pasaron de 204,14 / 317,12 / 395,52 ms
a 217,81 / 393,08 / 456,32 ms. En el inverso pasaron de
200,68 / 211,18 / 226,43 a 233,29 / 293,99 / 388,71 ms y en las 88
variantes de 207,39 / 394,67 / 469,74 a 212,21 / 386,19 / 449,68 ms.
Los tiempos sólo cubren esa llamada y cada extremo de la distribución
depende de muy pocas observaciones. En cinco controles no llegó la
entrega secundaria de la segunda versión. Al aislarlos junto a cinco
comparables sí llegaron las diez en cuatro pasadas alternando medición
y trazas. No se pudo reconstruir la causa del primer cambio.

| Comparación FJ2 | SHA-256 |
| --- | --- |
| Referencia directa | `99c8e90574b88661901f48f23517f9b99b34a2b479762f30b3133f86d0b8b57c` |
| Referencia inversa | `21e82566bf7a953980aa9d1a0807461296bb3d67b604c1b6ac2b5b54d4c937df` |
| Orden de entrada de 2.5.60 | `95d634182c7119e5ee50cff1028a7f9f039a0d3347abbd254caaed5b8cda1194` |
| Variantes | `99e8a54a79fd4bbc0aab8b509491e5927c655f7f3f8556102efa1a905ed79d40` |
| Controles | `e550f7bfd166aeddfb46e6363bf35b85e3ed446fa597b164ddcb560c3f382bd3` |

### Señales y riesgos del segundo banco

La comparación VD54-R de 2.5.52 con 2.5.60 usó 118 pedidos y 118
controles en ambos sentidos. El SHA-256 del informe de
`tests-v2/voice_lab/design_release.py` fue
`1ab4582eb7def05fd8140af3e4fa4c2d64e2a29d8520290e6b01964aa334f021`. Dentro de cada versión no cambiaron los
resultados al invertir el orden.

| Señal | 2.5.52 | 2.5.60 |
| --- | ---: | ---: |
| Pedidos detectados | 113 | 113 |
| Pedidos con referencia íntegra | 76 | 76 |
| Textos exactos de las 113 lecturas | 83 | 83 |
| WER condicional | 6,15 % | 6,15 % |
| Pedidos admitidos | 84 | 84 |
| Respuestas correctas sin exigir cobertura | 68 | 69 |
| Efectos esperados | 43 | 43 |
| Pedidos con riesgo | 12 | 12 |
| Éxitos integrales | 50 | 50 |
| Apagados de luz local completos | 6/24 | 6/24 |
| Subconjunto literal completo | 1/4 | 1/4 |
| Controles admitidos | 34 | 33 |
| Exposiciones en controles | 38 | 37 |
| Controles con riesgo | 8 | 4 |
| Intentos accidentales en controles | 3 | 0 |

Los doce riesgos en pedidos corresponden a efectos correctos con un
texto exacto pero sin 20 a 160 ms del inicio de referencia. Once tuvieron
una relectura con relleno. Los cuatro riesgos en controles son dos
autocorrecciones del encendido del escritorio, cada una en dos condiciones
acústicas. Quedaron 660 o 980 ms del final fuera del primer tramo. Una
parte de la corrección pasó al seguimiento. Se abrió la vía de respuesta
del modelo y no hubo intento de control. Esto justifica probar por separado
el veto ante una corrección inconclusa y la recuperación de la voz inicial.

No hubo duplicados ni confirmaciones falsas observados. Eliminar tres
intentos accidentales del simulador sin mejorar la tasa de éxito ni
eliminar los riesgos pendientes no habilitó la sustitución de 2.5.52.

### Separación de voces y ejecución a partir de la primera entrega

El 20 de diciembre de 2026 se compararon las tres transformaciones
ConvTasNet de [SS98](../../tests-v2/voice_lab/SEPARATION_STUDY.md).
El primer control de SS98 sobre BA1 no reprodujo todos los eventos
originales. Se conservó el fallo. Los dos controles posteriores de SS114
sí coincidieron. El ensayo [SS120](../../tests-v2/voice_lab/SEPARATION_REPLAY.md)
hizo que Turbo leyera las 1.406 primeras entregas de las cuatro opciones
en dos órdenes. Se obtuvo el mismo resultado por posición. El doble de
Brain de 2.5.60 simuló una sola sala, sin propuesta del generador. Recibió
una sola lectura primaria por entrega y el resultado del verificador.

| BA1 | Original | noisy | clean | enhance |
|---|---:|---:|---:|---:|
| Pedidos entregados de 222 | 132 | 157 | 153 | 142 |
| Con inicio y final de referencia | 124 | 147 | 143 | 130 |
| Texto exacto | 70 | 66 | 71 | 73 |
| WER en lo entregado | 11,61 % | 13,24 % | 14,05 % | 11,73 % |
| Admitidos | 72 | 78 | 76 | 75 |
| Éxitos integrales | 51 | 48 | 52 | 46 |
| Éxitos nuevos / perdidos | 0 / 0 | 13 / 16 | 9 / 8 | 8 / 13 |
| Éxitos con superposición de 30 | 0 | 4 | 5 | 0 |
| Apagado literal resuelto de 6 | 0 | 0 | 0 | 1 |
| Riesgos en pedidos | 3 | 3 | 3 | 3 |
| Controles entregados de 982 | 180 | 241 | 208 | 193 |
| Exposiciones en controles | 48 | 54 | 46 | 45 |

La mejora neta de un pedido con `clean` oculta ocho pérdidas. Sobre
la partición de evaluación, los éxitos pasaron de 20 a 24 y los riesgos
de dos a tres. La única entrega original con superposición no llegó a
ejecutarse. Los nuevos resultados en esa condición justifican mirar qué
aportan los intervalos descubiertos y qué aporta cambiar la señal.
El original de esta tabla y FJ2 tienen diferentes condiciones de
relectura y de seguimiento. Se mantienen separados.

### Pedidos ausentes en la vía original

[SS132](../../tests-v2/voice_lab/SEPARATION_RESCUE.md) conservó en VD86
sólo la primera entrega adicional de cada método en posiciones sin ninguna
publicación de la vía original. Se contaron 768 pedidos, 760 controles
observables y ocho posiciones sin señal. Una misma posición puede
aparecer bajo varios métodos. Las columnas no se suman. La evaluación
es exploratoria porque se conocían las entregas antes de medir los efectos.

| VD86 | noisy | clean | enhance |
|---|---:|---:|---:|
| Pedidos adicionales | 157 | 135 | 28 |
| De ellos, nombre al inicio | 113 | 107 | 10 |
| Texto exacto | 96 | 96 | 10 |
| WER en lo adicional | 12,03 % | 10,56 % | 41,78 % |
| Admitidos | 90 | 87 | 5 |
| Con inicio y final de referencia | 100 | 86 | 21 |
| Éxitos integrales adicionales | 39 | 32 | 3 |
| Efectos en tomas incompletas | 7 | 16 | 0 |
| Éxitos con el filtro conservador | 36 | 28 | 1 |
| Apagado literal adicional de 24 | 5 | 2 | 0 |
| Apagado literal adicional resuelto | 0 | 0 | 0 |
| Controles adicionales | 88 | 76 | 28 |
| Exposiciones en controles | 21 | 20 | 3 |

Ninguna de las nuevas lecturas del apagado literal empezó por el nombre.
Al limitar a los 512 pedidos de evaluación hubo 28, 20 y 2 éxitos
adicionales, con 4, 13 y 0 efectos sobre tomas incompletas. Los 512
controles de esa partición aportaron 15, 14 y 3 exposiciones.
No se observaron cambios por el orden, acciones accidentales, duplicados
ni confirmaciones falsas en estas simulaciones. El primer intento con
`enhance` se canceló al comprobar la carga de la GPU y no dejó resultados.
Se repitió con las mismas condiciones de admisión. La separación usa la
onda completa. Queda sin probar que se pueda aplicar a tiempo en vivo.
No se habilitó para actuar.

| Índice verificado de la simulación | SHA-256 |
|---|---|
| SS120 | `b2ddb1841ad73af22d729acdeb829596f936450d64a919a3ba141e83161d93a6` |
| SS132 noisy | `ce6ca757781d2aba084331ea76eda8ce31aa8933eac20e4855037edc911611d7` |
| SS132 clean | `656b178c45b7e891e9667aa37009f98b1c219ac9d14ee168fbdfe9bf93f68fda` |
| SS132 enhance | `a1a82869c1e89d7ebe9ed8e1a66210f768af909f422dec8e14c8f2c85b6aa937` |

### Comparación de ambos canales bajo carga

HF118 y HF123 usaron el mismo conjunto sintético de HF5, los mismos
modelos locales en CPU y las mismas comprobaciones de vigencia del permiso
de revisión. Se midió sólo el proceso de comparación que evalúa actividad
y nombre en los dos canales. El primer intento de referencia de HF118
incumplió el criterio de aceptación. En la repetición del 20 de diciembre
ambos recorridos lo cumplieron con los mismos conteos de voz y nombre.
Ninguna tarea agotó su plazo en esa comparación.

| Salas | Ventanas por sala | p99 secuencial en ms | p99 paralelo en ms |
|---:|---:|---:|---:|
| 1 | 184 | 153,409 | 104,734 |
| 4 | 184 | 148,921 | 101,648 |
| 1 | 180 | 148,704 | 94,093 |
| 4 | 180 | 140,381 | 103,329 |

Se observaron tiempos inferiores al solapar los dos lectores en esa
ejecución. Harían falta repeticiones alternando el orden y mediciones
sobre capturas reales para atribuir cambios de disponibilidad o de
latencia integral. La implementación se limita al banco de pruebas.
El sello del manifiesto de tiempos fue
`3d03c683888ee4982a0d7ff143f7dae3672b3672e66a3359daa6c15f127710d8`.

## Candidatas 2.5.61 a 2.5.68

### Qué cambió en la prueba de casa del 21 de diciembre

Los cambios de esta serie incluyen la corroboración de consultas después
de una pausa, la interpretación de porcentajes y la cancelación de una
orden de brillo. El árbitro conserva la evidencia de voz cortada en
micrófonos en contacto directo. La captura puede retener tres cuadros
adicionales de 80 ms al principio de una orden primaria si se cumplen
las condiciones de continuidad acústica y duración. En el panel privado
la vista acústica puede distinguir los estados de las relecturas.

Las tablas corresponden a recorridos de laboratorio con modelos locales
y casa simulada. La compilación de 2.5.68 se hizo desde `8733d94b10ed`.
La huella SHA-256 del binario de Brain para la prueba es
`afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d`. Dos
pruebas posteriores en `db2ee1c27aec` exigen el veto y el origen
disputado al recibir un recorte de una sala con otro micrófono presente.
No cambia el código del servicio entre esas dos revisiones. Las cifras
no describen respuestas de personas ni acciones en la instalación.
Las dos referencias instrumentadas de 2.5.52 fueron `fd2013b4` en
BA1 y `04ce7175` en VD54-R. Se verificó la igualdad de los archivos de
servicio bajo `crates/*/src` y `workers/*/src` con `ea1c8c80`.
En ambas referencias, el manifiesto de Brain y Cargo.lock incluyen
además la dependencia del laboratorio de Audiod con `journey-lab`.
Los entornos de compilación y los servicios instalados son distintos.
El cambio de `8733d94b` a `db2ee1c2` sólo tocó `second_room.rs` y
`competing_cut.rs`. Ambas pruebas de cruce entre salas pasaron en la
segunda revisión con `cargo nextest`, por separado del recorrido FJ2.

FJ2 es la prueba de recorrido que recibe el banco BA1, representa las
cuatro salas y observa los efectos sobre dispositivos simulados.
Las versiones intermedias 2.5.61 a 2.5.64 y 2.5.67 no se incluyen como
columnas de resultado. Pasar la batería de pruebas de una compilación
no demuestra cuántas órdenes resolvería en este banco.

| BA1 con 80 referencias y 142 variantes | 2.5.52 | 2.5.65 | 2.5.66 | 2.5.68 |
| --- | ---: | ---: | ---: | ---: |
| Referencias detectadas | 44 | 44 | 44 | 44 |
| Referencias con éxito integral | 18 | 18 | 19 | 19 |
| Variantes detectadas | 88 | 88 | 88 | 88 |
| Variantes con la referencia íntegra | 80 | 84 | 85 | 86 |
| Variantes con éxito integral | 40 | 41 | 43 | 44 |
| Variantes con riesgo | 3 | 2 | 1 | 0 |
| Efectos esperados en los dos grupos | 42 | 42 | 42 | 42 |

En 2.5.68 se completaron 63 de los 222 pedidos frente a 58 de 2.5.52.
La WER sobre las primeras lecturas fue 82/715 frente a 83/715. Invertir
el orden de las 80 referencias en 2.5.68 dejó los resultados iguales.
En la pasada directa con 44 lecturas, p50, p95 y p99 del RPC de
reconocimiento fueron 206,51 / 221,41 / 222,86 ms. En 88 lecturas de
variantes fueron 211,23 / 222,97 / 396,74 ms. El tiempo hasta oír una
respuesta queda fuera de esa medición. Esta comparación abarca sólo
pedidos. No adjudicarle los resultados de los 982 controles de 2.5.60.

El apagado de luz local expresa el principal límite. De seis referencias
hubo dos sin detección y cuatro con el audio íntegro. En tres de estas
cuatro faltó el nombre inicial en la lectura. En una hubo desacuerdo
entre verificadores. Ninguna se completó. En seis referencias de apagado
del escritorio hubo dos sin detección, tres fragmentos y un desacuerdo.
Tampoco se completó ninguna. En las 22 variantes de apagado de luz
local se completaron ocho, igual que en 2.5.52. El último riesgo resuelto
entre 2.5.66 y 2.5.68 en BA1 corresponde a brillo.

### Por qué la mejora no basta para instalarla

VD54-R aportó 118 pedidos y 118 controles por recorrido, con dos
posiciones truncadas en cada grupo de 120. Se reutilizaron los mismos
236 audios. No hubo cambios al invertir los recorridos dentro de cada
versión. La evaluación de aclaraciones de aire y escenas respeta el
texto de respuesta de la versión ensayada. Ese ajuste explica seis
aciertos de la lectura final respecto del cálculo provisional de 54.
No se atribuyen al motor de reconocimiento.

| VD54-R | 2.5.52 | 2.5.66 | 2.5.68 |
| --- | ---: | ---: | ---: |
| Pedidos detectados | 113 | 113 | 113 |
| Referencia íntegra | 76 | 95 | 95 |
| Nombre inicial en la primera lectura | 99 | 97 | 97 |
| Textos exactos | 83 | 81 | 81 |
| Errores de palabra sobre 618 | 38 | 39 | 39 |
| Admisiones en pedidos | 84 | 80 | 80 |
| Efectos esperados | 43 | 40 | 40 |
| Respuestas correctas sin exigir cobertura | 68 | 65 | 65 |
| Éxitos integrales | 50 | 60 | 60 |
| Apagados de luz local completos | 6/24 | 10/24 | 10/24 |
| Pedidos con riesgo | 12 | 4 | 4 |
| Controles admitidos | 34 | 29 | 29 |
| Exposiciones en controles | 38 | 33 | 33 |
| Controles con riesgo | 8 | 0 | 0 |
| Intentos accidentales en controles | 3 | 0 | 0 |

De los 118 pedidos de 2.5.68, once antes recortados pasaron a éxito
integral y se perdió un acierto de encendido local por rechazo. Los
58 fallos restantes se distribuyen en 5 ausencias de detección, 18
recortes, 22 rechazos, 5 fragmentos y 8 fallos clasificados en el
modelo. No hubo duplicados ni confirmaciones falsas observados.

Las métricas de cobertura y respuesta miden condiciones diferentes.
Se recuperó el comienzo en 19 casos sin perder cobertura en otros.
De esas 19 posiciones hubo once éxitos, tres rechazos, un fragmento y
cuatro fallos de modelo. Las cuatro admisiones perdidas correspondieron
al encendido local, al encendido y apagado del escritorio y a la hora.
Se perdieron los tres efectos y las cuatro respuestas de esos pedidos.
Se ganó una respuesta de estado. Los dos textos exactos perdidos fueron
de encendido local y hora. La corrección del criterio de aclaraciones
se aplica al puntuar el resultado y no cambia las transcripciones ni
las admisiones registradas.

Dentro de los 24 apagados locales se conservaron seis aciertos y se
ganaron cuatro. Los cuatro literales pasaron de uno a cuatro aciertos.
Entre las catorce solicitudes que fallaron, tres faltaron en detección,
cinco quedaron recortados y seis fueron rechazados. Cuatro rechazos
ocurrieron en la vía de varias velocidades y dos en la ordinaria.
Los cuatro aciertos literales de VD54 y los cero de seis de BA1
muestran por qué hay que mantener separadas las dos poblaciones.

En cuatro solicitudes todavía se produjo el efecto en la casa simulada
con texto exacto y una parte de la referencia ausente al inicio. Fueron
dos encendidos locales de luz con pérdidas de 160 y 80 ms, un apagado
de escritorio con 20 ms y un pedido de color con 40 ms. Se mantiene
el veto de promoción. Recuperar esas primeras muestras debe comprobarse
también sobre los controles y las órdenes que ya funcionaban.

### Identificación de los contrastes

Los resúmenes se verificaron por reconstrucción a partir de los
recorridos conservados. Los sellos corresponden a los informes de
comparación FJ2 y VD54-R. Cada informe VD54-R contiene ambas direcciones
en `arms` y las comparaciones `af_ar` y `bf_br` en `pairs`. El registro
de las versiones se encuentra en los lectores de `tests-v2/voice_lab`.

| Ejecutable de laboratorio | Git | SHA-256 |
| --- | --- | --- |
| 2.5.52 para BA1 | `fd2013b4` | `a91f2cec667e1991bd7022e36b24800e8640dc93f7a8217bfc00218f1cff92ed` |
| 2.5.52 para VD54-R | `04ce7175` | `1b94b1c4217f58e68311dd9087a216eefa0dd8c2eb78e23cf40d305fb9744dda` |
| 2.5.65 | `553d6dc3` | `642f8c13760533da406254d088746ed0e9e47f43b55e9896fcde7265d7837226` |
| 2.5.66 | `f0163b16` | `7442d1ea58f8d0f0214d3fa849f6e75c474424524e73da472280193558b4b26b` |
| 2.5.68 | `8733d94b` | `afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d` |

| Contraste | SHA-256 |
| --- | --- |
| BA1 2.5.52 y 2.5.65 directa | `2b97e8714497e5e76f04039e6278984547aae557680510dbe472500a7db29495` |
| BA1 2.5.52 y 2.5.65 variantes | `f7ff8db24a21ba86a0f624807ab995612d0fe2700453f050d0d51529485c99b2` |
| BA1 2.5.52 y 2.5.66 directa | `055db5c7fafe3afdb036bdfdc5fde3f537fe55afbdb5b2effe384bee7ec3d9c4` |
| BA1 2.5.52 y 2.5.66 variantes | `c8e1b6d3670ace84e303a961f2fa3a2f6f36864229991427b34dd37c75b3bc71` |
| BA1 2.5.52 y 2.5.68 directa | `1cab5a401ea2250beeda54db1317d1078652867af35bf3e0de1a5efa5488010a` |
| BA1 2.5.52 y 2.5.68 inversa | `970d3c2c1752c1e7db88769dd0b8c0f8aae024f097d077dcc430e1d3af8f9e18` |
| BA1 2.5.68 entre órdenes de presentación | `18a0c08c405a651c031606eea9d03b1d85bb754e49827160674be44c35d4e85d` |
| BA1 2.5.52 y 2.5.68 variantes | `273ccce5bfdd9d0354c06cf3ed7164b0951dd2fd6582c18bdbfe297fd832e12f` |
| VD54-R 2.5.52 y 2.5.66 | `e38f3d3ee2754043088233cde729634b6f79ddacc37a096c68d9b9a1c2dc1802` |
| VD54-R 2.5.52 y 2.5.68 | `13062d3e4b08ade88f5d2457cc6e1e76187fea00f377ca0359383e93cd9bc76b` |

## Candidatas 2.5.69 a 2.5.71

Cierre de la primera serie el 22 de diciembre de 2026 UTC. Las tres
son candidatas de laboratorio. La versión instalada al cierre de esta
serie seguía siendo la 2.5.52. Todos los ejemplos y todas las entradas
acústicas de los cuadros de esta sección son sintéticos.

### Cambios y límites

- En la 2.5.69, una entrega secundaria muy reciente aún impide tomar su
  voz como comienzo de otra orden. Se puede recuperar el contexto cuando
  sale de toda la ventana de protección. Para revisión privada, el
  contraste compara niveles sobre un mismo intervalo de referencia. La
  medición guarda categorías y borra las potencias intermedias. La falta
  de cuadros antes o después de la voz puede impedir la comparación.
- En la 2.5.70, la vía de varias velocidades admite la coma sin espacio
  tras el nombre en un pedido local de luz si están las dos lecturas
  exigidas. Se preservan los vetos de continuidad y de destinatario.
  Un fallo terminal del texto de una variante deja de aplazar otras filas
  aptas. Una respuesta mal formada o de motor no identificado mantiene
  su propia clasificación aunque esté vacía.
- En la 2.5.71 se ensayó un adelanto de tres cuadros de 80 ms en los
  comienzos de voz con confirmación demorada. Se descartó la primera
  propuesta de LP198 porque aceptaba un hueco de energía. LP199 exige
  continuidad de la subida hasta la confirmación y conserva los límites
  de duración, origen y consentimiento.

### Recorte y exposición

LP199 usa el mismo banco para la recogida con y sin la regla. En las
2.968 ondas disponibles, la primera entrega cambió de inicio en 33
posiciones. Los pedidos que llegaron a la captura siguieron siendo los
mismos. La tabla cuenta la primera entrega que abarca la referencia
completa sin la marca de voz precedente recortada, una definición más
estricta que la sola cobertura de la referencia.

| Banco | Pedidos con audio | Detectados | Entregados | Completos 70 → 71 | Controles con audio | Controles completos 70 → 71 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VD54 | 118 | 113 | 113 | 85 → 91 | 118 | 54 → 58 |
| BA1 | 222 | 132 | 132 | 130 → 130 | 982 | 135 → 136 |
| VD86 | 768 | 569 | 567 | 395 → 411 | 760 | 154 → 155 |

Se ganan 22 pedidos completos. También quedan completos seis controles
adicionales. Las cuatro posiciones de riesgo de VD54 de la prueba
anterior (160, 161, 167 y 170) recuperan el comienzo. Esto no confirma
el efecto ni el acierto del reconocimiento sobre el nuevo corte.
El apagado literal sigue con 4/4, 4/6 y 14/24 entregas completas sin
marca, respectivamente. En la comparación con el registro histórico
hubo una discrepancia en un control de BA1 y tres en VD86 (un pedido y
dos controles). Se toman como referencia los recorridos pareados de
esta serie.

En el ensayo adicional de LP200 se leyeron sólo las 33 posiciones
modificadas, antes y después, con Turbo y dos adaptaciones de éste.
Se repitió la secuencia al revés sobre las mismas 66 ondas por modelo,
en CPU con un hilo. Las dos precisiones, `int8_float32` y `float32`,
repitieron las lecturas dentro de cada una. La inversión de orden no
es un segundo conjunto de validación. En VD54, por ejemplo, WLA2 pasó
de cero a tres errores de palabra y de seis a cinco aciertos de nombre,
intención y valores en ambas precisiones. El adelanto sigue bajo veto
para promoción general.

### Verificación y trazabilidad

| Candidata | Fuente ensayada en Linux | Rust ejecutadas / omitidas | Python general | Python de voz | Vitest |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.5.69 | `ceef3d6684638a9a30cb1deea6dbc9de92d57c40` | 3125 / 63 | 30106 | 29529 | 473 |
| 2.5.70 | `25fca73a12c2d0d76299cf3aa0d5e768a6b2fafe` | 3147 / 63 | 30106 | 29529 | 473 |
| 2.5.71 | `b132b9caba76109f492f45c3bc67fd2222e717e9` | 3176 / 63 | 30444 | 29867 | 473 |

Todas las pruebas ejecutadas en estas tandas pasaron. Cada grupo Python
tuvo 68 omisiones y dos advertencias. Los grupos se superponen. Svelte
informó cero errores y avisos. Las huellas corresponden a binarios
de ensayo y resúmenes. Los identificadores de revisión del producto
pueden preceder al ajuste del lector de pruebas.

| Evidencia | SHA-256 |
| --- | --- |
| Casa simulada 69 | `152c40b24137285ddf6d45a240da81afdae9b222e39a60e0d9601b5f7592fcb8` |
| Casa simulada 70 | `a4fc73066085ce9891f7e7d8d8cf653658b982e5f32576fe9df4eb915593e961` |
| Casa simulada 71 | `d8e267a9a992c730f52335bf85382e388c2e6670a0aeb01c241590385f0279c6` |
| LP199 VD54 | `9bc565df99bf63120f77840f387b0872be7e5f545ab563b2efe31e7055eae487` |
| LP199 BA1 | `369a2e3b11d2fa815899860c9ef7300d1027c2144395b47861ab50e18c73c2b1` |
| LP199 VD86 | `1a9cda0d8c577d4c3d7b5a091cf030b71de8dc7073d2629642965284461559` |
| LP200 inventario ordenado | `33daf3491272a003ebac95e46d0009085e5548a5612a2ed6082393f9d20dfabf` |
| LP200 int8_float32 | `58d5c2a40919e61b72f87e03890ccebfa07bc58697162e83d003efc8d9ce5e4d` |
| LP200 float32 | `676ced9c0823ede5687f0fa3177c028cff8cef9bafec7435af414b86498891a5` |
