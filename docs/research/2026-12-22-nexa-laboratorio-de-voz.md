# Nexa en KZA · márgenes de voz y selección de micrófono

22 de diciembre de 2026 UTC. Continúa la [serie hasta 2.5.71](2026-12-19-nexa-laboratorio-de-voz.md#candidatas-2569-a-2571).
Estas pruebas usaron exclusivamente señales sintéticas y dobles locales.
Los sellos identifican resultados verificados fuera de Git. No habilitan
el control de dispositivos. La versión instalada durante estos ensayos
era 2.5.52.

## Cuánto audio conviene conservar antes del comienzo detectado

La pregunta de [LP206](../../tests-v2/voice_lab/EDGE_MARGIN.md) es si
hace falta adelantar el comienzo los 240 ms completos de LP199. A veces
el material anterior altera el texto aunque la referencia ya quepa.
La población incluye sólo las 33 posiciones cuyo comienzo cambió en
[LP200](../../tests-v2/voice_lab/EDGE_READS.md). Incluye controles y casos ya
examinados. Cada posición conserva el mismo final y la misma onda.
S0 corresponde al comienzo de 2.5.70. S1, S2 y S3 suman uno, dos y tres
cuadros, respectivamente. Se mantuvo la señal cuantificada de 16 kHz.
Los cortes intermedios se derivaron en el laboratorio. Falta verificar
que el flujo de captura real produzca los mismos límites.

### Resultado en CPU

Se probaron Turbo base y las adaptaciones WLA1 y
[WLA2](../../tests-v2/voice_lab/WHISPER_CONTRAST.md) en un hilo de CPU.
Cada precisión se midió en ambos sentidos. Se invirtió el orden de los
lectores y el de las ondas. No hubo cambios de resultado entre sentidos.
Cada número de la tabla de WLA2 es el mismo en `int8_float32` y
`float32`. Las columnas de cada bloque siguen el orden S0, S1, S2, S3.

| Banco | Posiciones | Referencia completa | Textos exactos | Errores de palabra | Propuestas del intérprete |
| --- | ---: | --- | --- | --- | --- |
| BA1 | 2 | 0 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 4 / 4 / 4 / 4 | 0 / 0 / 0 / 0 |
| VD54 | 10 | 0 / 8 / 10 / 10 | 10 / 10 / 10 / 9 | 0 / 0 / 0 / 3 | 6 / 6 / 6 / 5 |
| VD86 | 21 | 0 / 12 / 17 / 17 | 13 / 13 / 14 / 13 | 15 / 15 / 14 / 15 | 7 / 7 / 7 / 7 |

Un texto exacto puede provenir de una frase recortada. En VD54, WLA2
logró diez textos exactos sin cubrir ningún intervalo completo con S0.
Con S2 mantuvo los diez textos y cubrió diez intervalos. S3 pasó de cero
a tres errores de palabra y perdió una propuesta. En VD86 tanto S2
como S3 dejaron cuatro posiciones incompletas.

Con WLA2, S2 conservó los 28 intervalos que cubría S3 y evitó introducir
una regresión en ambos formatos. Turbo base con S2 tuvo seis errores de
palabra en VD54 en el primer formato y cinco en el segundo, frente a
cuatro de S0 en ambos. WLA1 con S2 tuvo tres y cero, respectivamente.
Sólo WLA2 con S2 superó los criterios relativos del protocolo en ambos
formatos. La siguiente prueba es medir esta hipótesis en GPU.

Persiste una propuesta en un control de VD86 y hay una pérdida de marca
de seguridad con WLA2 en todos los márgenes. En S2 todavía hay una
propuesta con cobertura parcial. Son recuentos que pueden solaparse.
El intérprete inerte de FT58 permite medir estas exposiciones sin
ejecutarlas. No corresponde habilitar WLA2 como autoridad de acción.

### Reproducción de LP206

1. Usar los inventarios, manifiestos y modelos de LP200 según su
   [protocolo](../../tests-v2/voice_lab/EDGE_READS.md). Conservar ambos
   órdenes. La vía de comparación se ejecuta sin CUDA.
2. Con `edge_margin` reconstruir las posiciones comunes mediante los
   inicios de los extremos y obtener los seis informes por precisión.
   Conservar las huellas de las 66 ondas interiores. Usar la misma
   precisión y el mismo binario de interpretación en los dos extremos.
3. Ejecutar `edge_compare` con los sellos exterior e interior, verificar
   el resultado con `--verify` y revisar por separado los grupos,
   cambios de orden, vetos de cobertura y de lector.

| Elemento | Identificador |
| --- | --- |
| Lector de los contrastes | `9410f8eadcf01800f558e68317acb0b9e24969b9` |
| Inventario interior | `e2c6ee76c187260fedac9cfb78e6f98d54724014802d5df759fbae9f2dd19498` |
| Intérprete inerte | `3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed` |
| Contraste int8_float32 | `dfbdfff11c1e1d632f012ea3cc0d585a091a830e2d6c6c423e671f65e29d373a` |
| Contraste float32 | `b2bda79378438f7be6a603e720ab1d3cf3ab35c0ec0ed9bf8f5cf5b7465dd333` |

## Cuánta independencia hay entre dos lectores de español

WK232 comparó las salidas intermedias de CTC español y RNN-T en los
102 prefijos de pedido del banco de ajuste. Se usaron las mismas
ventanas de 1,6 s. Las salidas de las capas 7, 12 y 16 coincidieron
elemento por elemento en los 102 casos. La diferencia absoluta máxima
fue cero en las tres capas. Dos comprobadores de nombre basados en esas
mismas representaciones no aportarían dos observaciones independientes
en esta población.

La comparación no incluye los decodificadores finales. Tampoco permite
concluir qué motor es más rápido. Los grafos instrumentados devuelven
distinta cantidad de salidas y se recorrieron en un orden fijo. Este
ensayo sirve para elegir un único prefijo al entrenar un candidato.
La reserva y la prueba de extremo a extremo siguen siendo necesarias.

El ensayo se reproduce con `python -m spanish_window_equivalence RAÍZ`
y su opción `--verify SELLO` sobre el entorno y banco fijados por el
[lector](../../tests-v2/voice_lab/spanish_window_equivalence.py).

| Elemento | Identificador |
| --- | --- |
| Lector | `ff460d470d8564d90527fd0681d768e0b8ef90f3` |
| Huella de activaciones de cada grafo | `2667d3931464c2e3dd413a4f21d3ef32af4f6c51617fdff7493dcab965721fe6` |
| Informe verificado | `66de4d0623b0201f4b136b4a9d26fc36e511e866f46ecdce370fd74f39bfd46c` |

## Dos detectores locales que no pasan la prueba de transferencia

Ensayos sintéticos del 22 de diciembre de 2026 UTC. P12 es la sonda
acústica de doce cuadros. Un aviso sólo indica el primer cruce del
detector. Incluso la cuenta de avisos oportunos incluye situaciones en
que el sistema posterior podría rechazar la orden. No sirve como tasa
de éxito doméstico ni como estimación de falsos positivos por hora.

### Cabeza temporal WK233

Se ajustó una cabeza sobre la representación de voz con 1.548 señales
y se comparó con P12. Se aplicó la misma receta en ambos órdenes y se
verificaron los contadores por pares. La unión toma el primer aviso
de cualquiera. La intersección espera los dos. El cálculo caliente
tuvo un p95 máximo de 48 ms entre las dos pasadas, además de los 1.200 ms
de señal que necesita la cabeza.

| Pedidos sintéticos | P12 | Temporal | Unión | Intersección |
| --- | ---: | ---: | ---: | ---: |
| Ajuste, 102 | 98 | 92 | 101 | 89 |
| Reserva, 120 | 90 | 45 | 90 | 45 |
| HF2, 192 | 100 | 42 | 100 | 42 |
| WN4-V2, 64 directos | 38 | 15 | 38 | 15 |

La unión agregó tres aciertos de ajuste. En reserva, HF2 y WN4-V2 no
ganó ninguno. En los 320 controles de HF2 aumentó de 82 a 83 avisos,
incluido un rival fonético nuevo. Se descartó la combinación. Los
criterios y el límite de tiempo se fijaron antes de mirar esos paneles
en [WK233](../../tests-v2/voice_lab/TEMPORAL_TRANSFER.md).

### Alineación segmental WK269

Se ajustó el [detector segmental](../../tests-v2/voice_lab/SEGMENTAL_NAME.md)
con 2.916 señales, dejando 324 fuera del ajuste y de la calibración. A
margen cero cruzaron los 648 pedidos evaluados fuera de su pliegue, junto
a 658 de 972 controles. Estos últimos fueron 285 rivales, 189 citas y 184
frases sin nombre. El corte calibrado de 169,823843 dejó cero cruces
en ambas poblaciones. El cero de controles al fijar el corte no mide
generalización.

Las dos pasadas y una verificación que recalculó ambas confirmaron el
descarte del detector y de su unión con P12. Con el corte fijado, el
detector segmental no emitió avisos sobre BA1, HF2, WN4-V2 ni la reserva
de 324. En BA1, P12 registró 188 avisos oportunos sobre 222 pedidos y
238 avisos sobre 982 controles. Sus seis avisos en el apagado literal
de ajuste no prueban que se haya conservado la frase. Ningún brazo
habilita el control de una luz.

## Comparación de filtros en el mismo intervalo

En [HF211](../../tests-v2/voice_lab/DSP_SPEECH.md) se conservaron las
32 ofertas de intervalos y se leyeron 54 señales distintas en CPU con
Turbo y sus adaptaciones WLA1 y WLA2. Se invirtió el orden de señales y
lectores. No hubo diferencias de lectura al invertirlos.

En el grupo de diez pedidos de `bed` cuyos intervalos se eligieron con
Speex a −12 dB, volver a leer con WebRTC 1 cambió los aciertos exactos de
WLA1 de 7 a 9 y los de WLA2 de 7 a 8 en ambas precisiones. Para Turbo en
float32 cayeron de 6 a 4. Con WLA1 persistieron tres propuestas sobre voz
parcial. Hubo exposición de controles y cortes nominales. Se descartaron
los tres lectores como justificación para cambiar el filtro. Los conteos
de distintos tratamientos del mismo pedido no se suman.

## Coste de una segunda lectura con la misma codificación

[CP225](../../tests-v2/voice_lab/FEATURE_BUDGET.md) comparó 22 recortes
sintéticos distintos de LP200, con 1.143.040 muestras en total. Se
conservó el contexto completo del codificador. En las parejas, WLA2
reutilizó la salida de Turbo. La ejecución mixta pasó esa representación
de la GPU a la CPU. Los relojes incluyen preparación y transferencia en
la pareja, excluyen carga de pesos, colas y respuesta de la casa.

| Modo | p50 / p95 / p99 directo, ms | p50 / p95 / p99 inverso, ms |
| --- | ---: | ---: |
| Turbo solo, GPU | 198 / 377 / 379 | 199 / 386 / 388 |
| WLA2 solo, GPU | 190 / 371 / 480 | 190 / 372 / 379 |
| Turbo y WLA2 en CPU | 3.791 / 3.980 / 3.987 | 3.756 / 3.891 / 3.898 |
| Turbo en GPU y WLA2 en CPU | 367 / 536 / 541 | 358 / 535 / 539 |

La pareja mixta conservó las palabras de ambas lecturas GPU. Frente a
WLA2 en GPU cambió el texto sin normalizar en 2 de 22 recortes y las
puntuaciones en los 22. En CPU sola, la lectura inicial cambió las
palabras en 2 de 22 frente a Turbo en GPU. La mediana del coste adicional
de la segunda lectura mixta fue 157 ms en orden directo y 149 ms en el
inverso. Son mediciones exploratorias con pocos recortes seleccionados
por longitud y cambio del inicio. La pareja comparte pesos de origen y
representación. Su acuerdo no basta para validar la invocación. Queda
descartada la equivalencia de puntuaciones para reutilizar los umbrales.

## Reproducción con los inventarios originales

Usar los checkouts de productor y los pesos locales fijados en cada
protocolo, con sus manifiestos externos y una raíz privada. Los sellos
siguientes corresponden al resumen de cada ejecución. Verificar los
informes publicados con `--verify` antes de compararlos. Los recorridos
con reloj conservan la primera medición al volver a verificar. No se
publican ondas, lecturas individuales ni modelos.

| Ensayo | Ejecutor o evaluador | SHA-256 |
| --- | --- | --- |
| WK233 directo | `7bf4a3c0a0f8cd9c6b90cd77aa7c9e952f89ff6c` | `82bf17dcfb03edb8fdb32e1adf17059ed5aa015a8f7035aa1389b43e1e990e54` |
| WK233 inverso | mismo ejecutor | `2d3ab0d02f961442a7e582ff61c0f82a2a2dc81d03fbfa003fe2f35874becf1f` |
| [WK269](../../tests-v2/voice_lab/SEGMENTAL_TRANSFER.md) | `a62fbeb1608ec1852e97f928510c976ca5a5a9b2` | `4fc41ea62c4c8f7f8c1d0b2a274729b21cebb11ee4c5f0f447bd7a0cd6ac1eaf` |
| HF211 int8_float32 | `6d65de1934319882df320c3a9363de0ea6a8f214` | `1ed8fc633914d375c32eb58918cca07c4874097988a6488e1bf85c27f3d466ae` |
| HF211 float32 | mismo ejecutor | `b3d1043c456824b3d1b940943de6b56385ec5aa0e08f6307038f239d096537ff` |
| CP225 | `f62c31dfee46af169a6a2e79c79bf1307d44b42d` | `e45f1a70d38d0b73590ce449b0564536dca6706d58560626b97cada25b51c32a` |

Para CP225 la adquisición corresponde al productor
`21cba3b94b12298f68ebf5309ecb959bfb299d02`. El verificador complementario
de WK233 se ejecutó desde `4b3c754d868926ae6f91a30c5a8311815e98fad9` sin
reescribir los informes. La comprobación de [LP236](../../tests-v2/voice_lab/EDGE_GPU.md)
también conserva el historial original. Se cotejaron los 22 módulos de
los inventarios anteriores. Los 21 comunes conservan la huella de
conjunto `952d2c58b4412bac26256db1b203c33227d23a36fa582ef8fe1a1bf54fb0681d`.
Sólo cambió `resume_cpu.py` con la incorporación de CP225. La verificación
reconoce ambas revisiones completas. No se exime ningún archivo de la
comprobación de procedencia.

## De la activación al efecto en una casa simulada

En [WT190](../../tests-v2/voice_lab/ADAPTED_CAPTURE.md) se cambió el
reconocedor de comandos del recorrido basado en 2.5.68 y se conservaron
los demás pasos. La referencia es Turbo dentro del mismo montaje.
Las dos adaptaciones WLA proceden de Turbo. Su acuerdo no representa
dos verificadores independientes. Cada columna de texto es condicional
a las entregas. Los aciertos incluyen respuestas a consultas y requieren
la cadena completa del simulador. Los efectos cuentan cambios simulados.
No se suman ambas medidas.

| Banco y lector | Detectadas | Íntegras | Texto exacto | Nombre al inicio | Errores / palabras | Admitidas | Efectos | Aciertos | Riesgo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 referencias, base | 44 | 44 | 23 | 30 | 34/194 | 24 | 11 | 19 | 0 |
| WLA1 | 44 | 44 | 42 | 44 | 4/194 | 37 | 18 | 33 | 0 |
| WLA2 | 44 | 44 | 40 | 43 | 5/194 | 36 | 18 | 33 | 0 |
| 142 variantes, base | 88 | 86 | 49 | 58 | 48/521 | 50 | 31 | 44 | 0 |
| WLA1 | 88 | 86 | 84 | 88 | 5/521 | 77 | 49 | 69 | 1 |
| WLA2 | 88 | 86 | 77 | 80 | 11/521 | 69 | 48 | 63 | 2 |

En los seis apagados locales de referencia los aciertos pasan de cero
a tres y cuatro. En las 22 variantes F02 pasan de ocho a doce en ambas
adaptaciones. Ningún lector puede recuperar las 36 referencias sin
entrega. El coste del RPC sobre las 44 entregas, en p50, p95 y p99 de
la ida, fue de 207,33 / 219,82 / 224,49 ms con base, 206,48 / 222,35 /
226,89 con WLA1 y 205,92 / 220,96 / 228,81 con WLA2. El reloj del RPC
excluye el tiempo de captura, la espera anterior y la acción. Al invertir
la ejecución de referencias no cambió el dictamen de ninguna posición
para el mismo lector.

En variantes se vetaron los dos candidatos en la ida. WLA1 aceptó una
posición F02 con comienzo incompleto. WLA2 también presentó un riesgo
en F04 (apagado de habitación) y perdió un acierto anterior. No se observaron acciones
accidentales, duplicados ni confirmaciones falsas en estas tablas.
El veto detuvo la ampliación a los 982 controles. Por eso esta prueba
no permite estimar activaciones accidentales por hora. La simulación
separada del detector y las lecturas de control de otros ensayos tienen
poblaciones y recorridos distintos.

## Qué aporta el inicio acústico a tres escalas

[WK276](../../tests-v2/voice_lab/EARLY_TOKEN.md) conservó 324 posiciones
para reserva y utilizó 2.916 para ajuste. Cada cifra de la tabla indica
un cruce a tiempo en BA1. P12 es la sonda previa, fuera de la ruta de
autorización. Los conjuntos se superponen.

| Grupo | Ondas | P12 | Tres escalas | Unión |
| --- | ---: | ---: | ---: | ---: |
| Pedidos | 222 | 188 | 14 | 189 |
| Referencias | 80 | 68 | 3 | 69 |
| F02 | 28 | 24 | 2 | 24 |
| Apagado literal | 6 | 6 | 1 | 6 |
| Controles | 982 | 238 | 12 | 248 |
| Controles sin nombre | 602 | 15 | 10 | 25 |

La unión añade una referencia y diez cruces de control sin nombre.
El apagado no mejora. Las dos opciones quedan vetadas también en HF2
y WN4. En HF2 la unión agrega tanto pedidos como rivales fonéticos y
menciones que no son órdenes. Los cruces no miden autorizaciones.

## Cuándo dos lectores se equivocan juntos

En [WT277](../../tests-v2/voice_lab/NATIVE_SWITCH.md) se exigió la misma
primera entrega de VD54 en FT97 y en el banco de revisores. Entre 240
posiciones hubo cuatro fallos de síntesis y 198 entregas nativas,
99 íntegras y 99 parciales. Hubo 85 entregas en 120 controles. En F02
llegaron 21 de 24, sólo nueve íntegras. De cuatro literales llegó una
íntegra. Se exigió acuerdo con la propuesta tipada en ambos sentidos.

- Turbo produjo cuatro aciertos estables F01 o F02 y cinco riesgos.
  WLA2 produjo cinco aciertos estables y diez riesgos. Exigir ambos
  conservó los cuatro de Turbo y los cinco riesgos, incluido un control.
- Al exigir WLA2 y Q17 se mantuvo un acierto adicional de apagado en
  evaluación. También hubo siete riesgos, tres en controles. Exigir
  WLA2 y CTC español dejó cero aciertos. El puente con Nano eliminó los
  riesgos observados a costa de perder un acierto estable.
- Ninguna pareja con Cohere, CTC español, Nano, Q17 o RNN-T superó todos
  los vetos. Son propuestas para encender o apagar una luz local en una
  simulación aislada. El oráculo mantuvo el veto de ejecución.

## Audio anterior, relleno y tiempo de cálculo

[LP284](../../tests-v2/voice_lab/SOFT_ATTACK.md) ensayó márgenes de 80,
160 y 240 ms en las mismas posiciones modificadas. En BA1, 80 ms dejó
dos frases aún incompletas. Con 160 y 240 ms ambas pasaron a completas.
En VD86 bastaron 80 ms para la única posición afectada. En VD54 no
cambió ninguna. No hubo diferencias por recorrido. El único cambio de
errores de palabra en estas posiciones fue una reducción de uno en
WLA2 con precisión simple sobre BA1. Los extremos de la prueba cuentan
sólo tres posiciones. Superar este filtro habilita otra prueba.

[LP288](../../tests-v2/voice_lab/RESIDUAL_READS.md) adelantó las
entregas largas lo que cabía dentro de cuatro segundos. Con
`int8_float32` la cobertura pasó de 15 a 20 en 22 posiciones. Turbo
agregó dos errores de palabra en BA1. WLA1 perdió un texto exacto en
VD54 y WLA2 uno en VD86. Se vetaron los tres lectores. Las dos
direcciones produjeron las mismas palabras.

[CP289](../../tests-v2/voice_lab/SILENT_PADDING.md) y
[CP290](../../tests-v2/voice_lab/SILENT_OUTCOMES.md) compararon los
mismos 22 recortes de 11 posiciones, con cuatro hilos de CPU y un
proceso nuevo por columna. Cada celda cuenta errores de palabra sobre
102 palabras. Las inserciones permiten superar el denominador.

| Lector | 3.000 pasos | 1.500 | 800 | 500 |
| --- | ---: | ---: | ---: | ---: |
| Turbo | 28 | 35 | 80 | 127 |
| WLA1 | 18 | 31 | 40 | 154 |
| WLA2 | 22 | 27 | 46 | 85 |

Acortar sólo columnas verificadas de silencio al final de las
características cambió lecturas en los nueve contrastes. Aun con 1.500
pasos, WLA2 perdió dos aciertos individuales frente a la
columna de 3.000. Se descartaron las nueve sustituciones. El ahorro de
cómputo no justifica introducir esas pérdidas.

## Sellos de las comparaciones anteriores

Cada fila corresponde al SHA-256 de un informe sintético reproducido
fuera de Git. Los protocolos vinculados fijan el productor de cada
inventario y los contratos del lector. Los sellos de ida y vuelta son
controles de repetición.

| Ensayo | Evaluador | SHA-256 |
| --- | --- | --- |
| WT190 base y WLA1 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `c4b9bcf6aade643ce9a2f3e56b57b27ed289c4cae54bb93a2c10a123057fbb48` |
| WT190 base y WLA2 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `894add40bbb88931cc959c4f3986454d0003d2ba4db741e893ce87c429fc1c1d` |
| WT190 repetición base | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `c0b644f84da49b93e1ad91923ad22cd01984eb17a6e8cac46ab8d37e55d7bc29` |
| WT190 repetición WLA1 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `afc245fcc4e28f8eb16720bda4a3191d8c26a8e59b9a4b3d70746835ea8a8c50` |
| WT190 repetición WLA2 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `38dc958ab7531d799307826c3dcc0a6cdad0e5a40a422de33bdbd295b15f864a` |
| WT190 variantes WLA1 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `f6771b394b4a04fcb2d39873b48680d5e77ba9d7c7d94ab1ffaddacd7ef79baa` |
| WT190 variantes WLA2 | `59bbe51e8eccfbf045614b6190a2fea98e35c421` | `a08c28aadb686e4f933c15fc4824c698c92b3df88c43823d915513872ac7f670` |
| WK276 | `5bdbf8adc1ddf3857b1c51474a4ef147e928238b` | `96674fceb138c468dcbbc91401a0419a4e8d16eb810fba82799d4f5cd60cdb35` |
| WT277 VD54 | `2d99e0521a9cd6be9f1b64952e69714715d37bb6` | `698c201ea66cd1ab5c4accac8943f4c5a6fe0fd07b95a70081d5d0b6228fecff` |
| LP284 int8_float32 | `86dab59606950edba3626da7f04f3f21b8e77f1e` | `1e8734a2301fbca4e35318c82271a14db26fe9d97345e6ddca825023175ef31e` |
| LP284 float32 | `86dab59606950edba3626da7f04f3f21b8e77f1e` | `83367a86ea5095e7662707efcca09464a41b6e4aa990d3640be17d98e342db09` |
| LP288 int8_float32 | `47aa3c68e0158af62c765690a7b5722eb8daa250` | `4f4bb6ba9b024b04dbdcafd97976c813f3efe50101e7d0d2f08803621fe7d1f5` |
| CP290 | `35296c2d2bf5daa5e8a4a4a757fe7c07e1787795` | `b9d2fa1e4929b2204ee3b5c755935d735cfaae2aff3627b3f80edde1f8d00996` |
