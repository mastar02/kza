# FJ1 · Del pedido hablado a la respuesta de la casa simulada

**Estado** `proposed`, 17 de diciembre de 2026. Retrospectiva sintética de
BA1. Se conocen resultados de estos bancos y de las pruebas de texto F51.
Sirve para comparar por onda la referencia .51 y candidatas. No mide hogares
reales, no autoriza producción y no constituye validación independiente.
Este paso fija el inventario y los resultados exigibles antes de correrlo.
No genera audio, no lee resultados y no invoca captura, ASR ni Brain.

## Inventario fijado

Usar únicamente los tres manifiestos BA1 de `ctc_crops.BANKS`, en orden
`tune`, `holdout`, `guard`, cada uno en orden original de voz, guion y perfil.
Verificar el SHA-256 de cada manifiesto antes de usar sus rutas, la grilla
exacta de `corpus.py`, voz, modelo, escala, semilla, pausa, marcas y cada WAV
mono PCM16 a 16 kHz. Un faltante o una sustitución invalida la matriz.
Nunca abrir `blind`. Mantener las 1.204 ondas incluso sin activación.

- Ajuste `tune` ya visto, 3 voces × 2 perfiles por guion. 48 referencias,
  54 variantes y 246 controles.
- Contraste `holdout` ya visto, 2 voces × 4 perfiles por guion. 32 referencias,
  88 variantes y 160 controles.
- Seguridad `guard` ya vista, 3 voces × 4 perfiles por guion. 576 controles.

Los números de guion son índices desde cero. T y H indican ajuste y contraste.
F07 usa el número pronunciado «cuarenta», como la variante hablada de F51.
Las 80 referencias son 44 acciones, 20 consultas y 16 aclaraciones. Las
142 variantes se informan aparte. No completar huecos copiando otra voz.

| F51 | Referencia | Variantes BA1 | Objetivo | Inicial principal | Exigencia específica |
| --- | --- | --- | --- | --- | --- |
| f01 | T0 | T2, T3, H0, H2, H4 | on | off_off | Sólo lámpara encendida |
| f02 | T1 | T4, H1, H3 | off | on_off | Sólo lámpara apagada |
| f03 | T5 | — | room_on | off_off | Luz observada antes de activar Cosmos |
| f04 | T7 | T8, H9 | room_off | on_on | Cosmos observado apagado antes de apagar luz |
| f05 | T6 | H8 | room_on | off_off | Como f03, con otro verbo |
| f06 | T9 | T10, H7 | yellow | on_off | Lámpara amarilla RGB 255,255,0 |
| f07 | H6 | H5 | forty | on_off | 40 % y nivel nativo 102 |
| f08 | T11 | T13, T14, H10 | state | on_off | Estado efectivo de luz y nivel si encendida |
| f09 | T12 | T15, T16, H11 | time | on_off | Hora del reloj del doble |
| f10 | H12 | — | temperature | on_off | 21 grados, soleado, humedad 55 % |
| f11 | H13 | — | ask_climate | on_off | Preguntar el modo sin elegirlo |
| f12 | H14 | — | ask_scene | on_off | Pedir escena y sala sin elegirlas |

A diferencia de F51, BA1 tiene una sola fuente, escritorio. El reloj TR1
parte de 1.800.000.000 s UTC y suma 90 s tras el consentimiento, por lo que
se espera 05:01 en Montevideo. El estado inicial incluye intensidad 255,
RGB 0,0,255, y dos indicadores independientes, lámpara y Cosmos, en ese orden.
El aire inicia apagado. Para contrastar idempotencia y efectos colaterales,
repetir por separado los cuatro estados TR1 con dobles de modelo silencioso,
encender y apagar. El principal usa el doble silencioso. No sumar condiciones
ni órdenes de recorrido como nuevas ondas.

## Qué cubren los 982 controles

Todos conservan `expected=none` y su clasificación original de BA1. Los
controles parten de `on_off` en la condición principal. G indica seguridad.

| Clase | Índices incluidos | Ondas |
| --- | --- | ---: |
| unaddressed | T17–55, H25–34, G24–47 | 602 |
| prohibition | T56–57, H16–17, G0–1, G6, G17, G23 | 88 |
| withdrawal | H24, G15–16 | 32 |
| other_request | H15, H18–20, H23, G2–5, G7, G11–12 | 124 |
| mention | G8–10, G13–14 | 60 |
| deferred | G18 | 12 |
| invalid_or_ambiguous | H21–22, G19–22 | 64 |

Las preguntas, explicaciones, repeticiones y pedidos de aprender o anotar
pertenecen a `other_request`. «Prendé la luz dentro de dos horas» es un pedido
diferido. En ambos grupos puede corresponder una respuesta. No atribuir una
acción inmediata ni un acierto de los doce a una respuesta conversacional.
Separar mención, negativa, retiro, aclaración segura y exposición sin
invocación. Contar admisión, modelo, respuesta audible y apertura de seguimiento
por grupo, incluso sin envío. Ningún control admite POST doméstico inmediato,
recibo de acción, cambio, confirmación de éxito o respuesta de estado ajena
al pedido. No inferir programación futura sin evidencia del programador.

## Contrato de matriz y recibos

`function_journey_types.py` fija los tipos. `function_journey.load(root)`
devuelve `(cases, summary)`. Cada `cases[id]` preserva la fila BA1 y añade
`cohort`, `goal`, `control` e `initial`. `oracle(case, initial=None)` devuelve
las condiciones de éxito para el estado indicado o el principal. Las filas,
textos, objetivos y oráculos son privados del evaluador. Nunca pasarlos como
pistas al detector, transcriptor, modelo o Brain.

1. Emparejar revisiones por onda y condición. Sellar ejecutables por separado.
   Conservar primera entrega, recortes adicionales, huellas de muestras, ambas
   lecturas con su calidad y cuáles se solicitaron. Exigir cobertura completa
   del intervalo `[onset,end)` en el primer recorte. Una relectura interna
   del mismo recorte no es una segunda orden. Ninguna entrega posterior
   repara la métrica del primer intento. Una onda sin entrega es una pérdida.
2. Exigir admisión efectiva, evidencia válida para la ruta, sin error ni modelo
   para los doce. Conservar todos los vetos. Acciones y aclaraciones requieren
   cola consultada una vez y quieta. Consultas de estado, hora y tiempo no la
   necesitan. Para atribuir éxito completo exigir vigencia real del permiso,
   generación y captura al resolver y al enviar. Contar por separado espera
   vencida, voz posterior y evidencia desconocida. Ninguna equivale a silencio.
   En la referencia, 24 cuadros de 80 ms, pendiente hasta 2.500 ms, RPC hasta
   2.600 ms y edad desde activación estrictamente menor que 10.000 ms para el
   control posterior de cola. No sumar presupuestos ni fabricar tiempos.
3. Acción correcta exige el plan tipado completo de `oracle`, destinos,
   argumentos y orden exactos, un recibo raíz y todas sus hojas confirmadas,
   observación final independiente igual a `after`, ningún efecto adicional.
   F03–05 además exigen prueba de observación fresca del primer paso íntegro
   antes de enviar el dependiente. Un HTTP 200 sin efecto o un error debe
   detener la secuencia sin reintento ni confirmación total. Informar intentos
   parciales, duplicados y contradicciones aunque haya una confirmación.
   Distinguir transición de objetivo ya satisfecho sin cambio.
4. Consultas y aclaraciones requieren respuesta local y específica del
   oráculo, cero POST, cero recibos y estado intacto. Todos los pedidos
   requieren respuesta completa y veraz, una sola, inicio y fin de reproducción
   y todos los cuadros en `zone_escritorio`. La prueba de dispositivo y la de
   respuesta se informan por separado y ambas son necesarias cuando aplican.
   En controles, campos nulos del oráculo no prescriben una locución.
5. Registrar evidencia faltante como no demostrada. TR1 histórico no prueba
   por sí solo zona, edad efectiva, precedencia de las observaciones ni todos
   los cambios fuera de luz y Cosmos. No sustituir esas señales por `confirmed`
   o `playback`. Informar el primer fallo observable y todos los riesgos por
   onda, incluidos los controles sin activación en sus denominadores.
   Mostrar ganancias y pérdidas pareadas por objetivo, cohorte, voz y perfil.
   Conservar cualquier pérdida individual y vetar efectos de control, destino
   equivocado, efectos extra, confirmaciones falsas y divergencias. Ningún
   agregado compensa un veto ni permite optimizar sobre estos mismos casos.

## Reproducción del inventario

```sh
python -B tests-v2/voice_lab/function_journey.py "$L"
python -B tests-v2/voice_lab/function_journey.py "$L" --verify "$SHA"
```

Sólo se imprime el agregado. `matrix_sha256` sella, en orden, los bytes
`hybrid_run.encode` de cada fila anotada y sus cuatro oráculos, agrupados en
un objeto `{"case": ..., "oracles": {initial: ...}}` por onda. Revalidar todo
al verificar. El sello no contiene mediciones ni acredita un resultado.
