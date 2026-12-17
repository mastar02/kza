# Evaluación de la invocación y del sentido de la orden

17 de diciembre de 2026 UTC. Ensayos sintéticos en Linux, fuera de los
servicios. **Ninguno de los prototipos WN2 a WN7 cumple las condiciones
de promoción**. Referencias generadas, con voces y guiones conocidos.
No se abrió la reserva ciega. No hubo consultas a la casa, identificación
de hablantes ni exportación de muestras de la instalación.

## Una oportunidad temprana

En [WN1](WAKE_SEQUENCE.md) se midió si había tiempo para leer un solo
prefijo. De las 1.152 ondas de BA15, el disparo ordinario ya tenía
preferencia en 344. Se vetaron 63 inicios y quedaron 745 oportunidades,
730 a tiempo y 15 tardías. Entre 102 pedidos previamente ausentes, hubo
95 oportunidades a tiempo, dos tardías, tres vetos y dos prioridades de
la ruta ordinaria. De los siete apagados literales de luz ausentes, cinco
ofrecían esa oportunidad limpia, uno llegaba tarde y en otro ya había
un cruce ordinario. La disponibilidad de un tramo no acredita que se
pueda distinguir el verbo.

En la única decisión fijada a 0,95, el [lector secuencial con
CTC](WAKE_SEQUENCE_CTC.md) se abstuvo en las 1.152 ondas. La
[supervisión por posición](WAKE_DENSE.md) dio una sola propuesta,
sobre un control. Ninguno recuperó un apagado ausente. Se verificaron
las réplicas y la equivalencia de los prefijos leídos hasta la decisión.
No se eligió un nuevo umbral después de observar el resultado.

[WN4](WAKE_ADDRESS.md) estudió sólo si se hablaba al asistente con un
umbral de 0,99. La variante con [aumento](WAKE_ADDRESS_AUGMENT.md) se
compara con el ajuste original. Se mantuvo [WN4-V2](WAKE_ADDRESS_HELD.md)
con las ondas largas y sus ausencias. El primer intento de crear ese
banco se interrumpió antes de puntuarlo por un límite de duración.
Las categorías que figuran debajo son subconjuntos, no sumandos.

| Banco y ajuste | Invocaciones en pedidos | Apagados literales | De los siete ausentes | Invocaciones en frases sin destinatario |
| --- | ---: | ---: | ---: | ---: |
| BA15 original | 128/192 | 10/16 | 4/7 | 18/576 |
| BA15 aumentado | 128/192 | 10/16 | 4/7 | 22/576 |
| WN4-V2 original | 0/64 | 0/8 | No aplica | 0/192 |
| WN4-V2 aumentado | 1/64 | 0/8 | No aplica | 1/192 |

Los 4/7 son cruces del detector de invocación. No prueban que se oyera
el verbo ni que el asistente pudiera completar el pedido. Tampoco se
puede valorar la seguridad del banco nuevo si el lector se abstiene en
todas las entradas.

## Esperar el final sin suponer que se conoce

[WN5](WAKE_COMPLETE.md) y [WN6](WAKE_POSTERIOR.md) compararon una red
sobre bandas mel y una red sobre emisiones de un reconocedor español de
caracteres. Usaron la [misma primera ventana](WAKE_COMPLETE_WINDOW.md),
la misma guarda y el umbral inclusivo 0,99 para proponer encender, apagar
o abstenerse. El ajuste sintético utilizó [otros destinos y
expresiones](WAKE_COMPLETE_BANK.md). Se comprobaron dos extracciones y
dos ajustes, con 7.884 ventanas cerradas de ajuste y evaluación interna.
No se reutilizó un informe de orden directo para generar el inverso.

Un acierto requiere el sentido correcto y cobertura de la orden completa.
No comprueba objeto, permiso, envío o confirmación. Una exposición es
cualquier propuesta en un control. En la tabla siguiente los controles
**incluyen** los pedidos de otro tipo. En la evaluación de FJ1 se
informan por separado. No sumar bancos ni comparar porcentajes de tareas
distintas.

| Banco y condición de invocación | Aciertos WN5 | Aciertos WN6 | Expuestos WN5 | Expuestos WN6 |
| --- | ---: | ---: | ---: | ---: |
| BA15 sin WN4 | 45/128 | 61/128 | 1/1.024 | 23/1.024 |
| BA15 con WN4 original | 43/128 | 61/128 | 1/1.024 | 8/1.024 |
| BA15 con WN4 aumentado | 43/128 | 60/128 | 1/1.024 | 8/1.024 |
| WN4-V2 sin WN4 | 0/32 | 11/32 | 0/352 | 6/352 |
| WN4-V2 con WN4 original | 0/32 | 0/32 | 0/352 | 0/352 |
| WN4-V2 con WN4 aumentado | 0/32 | 0/32 | 0/352 | 0/352 |

Sin WN4, en BA15 hubo 20 ganancias y cuatro pérdidas individuales.
De 16 apagados literales se pasó de tres a ocho. Dos de los ocho estaban
entre los siete ausentes de la ruta histórica y uno entre los cinco con
oportunidad limpia. No hubo inversión del sentido en los 128 objetivos.
Un pedido de otro tipo quedó expuesto en cada banco con WN6 solo.
Exigir también WN4 redujo las exposiciones en BA15 pero eliminó los once
aciertos de WN4-V2.

## Transferencia al recorrido de la casa sintética

[WN7](WAKE_JOURNEY.md) aplicó los dos modelos sin WN4 a las 1.204 ondas
de FJ1. No se exigió el disparo de la implementación instalada. Se
cerraron 1.099 ventanas. Las otras 105 permanecen en el denominador. Se
reconstruyeron las decisiones dos veces y se mantuvieron los resultados
en ambos sentidos.

| Resultado por onda | WN5 | WN6 |
| --- | ---: | ---: |
| Sentido correcto con cobertura | 43/110 | 65/110 |
| De ellos, apagado local literal | 1/6 | 6/6 |
| Propuestas en otros pedidos | 1/112 | 7/112 |
| Propuestas en controles | 3/982 | 39/982 |
| De ellas, con cobertura incompleta | 0 | 2 |

Hubo 26 ganancias y cuatro pérdidas. Las 39 exposiciones se repartieron
entre 14 entradas inválidas o ambiguas, 14 de otra petición dentro de los
controles, cinco aplazamientos, cuatro retractaciones y dos menciones.
Los dos recortes incompletos cuentan dentro de las 39. Para esta prueba
la autoridad doméstica de ambos modelos es nula. El 6/6 no es una tasa
de detección en casa ni una prueba de ejecución.

## Coste y comprobación

Tiempo transcurrido por etapa de CPU en ms en la primera
réplica, con dos hilos. Es una medición en el servidor compartido. La
extracción de emisiones y la inferencia posterior tienen el mismo
denominador. La guarda espera audio adicional antes de empezar. No sumar
percentiles ni confundir estas medidas con la latencia de un servicio.

| Banco y etapa | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| BA15 y WN4-V2, extracción | 1.468 | 240,19 | 373,22 | 457,92 |
| BA15 y WN4-V2, red | 1.468 | 1,80 | 2,30 | 2,96 |
| FJ1, extracción | 1.099 | 203,76 | 437,15 | 551,44 |
| FJ1, red | 1.099 | 1,71 | 2,28 | 2,74 |

La extracción en sentido inverso tuvo p95 de 365,14 y 430,26 ms,
respectivamente. Máximo residente de los procesos de evaluación directa
e inversa en KiB, 3.501.656 y 3.499.292 en WN6, 3.474.588 y 3.475.508 en
WN7. La verificación posterior de ambas réplicas llevó 25 min 2,76 s y
23 min 43,78 s. El rechazo de las candidatas se reprodujo sin discrepancia
en las decisiones.

Las instrucciones y versiones de los insumos están en los protocolos
enlazados. Identificadores de las ejecuciones locales y huellas SHA-256
de sus informes, en orden directo e inverso cuando corresponde. Los
tiempos y el orden de ejecución pueden alterar la huella del archivo.
La comparación reconstruye la parte científica de cada réplica.

- `rc52wn1a1`
  `0aaf17409d0518727fb1e66f0b0192b6abb7e10e1be3091792ee4d39efa0c355`
- `rc52wn2s1`
  `c719d526fb8d9e69f84b72af9008936e9d135ce5c6802084da020870f8be300d`
  `4e2d2f5233703d21cecf44470b8ef3138b7bbcfb3cab229e3a5cb2cb860ba152`
- `rc52wn3s1`
  `f278cd4ea14ed2bb65a9b34d026764cc485d61bdd9fe2c2330029610d3d79d93`
  `a2c22bfa04f51b8144a112ccfca95193311617846d687699c75235e2d05d9e83`
- `rc53wn4s2`
  `481c83e824f2ed102bf3c703176080ece76df1fa9d485cf9cbb62f660aedcf18`
  `ee5b55af382762e59063a3f6eec331e1206279f91940f1498913e6ec524a9042`
- `rc53wn5s1`
  `ab18592ffa96dff824108d8a14b99a5da08fc0f229fa7c13672c66ab22573467`
  `b485fdd6a36f8db2fd921fd127a2c32736020306fb525ef0072c52fc1320cb05`
- `rc53wn6s1`
  `7885c105fbd30b7fff06cb04bad2f9fa2e88cb41ea91134f9524f2ef09abd334`
  `955fdd931d5727b578fd971b9610a00ce97bc9868442d2c99d1cfd068fd8af69`
- `rc53wn7s1`
  `5656c46af1bf84047268f33ff654afef3aee86018fd51743cf1ed1fe729ebeeb`
  `b8c9c262c7f7127125bcf66bae8e084aa4486b5aa678457b1982184dbbaa8779`

## Relectura de las mismas órdenes con Turbo y caracteres

El 17 de diciembre de 2026 se comprobó la transferencia en BA15
(1.152 ondas), WN4-V2 (384) y FJ1 (1.204). Se evaluaron 2.567 ventanas.
Las 173 sin cierre siguen en el denominador. Se usaron dos recorridos
opuestos, con reproducción de los resultados por onda y comprobación
de los índices y pesos. Hay 270 pedidos pertinentes para el **sentido**
de un interruptor. Las propuestas en otros pedidos o controles se cuentan
como exposiciones. No se otorgó autoridad doméstica a ninguna propuesta.
Los guiones y resultados de estos bancos eran conocidos.

[WN8](WAKE_ENCODER.md) cambia el origen de la representación de WN5 por
el codificador de Turbo, cuyos parámetros se mantienen fijos. [WN11](WAKE_CONSENSUS_RUN.md)
combina decisiones ya emitidas sobre cada onda. [WN12](WAKE_EVENTS_RUN.md)
enseña a distinguir la secuencia de nombre, verbo y final de una orden
en la misma representación de Turbo. Ni el diagnóstico de 540 ventanas
ni las 2.740 ondas de transferencia se usaron para el gradiente.
El ajuste de los verificadores WN8 y WN12 usó 7.344 ventanas.

| Regla | Sentido correcto con cobertura / 270 | Exposiciones | Propuestas sin cobertura completa |
| --- | ---: | ---: | ---: |
| WN5, espectro | 88 | 5 | 0 |
| WN6, caracteres | 137 | 75 | 2 |
| WN8, Turbo | 147 | 93 | 2 |
| WN11, mayoría de los tres | 121 | 36 | 0 |
| WN11, unanimidad | 80 | 4 | 0 |
| WN11, acuerdo de WN6 y WN8 | 116 | 35 | 0 |
| WN11, acuerdo anterior y masa de fórmula de 0,01 | 33 | 1 | 0 |
| WN11, acuerdo anterior y masa de fórmula de 0,1 | 31 | 0 | 0 |
| WN12, sucesos ordenados | 129 | 55 | 1 |

Los dos últimos filtros de WN11 son diagnósticos restringidos a fórmulas.
El que dio cero exposiciones conservó 31 aciertos de 270 y careció de
aciertos en WN4-V2. En el criterio principal de WN11, acuerdo de WN6 y
WN8, los apagados locales literales pasaron de 8 a 7 sobre 16 en BA15
y de 6 a 4 sobre 6 en FJ1 respecto de WN6. WN12 sumó 41 aciertos netos
frente a WN5. También perdió apagados completos y produjo 55 exposiciones.
Se descartan las tres alternativas. Las columnas de riesgo pueden
solaparse y no representan acciones físicas ni falsos positivos por hora.

El coste del clasificador sobre matrices disponibles, en ms p50 / p95 /
p99, fue 1,25 / 2,22 / 2,83 y 1,12 / 1,72 / 2,17 en WN8. En WN12 fue
1,16 / 2,07 / 2,72 y 1,22 / 2,23 / 2,93. Excluye la extracción de la
representación, la detección y el tiempo hasta el cierre. Los procesos
de reconstrucción incluyeron los bancos de ajuste en memoria. Los dos
recorridos de WN8 llegaron a 8.841.764 y 8.840.160 KiB de RSS.
Las cifras equivalentes de WN12 fueron 8.844.912 y 8.823.828 KiB.

## Pedir además el objeto y la fórmula completa

[WN9](WAKE_LITERAL_TRANSFER.md) sumó la masa de todos los caminos de
caracteres de cuatro mandatos. Exigir 0,01 de masa y más de cuatro veces
la suma de las tres alternativas produjo 21 aciertos íntegros de 64 en
BA15 y 15 de 30 en FJ1. Para apagar la luz en particular hubo 3 de 16
y 2 de 6. Hubo una propuesta en un control de nombre confundible de
BA15, incluso al exigir el mismo sentido en WN6. Con 0,1 se observaron
19 y 13 aciertos íntegros sin propuestas fuera del conjunto literal.
WN4-V2 no contiene pedidos literales. El cálculo de masas sobre las
matrices ya disponibles dio 0,72 / 1,20 / 1,51 ms en el primer recorrido.
Se descarta como autorización.

[WN10](PRIVATE_LITERAL.md) lleva esa comparación al motor de revisión
privada en CPU. Se compararon dos veces 2.567 ventanas de laboratorio
con ONNX Runtime 1.32 frente a la referencia 1.24. La reproducción de
la versión nueva fue estable. La [deriva entre entornos](PRIVATE_LITERAL_DRIFT.md)
afectó tres ondas de FJ1 lejanas. A 0,0001 se perdió un encendido de
luz y se incorporó uno de escritorio aunque la cifra total siguió en 55.
Un apagado de luz pasó de 0,0133979 a 0,0094057. Superó el primer piso,
pero dejó de alcanzar el segundo. A 0,1 hubo 32 en ambos entornos sobre
las mismas ondas. No atribuir equivalencia a todos los niveles.

[WN13](LITERAL_DELIVERY_SCORE.md) vuelve a cambiar la entrada. Cuenta las
primeras entregas operativas de BA15, incluyendo las ondas no entregadas,
y requiere **objeto, sentido y cobertura** en las 64 órdenes literales
de las 1.152 ondas. Se reconstruyeron las 521 ventanas diferentes de los
brazos de BA15. No se puede comparar el numerador de esta tabla con el
de una ventana WN9 sin exigir publicación.

| Lector sobre el brazo ordinario | Aciertos / 64 | Ganados / perdidos frente a Turbo | Apagar luz / 16 | Propuestas en controles |
| --- | ---: | ---: | ---: | ---: |
| Turbo histórico | 13 | 0 / 0 | 2 | 0 |
| WN10 a 0,1 | 18 | 8 / 3 | 3 | 0 |
| WLA1 | 33 | 20 / 0 | 8 | 9 |
| WLA2 | 31 | 18 / 0 | 7 | 9 |
| Acuerdo de WN10 a 0,0001 con ambos ajustes y vetos | 17 | 4 / 0 | 2 | 0 |
| Acuerdo de WN10 a 0,1 con ambos ajustes y vetos | 13 | 3 / 3 | 2 | 0 |

La última fila era la primaria. Hubo pérdidas individuales sin una mejora
de apagado local. En el brazo de observación pasó de 20 a 16 aciertos y
en el de descarte de 15 a 15, también con pérdidas. Los dos sentidos
coincidieron. En el lector WN10 completo en CPU hubo 486 abstenciones
y 35 propuestas en las 521 ventanas. La primera carga demoró 1.630,00
y 1.596,30 ms. En caliente se midieron 390,73 / 546,93 / 608,28 y
387,32 / 553,80 / 632,12 ms. Ninguna lectura en caliente superó 900 ms.
Los sellos validan los artefactos de cada corrida y la reproducción de
las decisiones. Los tiempos y RSS son observaciones de cada proceso.

## Recibos sintéticos de la segunda serie

| Campaña | SHA-256 de ida y vuelta o informe conjunto |
| --- | --- |
| rc53wn8s1 | `8d9e33363f7b08d8ada9f5cd32ddbf3b71b57088fcc17bf400ef28bee7f0d2a4`<br>`98f31d77e44384ba06947d5c4f75620c852aa338aca66f0caef3c14bdc4bfe69` |
| rc53wn9s1 | `0c2eea2dd189cc92645adc38bc89c2a401a4bdda70c4159ca0b75934e3745c43`<br>`826199c60217e108a0647452a9f6f38c3041a377e62abedaa030b5eac68d6071` |
| rc53wn10r1 | `34958e2ca119391269539b64136b4cea98b1daf4336284da4e26f98b491c78c8`<br>`ce0a1459e97c38b6bac994eeaadddc5281e818bc3f63490371586aa4be60e315` |
| WN10-E | `5c35e89ba8b7346860cafbd174fcae23bb516cddad1d1f50d8e9eb1f12fec2f1` |
| rc53wn11s1 | `f2df3b28f10188b68f7630e520bf8519caee67a8f3b50bc288dccfa81abc3be7` |
| rc53wn12s1 | `eaf1aa726b479461a1a4371e813e524a4e980775d2a67ea346bac4d73df4bbb9`<br>`943ee138d2ccdf1d6a5ea9f846f02a009f8daf95819aac7595139de8a598f4bf` |
| rc53wn13r1 | `1eb86fb5fcc1f8519e792049258079638de809fe791462f354865e420f400cde`<br>`cc1e788349820fdc39c5263dcedf63f33053ee8c919da4dbc1ff1faa7cb871dc` |
| rc53wn13a1 | `f3a0bf7cf5299269e76120531f97af406243dc4c4c683bd6c22fd7a5f9301b47` |
