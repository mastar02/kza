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
