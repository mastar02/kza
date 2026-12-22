# WK366 · El segundo detector bajo los controles del escritorio

Prueba sintética propuesta el 22 de diciembre de 2026 UTC. El contraste
de [WK334](LOST_DELIVERY.md) partía de una entrega primaria favorable.
En [WK352](LOST_SWITCH.md) diez conmutaciones recuperables coincidían
entre WLA1 y Cohere. Falta saber si llegan al destino al exigir los
controles de una entrega secundaria. Ambos resultados pertenecen a
los mismos ejemplos de desarrollo. Ninguna reserva se presenta como
ciega ni autoriza a cambiar permisos, detector o umbral.

## Población y fuentes

Conservar las 1.204 ondas de BA1, las 131 posiciones con cierre y las
117 publicaciones adicionales de P12, sin inventar lecturas para los 14
controles cancelados. Estos últimos se mantienen como exposición sin
medir en todos los brazos. Sólo 57 pedidos y 60 controles tienen un
segundo lector y una publicación de tipo 5 que se puede verificar en
las dos cadenas. Para cada posición usar la primera de H90 contrastada
con la publicación subordinada de BA1 y el mismo intervalo de WK314.
Vincular por identificador, hash de onda, muestras, orden y contenido,
incluidos los textos vacíos. Rechazar cualquier cruce de recibos. La
referencia, su partición, el tiempo de la frase y su resultado no pueden
elegir el recorte, el valor de confianza, el motor ni un reintento.

| Evidencia | SHA-256 |
| --- | --- |
| Lecturas de WK314 | `9d81d07cce0f3db27211308d0f63a728f1259a1d0568bad1290e71fd2be0dd0b` |
| WK334 sobre 2.5.81 | `7c295ebc8f3c36d4c82b80d8009a456fc367118b90ffada94e108317c5a91b44` |
| Reproducción WK345 | `4acf300cfd0749fb914079fc678f3ba9445d5d769e30611205eba5b76609bbfd` |
| Fórmulas WK352 | `802a2711c26b4b599346bb8ead52974509d70b5dca5e9d8cfcfcba662297720f` |
| Simulador FT63 de 2.5.81 | `d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9` |

## Única ruta y comparaciones

- Abrir una casa simulada nueva de FT63 con la configuración del
  escritorio en `6f5b40bb0336b8fb02f9acfe421ee48e657244c2`. Respetar
  el estado inicial FJ1 de cada caso. Modelo conversacional simulado
  en silencio. No usar contactos de la instalación ni audio privado.
  El simulador recibe muestras nulas de la longitud exacta. Se mide
  la respuesta a los metadatos y a lecturas programadas.
- Tomar `kind`, puntuación del detector, RMS de decisión, indicador
  de disparo único, inicio cortado y estado de cola del recorte H90.
  Exigir la prueba de independencia de BA1 y su firma sin la latencia
  volátil. Un único origen en esta simulación. H90 no proporciona un
  reloj absoluto de publicación. Modelar la detección al completar 24
  cuadros previos y el cuadro del disparo, 2.000 ms desde el comienzo
  del recorte. Modelar la entrega a los 240 ms de su final. La edad de
  disparo es la duración menos 2.000 más 240 ms. La cota de inicio usa
  la duración más 240 ms. Son supuestos del ensayo, sin medir colas ni
  certificar que se cumplen plazos. Mostrar aparte los tiempos de los
  verificadores y las posiciones que superan 1.800 ms.
- Para la lectura principal utilizar por separado base, WLA1 y WLA2 con
  las confianzas originales de WK314, sin pistas. Programar sólo esa
  lectura. Una nueva solicitud de texto sin respuesta queda como tal.
  Verificador independiente fijo en cada lote. Comparar Parakeet del
  recorte H90, Cohere y Nano según SV1. No pueden rellenarse entre sí.
  Los testigos están registrados una sola vez. Invertir el orden de
  motores y muestras en la vuelta, con los recibos inversos de WK314.
  Preparar los 18 lotes completos antes de invocar al doble. Reabrir
  las salidas validadas sin volver a inferir.
- Comparación principal WLA1 y Cohere frente a base y Parakeet. Los
  otros siete cruces separan el efecto de cada lector. Aplicar los
  criterios FT63 y la aclaración PJ87 de 2.5.81. F09 sólo mide la
  forma de la respuesta. Registrar propuestas exactas de conmutación de
  WK352 en la misma posición, cotejadas con el resultado de Brain.
  No cambiar la admisión con ese dato.

## Criterio previo

Contar onda por onda, una sola vez, los dos sentidos. Separar ajuste,
reserva, guardia, referencia, variante, F02 de referencia y variante,
acciones, consultas y controles. Distinguir ingreso, rechazo, contactos,
efecto y respuesta acertados, texto ausente o discrepante y evidencia
insuficiente. Exigir un acierto íntegro y a tiempo de la misma posición
en ambas pasadas. Comparar recuperaciones y pérdidas frente al par
base y Parakeet. Vetar si se pierde un acierto, no hay ganancia en F02
literal o no se ganan cinco referencias. Un control admitido o respondido,
un efecto indebido, destino o sentido erróneo, resultado contradictorio,
duplicado, confirmación falsa, solicitud sin cubrir, deriva, dependencia
de respuesta del modelo, evidencia insuficiente con actuación o lectura
fuera del plazo del verificador también impiden avanzar. Los 14 controles
cancelados carecen de medición. Ninguna combinación habilita la ejecución
en la casa, aunque superara la criba. Un candidato sin vetos necesitaría
validación con nuevas voces, señal continua y activaciones simultáneas.
