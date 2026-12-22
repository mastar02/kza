# RV461 · Afinidad de la segunda lectura en CPU

Ensayo propuesto el 22 de diciembre de 2026 UTC a partir de
`67e047867f7f9d8b31d2403ce51bd3baf30fd46d`. Sólo las 24 posiciones
sintéticas de RT55, 12 pedidos y 12 controles, con el trabajador del
árbol de prueba. Sin grabaciones, servidores de la casa, GPU ni acciones.

## Pregunta

¿Compartir un grupo de caché al ejecutar WLA1 reduce la interferencia
sobre la lectura original? En [RV416](PRIORITY_REVIEW.md) las medianas
de incremento caliente fueron 225 y 176 ms con prioridad 13, y 304 y
248 ms con 19. Una lectura literal faltante en frío vetó la candidata.
Esta vez se mantiene 13 en ambos brazos. No mezclar esas mediciones
históricas con las actuales. La carga del servidor y la versión del
trabajador pueden haber cambiado.

## Método

Aplicar [RV394](PARALLEL_REVIEW.md) con el plazo nativo RV410 y los
criterios de RV416. Congelar los mismos pesos, entradas, orden de las
parejas y validación de RPC. En A se lee el original. En B se agrega
WLA1 en CPU con cuatro hilos y sin espera de cola. La segunda réplica
invierte posiciones y orden A/B. Correr en procesos nuevos control 1,
local 1, local 2 y control 2, en ese orden y sin solaparlos. Conservar
las cuatro huellas externas y verificarlas de nuevo antes de comparar.
Publicar el resumen de la comparación sólo con las cuatro verificadas.
Repetir únicamente ante fallo técnico identificado y documentarlo.

Control con máscara completa 0 a 47. En el otro brazo limitar sólo al
cargador temporal de WLA1 y al lector adjunto a los procesadores lógicos
18 a 21, cuatro núcleos físicos de una misma caché L3 en este servidor.
Comprobar la topología antes de empezar. El proceso que sirve REVIEW
y el hilo principal conservan sus máscaras. No modificar afinidades de
servicios instalados. Verificar antes y después de la carga dos censos
estables de prioridad y afinidad. Exigir al menos un hilo nuevo con la
máscara y prioridad previstas, ninguna pérdida o cambio de los previos
y la salida del cargador. Auditar el lector antes y después de cada
lectura y comprobar el recuento al terminar. El censo observa hilos
en momentos discretos. No identifica parentesco, exclusividad de un
núcleo ni el lugar donde el planificador ejecutó cada operación.

## Criterios previos

Conservar todos los vetos de RV394, RV410 y RV416, incluida la pérdida
de lectores, alteraciones de resultados, falta de margen, tardanza,
residuos y divergencia respecto de RV377. Informar coste en frío y en
caliente, tiempo de pared, CPU y memoria máxima. Sólo el veto por el
límite de incremento caliente puede estar presente en el control para
seguir comparando. Cada réplica local debe mejorar estrictamente la
mediana caliente de las diferencias B menos A de su control en el mismo
sentido y no superar 500 ms. Confirmar 24 lecturas coincidentes entre
réplicas de cada brazo. Una sola divergencia o falta de observación
impide recomendar el cambio. No extrapolar a uso diario, ajustar a
partir de estos controles ni activar esta lectura en casa.
