# AR378 · Cuando sólo despierta el micrófono distante

Protocolo de desarrollo del 22 de diciembre de 2026 UTC. Sólo señales
sintéticas y casas simuladas. Mantener los permisos y los vetos de
las acciones domésticas. No hay reasignación de órdenes
ni un segundo envío. La pregunta es si se justifica **pedir la sala**.

## Por qué repetir

En [AR369](ARRAY_ADMISSION.md), una misma fuente de apagado local,
mezclada de tres formas, despertó sólo en el tercer rol. El primer rol
era el origen conocido. Al elegir directamente la sala ganadora,
los tres lectores produjeron efectos en un destino equivocado. Usar
la transcripción simultánea de otra sala no lo corrigió.

La [objeción AR228](ARRAY_OBJECTION.md) detectó esos casos, pero en
[AR231](ARRAY_RESERVE.md) objetó también algunas elecciones correctas
al variar el ruido independientemente de la ganancia. Es plausible que
**un** rival muy amplificado produzca el conflicto. Se estudia exigir
coincidencia de **dos** rivales distintos en vez de un máximo único.
Las fuentes y los resultados anteriores son conocidos. Ambas colecciones
son de desarrollo para esta hipótesis nueva.

## Antes de medir

| Artefacto sintético | SHA-256 |
| --- | --- |
| Contrato de AR369 | `1d14addf2ccc7cf2430b06240aeeaab55a800466e4ffeb03b71a25e98b33a22f` |
| Capturas repetidas | `3035d4c30e7e8882520a5ed32b4253b50a03b11462b329d68228954f92040723` |
| Señales y lecturas | `0da9d4ac4ab34f20bc180f8a9b80deafd601d2430fbbf8922e1b51ea6b27b54d` |
| Índice de la casa | `c361d3b8ebe84766d140ac260c02385c291657e1ea6440025fb4b324003e104e` |
| Objeción de AR228 | `6122be4c4d2925760daabdfd0236bd428f0fda3c1ed9adb30c65e60e747406f6` |
| Reserva de AR231 | `4bccb864cfa70a75bf9bf06a8fc88610e63cc11a9f8613a3034394ce2d7538e7` |

Releer las huellas del inventario, trayectorias, intervalos y diagnósticos
de ambos bancos. En AR369 verificar las doce tiras completas, la versión
del simulador y las funciones de recuento, y repetir la construcción del
índice anterior con su misma revisión. Se fijan las lecturas base, WLA1
y WLA2 en los dos sentidos. La comparación es sobre el **ganador**.
No consultar el texto ni el destino para producir una objeción.

## Hipótesis falsable

Mantener las condiciones de ámbito, ventana y umbral de AR228. Primera
publicación primaria única y clara, no recuperada ni marcada como
recortada. Reloj W del primer cruce de la primaria en el ganador. El
intervalo de observación sigue siendo W−15 a W+3 inclusive. Reutilizar
las ternas de señal, sostén de voz, p20 y aritmética F32 de AR228.
La falta de evidencia no es un voto. Recalcular primero la objeción
simple y exigir igualdad con los resultados anteriores.

Para la nueva marca sólo se consideran rivales **sin cruce de 0,40
hasta W+3 inclusive**. No usar su actividad futura para retirar un
conflicto. Exigir una misma terna sostenida de la ganadora y dos
ternas rivales de dos salas diferentes. Las tres deben compartir
al menos un cuadro de 80 ms. Para que una terna rival cuente, debe
alcanzar simultáneamente los máximos absoluto y relativo de las
ternas de la ganadora, **cada uno** multiplicado por raíz de dos,
con el mismo redondeo de AR228. Ni sumar ternas de una sola sala
ni combinar un nivel alto con la ventaja relativa de otra terna.
En paralelo medir una variante de ablación con idéntico reloj y
una sola terna rival. La candidata principal es la de dos rivales.

Medir también si faltan muestras del intervalo en el momento del
primer envío modelado. El ensayo usa relojes de mezclas alineadas,
no demuestra que los cuatro canales reales entreguen todos esos
cuadros a tiempo. La marca no concede certeza, no convierte una
atribución dudosa en clara, no activa el reconocimiento y no dirige
la orden al supuesto origen. La ausencia de objeción no prueba
procedencia. No usar el acuerdo como autorización de un dispositivo.

## Contrastes y decisiones

1. Evaluar todas las posiciones de AR226 en los dos órdenes. Separar
   204 pedidos, 492 controles, apagado implícito, los otros pedidos
   implícitos, explícitos y consultas. Contar cada mezcla una vez.
   Informar las objeciones a la sala de origen, a otra sala y en empate.
   Desglosar diferencias al invertir la llegada. El subconjunto crítico
   son las tres mezclas del único apagado en otra sala.
2. Repetir en las 11.200 cronologías de AR231 con todas las ganancias,
   ecos, posiciones, desfases y controles. Separar giro cero de cambios
   al girar o invertir el orden. No combinar las réplicas como si
   fueran nuevas voces. No atribuir a una marca el efecto de una acción.
3. Para la prueba de casa repetir los cruces de AR369 de los tres
   ganadores, conservando todos los pedidos sin publicación. En cada
   publicación objetada marcar origen ambiguo y retirar la etiqueta
   de fuente única. Mantener la sala, la grabación y todo el resto del
   mensaje. Conservar los indicadores originales de evidencia al juzgar
   los aciertos preexistentes. Contrastar de nuevo reproducción, acciones
   implícitas, aclaraciones, contactos, controles, pérdidas, efectos sin
   verificar y estabilidad al invertir orden. Contar por separado
   aclaración y acierto. Conservar todos los vetos de AR369.
4. Una sola objeción a un acierto local en cualquier serie, una pérdida
   de efecto correcto o aparición de riesgo, control expuesto, efecto
   incompleto, autorización ampliada o duplicado obliga a descartar la
   variante. También se descarta si no corrige los tres efectos locales
   en destino equivocado. La existencia de otros errores permanece
   visible. Incluso si se satisface esta condición sólo se habilita un
   ensayo en material distinto y una prueba de viabilidad temporal.
   No estimar disponibilidad, precisión real ni tiempo de respuesta.
