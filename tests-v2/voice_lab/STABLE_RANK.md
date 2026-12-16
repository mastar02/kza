# Estabilidad de la publicación al permutar los micrófonos

## Prerregistro

**Propuesto.** 16 de diciembre de 2026 UTC. Base
`1788bbc20c68c44abec88ef780c497961c17feeb`. Solo síntesis local y la
opción de laboratorio `voice-lab`, solicitada en la prueba. No habilita
promoción, localización nueva ni órdenes. No modificar producción, el
detector, los umbrales de voz ni las condiciones de rescate.

### Casos y explicaciones que se van a contrastar

El ensayo [de retardos con observador](DELAY_WITNESS.md) reveló cambios al
invertir la entrega de cada cuadro, con las mismas puntuaciones y las
mismas señales. El identificador de alta solo deshace empates después de
comparar ganador previo, nivel y confianza. Ese criterio por sí solo no
explica una publicación que desaparece o cambia de claridad sin cambiar de
sala. Reproducir cada mecanismo por separado en el árbitro.

- **Pérdida en ganancia.** En la muestra 27, brazo `primary`, perfiles
  `gain_1111`, `gain_1102` y `gain_1120`, en las cuatro rotaciones se
  publica una vez el rol 0 ambiguo o ceden los cuatro. Contrastar si el
  cierre incorpora un RMS final mayor que el pico conocido por los
  competidores. Un micrófono sin voz sostenida puede entonces pasar de
  no vetar a vetar al líder. Separar este mecanismo de una actualización
  normal de señal, una retirada, un empate, una reserva o una decisión
  de otro servicio. Control con RMS final ya cubierto por el pico.
- **Desconexión.** En las muestras 20 y 24, brazo `all_p12`, se publica
  el rol 1 con o sin incertidumbre. Comprobar si la pérdida del rol 0 al
  final del cuadro 39 coincide con el alta de los roles 1 y 3. Medir el
  número de pares que hereda cada alta antes y después de la baja. Control
  con pérdida en un cuadro anterior. Una avería no acredita silencio.
- **Empate.** Con las cuatro señales iguales y pruebas explícitas con voz
  sostenida e idéntica confianza, invertir altas y cierres. Si hay empate
  exacto dentro de un cuadro, una selección estable de la grabación
  debe seguir siendo ambigua. El nombre o slot de la sala jamás demuestra
  dónde está el hablante. Controles con distinta confianza, distinta voz
  y empate en cuadros diferentes.

### Evidencia y criterio de rechazo

Congelar como referencias externas los informes de los planes de retardo
(`432350f9dc0309b7e7bf14f745d2ec7c027113588d0f2a6a5f3b30c200908e58`)
y del observador (`ff07a28b0cca43719499a5c7b0935c5bce942710988ae17da2e5b5a018bebb6c`).
Usar el mismo transporte sintético verificado, las mismas decisiones ONNX,
barreras e inversión de orden. Primero observar sin intervenir. Para
discriminar las hipótesis bastan los cinco casos anteriores sin rotación
y un empate de la muestra 20 en `all_p12`, en ambos órdenes. Registrar
los límites por número de cuadro del simulador, sin equiparar el instante
de ejecución de los hilos al instante de muestreo físico.

Si la reproducción confirma una causa, fijar por escrito el alcance de
cada candidato antes de medirlo. Solo se permite utilizar datos del cuadro
actual o anterior. No etiquetar una grabación ambigua como clara ni
desempatar de otro modo sucesos de cuadros distintos. No descartar
publicaciones válidas para simular estabilidad. Una variante que conserve
una diferencia de firma queda refutada para ese caso.

En la validación completa conservar las 6.960 cronologías por brazo y los
controles. Comparar por fila y por orden la firma de publicación (sala,
ambigua, individual y recuperada), las pérdidas y los duplicados. Bloquear
si aparece una publicación múltiple, un claro erróneo nuevo, un cambio
fuera del caso demostrado o una dependencia del orden. Separar diferencias
antes y después del veto externo de persistencia. Las rotaciones no son
nuevas voces y los cuadros sincronizados del simulador no demuestran
sincronía de hardware. Estos casos ya se observaron, no son una prueba ciega.
