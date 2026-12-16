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

## Contraste fijado tras la reproducción

**Propuesto, antes de programar el candidato.** El ensayo mínimo rojo de
`1eee7fa472f9fa3dacc3dfb21e607ab7edf63d05` reprodujo las tres diferencias.
El observador de `1bd713ae474791986062e362e6b5df97e1f97a10` reprodujo 12
filas sin alterar señales, contadores, publicaciones ni el observador
anterior. El SHA-256 de su registro sintético fue
`a524e1e2be05417911a4dba520d3310442d81e21ca4f928329009d90bd6ec4a2`.

- En ganancia sincronizada, cuadro 58, el rol 0 tiene voz 1,135 y cierra
  con RMS 0,02211. El rol 1 no tiene voz sostenida y su pico 0,0052
  sube a 0,03698 al cerrar. Si cede primero, ese valor impide seleccionar
  después al rol 0. Los otros dos micrófonos terminan en el cuadro 61.
- En la desconexión de la muestra 20, cuadro 39, el rol 0 se retira sin
  pares o con dos pares. El rol 1 contabiliza dos o tres pares al cerrar
  en el cuadro 64. No hubo rechazo de habla.
- En el empate de la muestra 20 los cuatro terminan en el cuadro 64, con
  la misma voz 17,714, pico 0,08942 y RMS final 0,04397.

### Política bajo prueba

Activar únicamente con el constructor explícito del laboratorio. Mantener
el orden de los cuatro controladores y todas las observaciones. El cuadro
es una barrera del simulador. No redondear el reloj real.

1. Guardar íntegro el veto original. Para un par ya medido con voz en
   una elección de tres o más micrófonos, probar dentro del mismo cuadro
   de cierre el pico en vivo de un perdedor simultáneo sin voz, cuando
   ambos se activaron en el mismo cuadro. No adelantar la contribución
   extra del RMS final que el otro orden aún desconoce. El pico en vivo
   y todo veto anterior siguen siendo vinculantes. La selección así
   conservada queda ambigua. Caducar la vista temporal en cada barrera,
   incluso vacía, y ante alta, baja, rechazo o cancelación. Comprobar que
   el veto completo vuelve a regir fuera de esa ventana.
2. Recordar hasta la siguiente barrera qué micrófono se retiró por fallo.
   Una nueva alta de otra sala afectada durante ese mismo cuadro no puede
   certificar la ubicación. Este dato solo puede añadir incertidumbre.
3. En igualdad exacta de voz positiva, confianza y cuadro de alta,
   con PCM idéntico entre los cuatro canales hasta ese cuadro de decisión,
   usar el índice fijo de entrada del simulador para seleccionar una
   única grabación ambigua. El índice es independiente del orden de
   entrega y de la rotación de roles. No elegir por nombre de sala.

Aplicar las reglas sin conocer etiqueta, muestra, rol de origen, perfil ni
desenlace de referencia. En la comparación verificar por fila los mismos
PCM, decisiones acústicas, detecciones y canales. Rechazar cambios salvo
la conservación íntegra de la otra entrega ambigua en una pérdida
demostrada, el veto de claridad por desconexión simultánea o la permutación
de dos grabaciones idénticas y ambiguas. Ninguna de estas variantes habilita
una orden ni establece que existan barreras de cuadros en casa.
