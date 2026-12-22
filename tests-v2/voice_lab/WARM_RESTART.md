# HF415 · Contexto artificial tras una discontinuidad

Propuesta de laboratorio del 22 de diciembre de 2026 UTC. No modifica
la captura. Sólo se aceptan las 104 entradas sintéticas de
[HF402](CONTINUITY_TWINS.md) y la revisión sellada
`53adc8d64795bc0f1bc1fadb69c8bad1a5ca0a95`. Los cinco pedidos y cinco
controles con voz son conocidos. Cada uno aparece ocho veces. No son
observaciones independientes.

## Motivo y contraste

En los primeros 26 cuadros de habla sin margen tras el retiro del cuadro
76, hubo cruces primarios en 14 de 20 escenas continuas y en ocho al
interrumpir. También cambiaron controles. Al dejar otros 26 cuadros antes
del habla no cambió ninguna cabeza en esa zona. Comprobar si llenar la
historia de un detector recién reiniciado con ceros recupera oportunidades
sin crear cruces adicionales en controles. Una posible ventaja se mediría
después en simulación completa, con material distinto. No se controla
la casa, no se accede a micrófonos y no se usan ejemplos privados.

## Diseño cerrado antes de medir

- Comprobar los recibos original e inverso, sus fuentes e inventario,
  modelos y muestras. Reproducir el cálculo de HF402. Exigir su acuerdo
  completo y cero infracciones del plan. Conservar su continuo como
  referencia descriptiva. El comparador principal es el interrumpido.
- Mantener la primera sesión y omisiones. Para las sesiones siguientes
  ejecutar el frontal y las dos cabezas sin prefijo, con 26 cuadros de
  ceros (candidata principal) y con 15 (exploratoria, para distinguir
  disponer de una ventana de haber estabilizado también el frontal).
  No insertar ceros en la onda archivada ni en el VAD. Medir sólo cuadros
  reales del ensayo tras el retiro, incluso los últimos ocho sin voz.
  Los ceros nunca abren un turno. Informar cualquier cruce durante el
  prefijo y excluirlo del resultado.
- Verificar los bytes de entrada mel con su solapamiento y la identidad de
  los resultados a partir de los cuadros locales 26 y 22 inclusive para
  principal y secundaria. Comprobar gemelos bit a bit. Repetir en orden
  inverso, incluidos los brazos. Una ausencia de datos o una discordancia
  fuera del período de preparación invalida el ensayo. No completar con
  ceros las puntuaciones ausentes.
- Contar por cabeza y posición los cruces ≥0,40 y ≥0,90 según corresponda,
  pérdidas y ganancias frente al reinicio simple y al continuo. Separar
  24 señales sin voz, 40 controles con voz y 40 pedidos. En voz separar
  los cuadros reales anteriores, primeros 26 desde el inicio y resto.
  Mantener separado el margen de 26 cuadros. Contar exposiciones nuevas
  por señal y por cuadro tanto en controles como antes del habla.
- Exigir para avanzar al menos tres de las seis posiciones primarias
  perdidas en el primer tramo sin margen recuperadas, sin pérdidas en
  pedidos en ese tramo ni en el diferido, en ninguna cabeza. Vetar cada
  exposición nueva de tono, control o intervalo previo frente al reinicio
  simple (incluso un cuadro adicional en una señal ya expuesta).
  No sustituir la candidata principal por la exploratoria tras ver datos.
  Distinguir los cruces de las activaciones, las transcripciones y las
  acciones. Este resultado nunca autoriza promoción a producción.
