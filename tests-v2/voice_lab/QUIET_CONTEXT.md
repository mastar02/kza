# QD9 · Contexto de una apertura sin voz que vence

## Propuesta de laboratorio del 16 de diciembre de 2026 UTC

QD7 y su repetición QD8 conservan 24 recortes tardíos sin marca frente a
100 posiciones de pedido. Las 24 pérdidas ocurren al entrar la voz en
los cuadros 31 o 32 después de la apertura débil. La actividad de Silero
puede demorarse respecto de la subida de nivel. Esta propuesta nace
después de observar esas pérdidas. El contraste es de desarrollo.

Probar si se puede recuperar el borde de voz en el intervalo en que lo
habría conservado la ventana ordinaria de 15 cuadros. Comparar A, captura
de QD7, B, candidata 2.5.38, y C, esta modificación experimental en una
copia de B. C no se instala. No aplicar el resultado a un canal continuo
sin repetir con señales independientes, hablantes alternados, citas,
correcciones, disputas y más de un dispositivo.

## Protocolo previo a implementar C

* Mantener intactos el modelo, el estado de detección y los tiempos de
  apertura y cierre. La primera captura tiene que terminar en rechazo por
  falta de voz exactamente en el cuadro 32. Una entrega, una disputa en
  espera, reproducción, otro permiso, una lectura incompleta del reloj o
  una discontinuidad invalidan el contexto. No modificar el verificador,
  la elección de sala, los controles de sesión ni el veto de LP3.
* Exigir disparo con VAD menor de 0,20, nivel positivo hasta 0,004 y
  15 cuadros previos sin voto de voz. En los 30 cuadros siguientes exigir
  nivel positivo hasta 0,004 y VAD por debajo de 0,50. El último de los
  dos cuadros restantes debe alcanzar RMS de 0,006. Guardar únicamente
  esos dos cuadros y sus posiciones, nunca el resto de la captura vieja.
* Permitir una sola ocasión al inicio de una primaria nueva, independiente
  y contigua en la misma sala. Requerir voz posterior en el prefijo
  ordinario, cabida de los dos cuadros dentro de sus 15 y el prefijo sin
  recorte. Al incluirlos, conservar el origen real y excluir las dos tramas
  del cálculo de nivel de la elección. El audio no puede crear una nueva
  detección, quitar una marca de corte ni contar como evidencia de cierre.
* Ejecutar las mismas 612 ondas, exigir identidad de las 136.683
  observaciones de actividad y de los resultados de detección. Comparar
  primero entregas e intervalos de PCM, después dos lecturas y los recibos
  de la casa simulada. Usar las tres sugerencias del modelo por separado.
  Contrastar los pedidos íntegros, apagados completos, respuestas, cambios
  de destino, duplicados y consecuencias sobre controles.
* Descartar si se altera un recorte irrelevante, si aparece una entrega,
  una nueva exposición de control o un efecto incorrecto, o si la mejora
  de geometría no recupera ningún apagado. Un resultado favorable solo
  habilita seguir en el laboratorio. La ausencia de voz en el primer
  intervalo no es una etiqueta fiable de lo dicho.

## Revisión del 16 de diciembre tras C

C, en `293b8e39`, reprodujo el resultado de B sin cambiar entregas. La
traza sintética de dos posiciones del primer apagado muestra que exigía
que los 15 cuadros llegaran hasta el origen de un búfer de 24. No se
armó el mecanismo. El contraste D observará la continuidad de los cuadros
realmente usados, con los mismos permisos, reloj y controles descritos
para C. Para un segundo prefijo de 14 cuadros se probará conservar solo
el último cuando el penúltimo siga dentro del criterio de fondo de los
primeros 30. Si entró voz antes no se recuperará un borde parcial. Debe
seguir cabiendo todo el contexto en los 15 cuadros ordinarios. Los
criterios de descarte de C se mantienen. No es una propuesta de release.

## Resultado del 16 de diciembre y reproducción

Se descartó D según el criterio previo. De los 100 pedidos con tono
pasaron de 64 a 88 los que llegaron íntegros, pero siguieron acertando
14. En los 20 apagados el recorte íntegro pasó de 12 a 20, sin un solo
acierto. Se sumaron 12 admisiones con llamada al modelo. De los 100
controles se publicaron 16 y se admitieron tres, sin efectos. Las tres
sugerencias dieron el mismo resultado de efectos. No son mediciones de
la casa ni estimaciones de frecuencia de uso.

Para volver a medir, separar el checkout de laboratorio `c7cd1b83`
del de producto. Activar `NEXA_LAB_QUIET_CONTEXT=1` solo en la prueba
de captura simulada de ese commit, conservar los insumos de los cuatro
brazos e inspeccionar las decisiones con el evaluador `3db3c1ba`.
Se retiraron los cambios a Audio y su prueba de captura experimental.
El manifiesto sellado de la puntuación reproducida dos veces es
`4003c0e13b7ee7263e47104d66944ac3a067664bbf6df2b67a49114aa5f25461`.
