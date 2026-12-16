# Inicio de voz en el borde del historial

## Contraste propuesto antes de modificar captura

16 de diciembre de 2026 UTC. Base `b2ab0be05e55a04da6f85e11f436a82487df615c`.
Se investiga la pérdida de un bloque en el inicio de un nombre tardío.
Las hipótesis nacieron de cuatro efectos en recortes parciales del banco
de pares de ajuste. Sus cuerpos sintéticos pierden 960 muestras al inicio
(60 ms). Tres proceden de la misma grabación con pausas distintas. Sus
lecturas coinciden con la referencia. No se ha demostrado un error de
transcripción ni de destino por esa pérdida.

- Mantener sin alteración los umbrales, el detector, la verificación, la
  sesión y la forma de decidir el final. Comparar el recorte habitual y
  una extensión de exactamente un cuadro de 80 ms. No acortar nunca. El
  inicio en las métricas de nivel y de arbitraje será siempre el anterior.
- Solo probar en el camino primario cuando los 15 cuadros habituales
  ya empiezan con al menos cuatro cuadros seguidos marcados como voz y
  la regla de extensión previa no se aplicó. Exigir el historial completo
  con reloj continuo, sin actividad de reproducción ni interrupción,
  sin seguimiento y sin marcas de habla recortada. Exigir los cuatro
  cuadros anteriores al que se añadiría sin voz, con energía positiva
  por debajo del límite de fondo habitual. El cuadro nuevo aún no tiene
  marca de voz y debe superar tanto dos veces el piso como 0,003 RMS.
  No extender si ya hay un indicio de frase anterior. Conservar las
  restricciones de revisión sobre el audio realmente incorporado.
- Volver a pasar la captura nativa con las probabilidades congeladas de
  Silero y activación. Comparar las tres tandas registradas (`tune`,
  `guard`, `holdout`) en condiciones habituales y reproducir los 360 pares
  con cuadros de 80 ms, consulta de cola temprana y tardía. Mantener
  intacta la reserva ciega. Verificar los pares por huellas y posición.
- Comparar primero duración, cobertura de ambas frases, principio y final,
  decisión de cola a 250 ms y entrega. Cualquier clip añadido, perdido,
  mezclado con otro cuerpo por el cambio, marca de corte eliminada,
  activación nueva o alteración de arbitraje requiere bloquear el cambio.
  Auditar también las discrepancias de reloj con la referencia anterior.
- Transcribir los recortes modificados por la misma receta sin vocabulario,
  en orden alternado, y contrastar efectos, destinos y reentregas en la
  casa simulada cuando sean comparables. Una nueva inversión, acción
  incorrecta, efecto sobre un control o pérdida de un acierto bloquea la
  promoción. Preservar los criterios de seguridad de la versión de
  referencia. Una mejora de cobertura por sí sola no autoriza despliegue.

Todo el contraste utiliza síntesis. La regla no necesita posiciones
anotadas, identidad del usuario, marca de habitación ni texto en vivo.
