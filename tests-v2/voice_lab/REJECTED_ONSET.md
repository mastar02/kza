# Inicio de palabra inmediatamente después de una activación sin voz

## Contraste RO1 antes de modificar captura

16 de diciembre de 2026 UTC. Base `1bc9a19f4406f663f1354cb2e24a83d8f03aa2b4`.
Estado propuesto, solo en rama de ensayo. En el control de
[fronteras con presión](../../crates/nexa-audiod/tests/room_pipeline/quiet_pressure.rs)
se pierden dos cuadros o uno al entrar el pico nuevo 33 o 34 cuadros
después de un pico sin voz. Los primeros dos cuadros del nombre ya
tienen nivel y VAD. La pérdida no activa la marca de cláusula cortada.
El detector y el texto no dan una referencia de intención en la casa.

Mantener la decisión del primer reclamo (`NoSpeech`), la admisibilidad
independiente del pico siguiente, la histéresis, las métricas de
arbitraje y el cálculo del fin. No contar jamás un rechazo como una
autorización. Probar únicamente el siguiente cambio.

1. Una activación primaria sobre fondo sin voz debe llegar al límite
   normal de 32 cuadros. Los anteriores al inicio deben ser de fondo
   (VAD menor que 0,20 y nivel bajo). Invalidar la prueba ante señal
   incierta, reproducción, interrupción, continuación activa, hueco,
   cambio de origen, demanda privada o discontinuidad del reloj.
2. Reservar solo el final continuo de uno o dos cuadros de voz fuerte
   (VAD al menos 0,50 y nivel suficiente) de la grabación rechazada.
   Nunca unir silencios, un reclamo publicado ni un tercer cuadro.
   Un cuadro de voz que siga en el historial ordinario cuenta para
   este límite. Una activación vetada consume la oportunidad.
3. Adjuntar únicamente para transcripción, delante de la historia real
   del nuevo comando primario si todavía hay voz fuerte. La prueba
   no aporta voz al VAD, energía a la elección ni fuerza al detector.
   Conservar los sellos de tiempo, origen y comparación de ambos canales.
   No transferir pruebas hacia seguimientos, revisiones ambientales ni
   detectores secundarios. No reabrir el primer reclamo.

## Criterios y controles

- Rojo y verde en la secuencia conocida y barrido de distancias de
  31 a 35 cuadros, con cero, tres y nueve detecciones inducidas.
  Verificar identidad del prefijo, orden, tiempo de audio y sufijo,
  RMS de decisión y unicidad. Ninguna variación de la publicación
  esperada, del dueño ni de los contadores por agregar contexto.
- Controles de inicio débil, primer cuadro hablado, aislado o incierto,
  rechazo interrumpido, ruido, silencios, pérdida, otro límite de reloj,
  reproducción, marcas de corte, vencimiento y activaciones sin voz.
  Cualquier pérdida de un veto, mezcla o publicación extra bloquea
  la propuesta. Ejercitar entrega sin revisión y revisión por separado.
- En paralelo, repetir con los mismos WAV sintéticos y probabilidades
  congeladas, sin optimizar para un literal. Comparar posición, duración,
  identificadores de contenido, decisiones y negativas. Ninguna palabra
  añadida a mano ni audio real. Mantener intacta la reserva ciega.
  Si hay discrepancias, evaluar por separado en transcripción y casa
  simulada. Un cambio en órdenes negativas o sala errónea impide promover.
- La conservación de dos cuadros de prueba no acredita una mejora para
  el usuario. Si el beneficio no llega a órdenes completas de validación
  o no hay suficiente evidencia de aislamiento de turnos, mantener la
  variante fuera del binario de producción. El ensayo es independiente
  del margen de 80 ms estudiado en [RISE_FRAME.md](RISE_FRAME.md).
