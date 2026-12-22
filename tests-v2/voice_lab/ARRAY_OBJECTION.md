# AR228 · Otra sala con voz sostenida y sin activación

Ajuste sintético del 22 de diciembre de 2026 UTC. Hipótesis formulada tras
[AR226](ARRAY_ALTERNATE.md). Allí, en el primer orden de llegada, 16 de
66 elecciones claras en pedidos apuntaron a un rol distinto del origen
conocido. En las 16 faltó una activación del micrófono de origen. Diez
no tuvieron más de un micrófono activado. En las demás cronologías de
pedidos con origen conocido hubo 50 elecciones claras locales, cuatro
ambiguas y 83 omisiones. El resultado acústico es previo al texto.

## Pregunta y límites

Medir si voz simultánea en otra sala permite objetar una atribución de
sala sin aportar ni publicar palabras. Mantener cada primera publicación,
su recorte, identidad, incertidumbre, entrega y audio, incluidos los ceros
en controles. El resultado de una objeción es una marca de laboratorio.
Nunca crea otra entrega, elige una sala, modifica un turno, invoca a Brain
ni autoriza una acción. Una objeción podría causar un rechazo, una
aclaración o ningún cambio. La marca por sí sola no prueba ese efecto.

Usar únicamente las 1.392 cronologías de AR226 con sus trayectorias y
fuentes congeladas. Repetir las tasas en orden inverso. No sumar las dos
celdas de un par. No ajustar umbrales entre perfiles ni considerar los
12 casos de apagado como 12 voces. El desglose de apagado es exploratorio.
El ensayo de transcripción se rige por AR226, separado de esta hipótesis.

## Dos criterios antes de medir

- Sólo observar una primera publicación primaria clara y única. Excluir
  explícitamente un origen ambiguo, recuperado o cortado. Si la sala
  ganadora no tuvo exactamente una detección, abstenerse. Usar el primer
  cruce de 0,40 de su primaria como reloj de análisis. El banco parte en
  reposo sin guardia previa, reproducción, persistencia, seguimiento ni
  detector secundario. Verificar la coincidencia entre cruces y detecciones.
  No identificar ese índice con el de disparo programado para otros ensayos
  ni con un instante de captura USB.
- Alinear las mezclas sintéticas por índice de cuadro. Exigir los cuatro
  intervalos completos desde 15 cuadros antes del cruce hasta tres después
  inclusive. RMS de ventanas de 80 ms y VAD de Silero. Estimar un piso por
  canal con hasta 125 cuadros previos con VAD inferior a 0,20, usando el
  p20 interpolado, límites y arranque de `NoiseFloorTracker`. Congelarlo
  desde el cruce para que el resultado no dependa de una captura posterior.
  Es una aproximación de señal, no una réplica temporal de PR4.
- Exigir tres cuadros consecutivos con VAD de al menos 0,5 y RMS de al
  menos 1,8 veces su piso en cada uno. Usar el mínimo de la terna, tanto
  en RMS como en RMS dividido por el umbral. Sin terna de la ganadora
  abstenerse. Un rival sólo cuenta si no tuvo ninguna activación y su
  terna coincide al menos en un cuadro con una terna de la ganadora.
- En el criterio relativo exigir que una terna del rival supere o iguale
  la mejor terna relativa de la ganadora multiplicada por la raíz de dos.
  En el conjunto exigir además la misma ventaja absoluta en esa misma
  terna rival. El máximo absoluto de la ganadora puede estar en otra
  terna. Prohibir combinar ventajas de rivales o ternas distintas.

## Criterios de descarte

Contar atribuciones equivocadas objetadas, aciertos objetados, ausencias,
incertidumbres, empates y controles por perfil y orden. Desglosar los
casos con un solo micrófono activado. No proponer como regla una variante
que objete un acierto local, cree una entrega o no retire ningún error.
Una condición necesaria adicional es repetir con nuevas voces, rotaciones,
ruido y ganancia desacoplados y desfases. PR7 y PR8 ya muestran que las
inferencias de nivel y llegada pueden fallar bajo esas perturbaciones.
Los resultados no estiman la distribución de la casa.
