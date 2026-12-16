# Qué cambia al ajustar el nivel de captura

## Protocolo previo, 16 de diciembre de 2026 UTC

**Estado** `proposed`. La ganancia de una señal digital afecta tanto la
voz como el ruido. Comparar la influencia de esa ganancia con la de un
cambio de fondo sobre el reconocimiento del nombre. Base de trabajo
`b2ab0be05e55a04da6f85e11f436a82487df615c`. Reutilizar exclusivamente
señales registradas de síntesis. Ni grabaciones domésticas, ni copias
de timbres reales, ni modelos de hablantes, ni acciones.

1. Validar las tres tandas completas por manifiesto y WAV. Usar todas
   las entradas `near`, que tienen el menor ruido previo, de `tune`
   (174), `guard` (144) y `holdout` (70). El resto no participa. Las
   voces de primera reserva ya han intervenido en otros estudios.
   El ensayo es exploratorio. No abrir la reserva ciega.
2. Medir la ventana original de [WAKE_SIGNAL](WAKE_SIGNAL.md) a 16 kHz
   (87 bloques de 80 ms, origen fijo). La región anotada se usa solo
   para normalizar el nivel de la fuente sintética en la mezcla, desde
   `onset` hasta el menor entre `end` y el fin de la ventana. Indicar
   cuántas anotaciones sobrepasan la ventana. No usar texto, etiqueta,
   predicción o posición del nombre para elegir cortes o ajustes.
3. Usar tres mezclas indicativas con niveles en dBFS redondeados para
   fuente y fondo. A representa −24 y −48, B representa −25 y −40,
   C representa −27 y −35. Las primeras dos se eligieron a partir de
   órdenes de magnitud agregados de voz y fondo de dos canales. C
   tensiona la separación. Las potencias de grupos VAD de un micrófono
   no estiman la energía de una fuente aislada ni reconstruyen su sala.
   La diferencia propuesta en la mezcla tampoco mide el SNR de la casa.
4. Generar un fondo por caso, ruido normal con semilla PCG64 derivada
   de la huella del WAV, filtro de primer orden de polo 0,82, condición
   inicial cero. Usar la misma realización para las tres mezclas.
   Medir el fondo de los primeros 24 bloques, antes de la fuente.
   Añadir la menor amplitud positiva que lleva el RMS de ese prefijo
   al objetivo, incluyendo el fondo original. Si el objetivo ya está
   excedido, dejar el fondo original y contarlo. Conservar la misma mezcla
   de coma flotante antes de las variantes. No guardar WAV adicionales.
5. Para cada mezcla usar ganancias digitales de −6, 0 y +6 dB antes de
   la única cuantización a PCM16. Contar saturación y muestras a partir
   del 99 % de escala. No mover el reloj ni usar normalización posterior.
   Comparar los diez casos por entrada (original y nueve variantes),
   rotando el orden por entrada, con los mismos pesos verificados de
   `oww-p12-v1` en CPU y umbrales binarios de 0,40 y 0,90. Calentamiento
   independiente. Sin historia entre señales. Registrar tiempos, picos,
   bloque del máximo, cruces y diferencias pareadas, por banco y clase.
   Las posiciones adicionales de contexto cuentan por separado.
6. No elegir una ganancia salvo que para la misma cabeza haya mejora en
   pedidos tanto de ajuste como de primera reserva, cero pérdidas en
   pedidos y cero cruces nuevos en *todos* los controles de las tres
   mezclas, frente a 0 dB. Exigir además que la cantidad de muestras
   saturadas no aumente en ninguna entrada. Comparar también A contra
   B y C a 0 dB y cada mezcla contra el original, sin selección.
   Un resultado favorable solo admite otra prueba.

No se mide la calibración de firmware del XVF3800, una cadena estéreo
física, la primera detección, el efecto del arbitraje, la transcripción,
la autorización ni la ejecución. Una coincidencia de nombre no demuestra
una orden. El informe no habilita cambios en producción.
