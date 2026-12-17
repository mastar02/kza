# WN5-E · Ventana para clasificar una frase sintética cerrada

Estado propuesto el 17 de diciembre de 2026 UTC. Se fija antes de medir.
La hipótesis es que observar la continuación de una frase permite evaluar
por separado casos con prefijo idéntico y desenlace distinto. Aquí sólo
se delimita la señal disponible. El extractor ignora guion, etiqueta,
identidad, detector ordinario y resultado del clasificador.

## Entrada y precedencia

Usar la sesión CPU de [WN4](wake_address_front.py) con el mismo Silero
de [HF5-C](peer_voice.py). El llamador verifica procedencia e integridad
de cada onda sintética contigua. Entrada exclusiva de bytes mono S16LE a
16 kHz. Un cuadro son 1.280 muestras (80 ms), con índices desde cero.

* Por defecto exigir de 1 a 1.024 cuadros completos, sin añadir muestras
  a ningún extremo. Esto incluye BA15 y WN4-V2.
* Sólo para fabricar ejemplos de ajuste sintético, admitir de 1 a 320.000
  muestras y, con fit activado, completar a cuadro a derecha y agregar
  otros 32 cuadros de ceros. Contabilizar por separado lo añadido aunque
  se decida antes de consumirlo. El límite desde el inicio no se amplía.
  La cola sintética no demuestra que el hablante terminó.
* Reiniciar estado y contexto por onda. Dividir por 32.768 en f32. Usar
  bloques nuevos de 512 muestras con las 64 anteriores como contexto,
  inicialmente nulo. Cada bloque completo se atribuye al cuadro de su
  última muestra. Tomar el máximo de los dos o tres valores de cada
  cuadro, sin inferir sobre restos de 256 muestras ni mirar el siguiente
  para cerrar el actual. Un error de entrada, de modelo o de estado
  invalida el ensayo, sin fabricar un valor de silencio.

## Un solo intento

1. Anclar f al primer cuadro con pico ≥ 0,35 f32 igual que en WN4. Retener
   desde max(0, f−3), sin completar pasado. Contar desde f los cuadros
   con pico ≥ 0,35, aunque estén separados. Los bloques de un mismo
   cuadro suman como máximo uno.
2. Tras alcanzar al menos tres, fijar el primer cierre en el duodécimo
   cuadro consecutivo con pico < 0,20 f32. Antes del cierre, todo pico
   ≥ 0,20 reinicia sólo el contador de silencio. Una pausa que termine
   antes del tercer pico fuerte no cierra la frase.
3. Exigir 12 cuadros más con pico < 0,20. Si uno alcanza 0,20, abstenerse
   al observarlo. No recortar, buscar otro cierre ni volver a anclar.
   Si los 12 pasan, devolver una copia mono f32 independiente desde el
   comienzo retenido hasta **tres** cuadros después del último pico
   ≥ 0,20 anterior al cierre. No exponer ni usar muestras posteriores
   en el clasificador. La decisión consume 24 cuadros de silencio desde
   ese último pico, de los cuales sólo tres llegan al clasificador.
4. No evaluar más allá de f+99 inclusive, ocho segundos desde f.
   En ese cuadro aún se acepta una guarda completa o se veta por
   continuación. Si no se resolvió, el plazo prevalece sobre el fin
   del archivo. Ningún sufijo puede cambiar un resultado ya decidido.

## Contrato de observación y controles

window(session, raw, *, fit=False) devuelve (trace, pcm). En abstención
pcm es None. El diccionario contiene exactamente los siguientes campos.

* first, start, last, close y decision son f, comienzo retenido, último
  pico ≥ 0,20 hasta el primer cierre, cuadro de cierre y último cuadro
  inspeccionado desde f. Son índices absolutos o None si no existen.
  end es last+4, exclusivo, sólo en éxito. En los demás casos es None.
* voiced cuenta cuadros ≥ 0,35 desde f, incluido un posible veto.
  consumed cuenta todos los cuadros evaluados desde el índice cero.
  samples indica muestras originales, pad muestras hasta el múltiplo
  de cuadro y extra cuadros adicionales (0 o 32).
* result vale closed con reason ok o abstain con reason continued
  (actividad en la guarda), deadline (plazo agotado), no_vad (sin f),
  sparse (menos de tres cuadros fuertes), no_close (silencio insuficiente)
  o short_guard (guarda incompleta). Los cuatro últimos describen un fin
  de entrada previo al vencimiento. Mantener las abstenciones en el total.

Exigir paridad de f con WN4 en señales sintéticas, pruebas de los límites
de ambos umbrales y del plazo, pausas de 11 y 12 cuadros, reaparición al
principio y al final de la guarda, último bloque, entrada corta, relleno
exclusivo de ajuste y sufijos invisibles. Como máximo se consumen 2.560
bloques en la entrada general o 705 con fit. Desde f se consumen como
máximo 250 bloques completos atribuidos a sus 100 cuadros.

Esto no sustituye al cierre de Nexa. El producto considera duración,
nivel y VAD después del disparo (endpoint.rs, líneas 260–309). La cola
real usa otras 24 observaciones después del cierre con umbrales de voz
y RMS, continuidad, silencios digitales, estado de captura, identidad
y vencimiento (command_tail.rs, líneas 38–68 y 178–244). Una tira de
bytes no acredita esas condiciones ni permite identificar un hueco
físico. Abstenerse ante discontinuidades conocidas, sin pegar fragmentos.
Ningún resultado establece intención, permiso, publicación o acción.
