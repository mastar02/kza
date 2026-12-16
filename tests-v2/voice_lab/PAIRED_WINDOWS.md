# PW1 · Niveles simultáneos de los dos canales

## Protocolo previo de Rust, 16 de diciembre de 2026 UTC

Ensayo propuesto. [W20](CLIP_WINDOWS.md) resume cada señal por separado.
Dos series pueden dar los mismos niveles y rachas aunque cambie la
coincidencia temporal de sus tramos tenues. También un tramo de 20 ms
puede quedar repartido entre dos bloques fuertes. Buscamos separar esos
casos de tres explicaciones rivales mediante controles sintéticos de pausa
común, desfase breve y diferencia fija de ganancia. Los ejemplos que
motivaron el diseño se exploraron en memoria. Son pruebas de construcción.
La verificación independiente de la implementación queda pendiente.

### Alcance y salida

Función pura `PairWindows::measure(live_f32le, other_s16le)`, sobre el
mismo intervalo de los dos canales neutros a 16 kHz. Admitir únicamente
1 a 87 cuadros completos de 1280 muestras por lado, de igual duración.
El activo debe representar exactamente enteros S16 divididos por 32768
en F32LE, incluso al volver a codificar cada muestra. El otro usa S16LE.
Rechazar la pareja entera si falla cualquier comprobación. No inferir
alineación, procedencia, permiso o autenticidad a partir de estas pruebas.

Devolver dos objetos de seis contadores u16 cada uno. `aligned` parte
de la primera muestra y `shifted` salta 160 muestras. Cada fase usa
bloques completos de 320 muestras y omite los bordes parciales. Leerlas
por separado. Sumarlas contaría dos veces el mismo intervalo.

* `blocks` vale 4 por cuadro en la primera fase y uno menos en total
  en la segunda.
* `both_quiet` cuenta los bloques tenues simultáneos.
  `live_quiet_other_strong` y `other_quiet_live_strong` cuentan cada
  dirección de la discrepancia. Son tres categorías disjuntas. Usar
  exactamente las cotas W20, potencia total ≤ 320 × 32² para tenue
  y ≥ 320 × 512² para fuerte.
* `live_gap` restringe el segundo contador de coincidencias a bloques
  tenues interiores del activo con los dos controles siguientes.
  `other_gap` aplica las mismas condiciones al intercambiar los canales.
  Cuentan bloques, no rachas. Cada resultado está acotado además por
  max(0, `blocks` − 4). Con menos de cinco bloques falta contexto.

### Dos controles conservadores

1. Exigir una racha máxima de bloques tenues inmediatamente delimitada
   por bloques fuertes del mismo canal. En al menos uno de esos dos
   bordes el otro canal también debe ser fuerte y la potencia mayor
   debe ser ≤ 4 veces la menor (unos 6,02 dB). Un desnivel global fijo
   sin saturación ni ruido capaz de producir el contraste 512 frente
   a 32 exigiría al menos 16 veces la amplitud. Por sí solo no satisface
   ese borde. El margen es una hipótesis conservadora.
2. En el canal opuesto exigir señal fuerte en cada uno de diez medios
   bloques consecutivos de 160 muestras (potencia ≥ 160 × 512²),
   cubriendo el bloque tenue y los 40 ms anteriores y posteriores.
   Todo intervalo de 320 muestras desplazado hasta ±640 dentro de esos
   100 ms contiene al menos una de esas mitades completas. En una copia
   solo desplazada, la energía de esa mitad no puede superar 320 × 32².
   Exigir solo cinco bloques enteros fuertes podría ocultar una caída
   que cruza sus bordes. Los extremos sin contexto quedan fuera.

Un recuento puede reflejar supresión, ruido, eco o señal acústica local.
La ganancia variable, la saturación, las combinaciones de desfase y
procesamiento o un fondo fuerte también pueden provocar discrepancias.
El criterio puede omitir caídas breves, voces tenues, silencios en ambos
canales y diferencias grandes de ganancia. Cero no garantiza continuidad.
No atribuir a USB, hardware, palabras perdidas ni calidad del reconocimiento.

### Contrastes y aceptación

* Construir pausas iguales, desplazadas 20 o 40 ms y unilaterales, con
  residuo 0 y 16. Exigir colisión de los 11 niveles y siete W20 entre las
  tres primeras, separación por coincidencias, ausencia de indicios
  interiores en los controles y detección ante el canal continuo.
* Desplazar una caída aislada de 320 muestras por cada valor entero
  entre −640 y +640. Ninguna copia desplazada ni una ganancia constante
  de 32 veces sobre la señal variable 16/512 debe dar indicios interiores.
  Probar un caso donde sólo la segunda fase revela la discrepancia.
* Comparar ambas fases y sentidos con un cálculo independiente, incluso
  en los umbrales, con ruido, bordes, silencios, extremos S16, rachas y
  tamaños máximos. Probar inválidos y simetría. Limitar el resultado a
  24 bytes y medir su opción. Cronometrar aparte el paso puro en release
  con calentamiento, p50, p95, p99 y máximo. El coste de descifrar,
  verificar permisos y publicar no está incluido.

El ensayo queda aislado. Una eventual integración se limitaría al trabajo
privado ya autorizado con dos canales autenticados del mismo recorte
y vigencia comprobada. No agregar capturas, inferencias, identificadores,
posiciones, series, persistencia ni exportación. Conservar sólo recuentos
junto a la revisión bajo sus reglas de borrado, pausa y caducidad máxima
de 24 h. Distinguir siempre pareja ausente o sin medición de un cero.
No modificar decisiones de escucha ni acciones de la casa.
