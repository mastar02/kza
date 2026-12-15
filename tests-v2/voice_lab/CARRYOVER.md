# Rearmado acústico de P12 entre entradas sintéticas

## Prerregistro del 15 de diciembre de 2026

Medir si una puerta de rearmado puede volver a reservar la sonda subordinada
sin pisar el episodio anterior. La hipótesis se puede refutar con trazas de
cuadros ya inferidos. Sigue pendiente la prueba con inferencia continua.
Este ensayo no emite recortes, permisos, textos ni acciones.

### Datos y comparación

- Usar exclusivamente `tune` y `guard` de la prueba
  [nativa](BRIDGE_PROOF.md) terminada sin alertas. Anclar cada `run.json`
  por SHA-256 externo. Revalidar las filas, las tres capturas y sus informes,
  el banco registrado y los cuadros de su caché H90 con la misma clave de
  inferencia salvo el manifiesto. La referencia por entrada es `verified_extra`,
  un recorte adicional aislado, aunque sea de un control. Comprobar también
  su cierre y cola con [la reconstrucción acústica](CAUSAL_COVER.md).
- En dos órdenes fijos, `tune` primero o `guard` primero, alternar estrictamente
  los dos bancos. Ordenar cada uno por SHA-256 de `carryover-v1/ORDEN/ID`
  en UTF-8. Ciclar el más corto hasta cubrir el más largo. Contar ocurrencias
  y dar los denominadores únicos. Los recorridos comparten muestras y no
  ofrecen observaciones estadísticamente independientes.
- Para cada orden conservar primero todas las trazas. Repetir con un objetivo
  de 0, 8, 23, 24 o 40 cuadros de pausa entre cuerpos. Conservar el cuerpo
  completo de cada entrada, desde `onset` hasta `end`, redondeado hacia afuera.
  Sólo se pueden quitar cuadros contiguos válidos de silencio desde los
  extremos. Preservar cruces, voz, fondo alto y ceros digitales. Distribuir
  el margen entre ambas piezas, el impar a la izquierda de la junta y
  compensar faltantes con el otro extremo. Conservar siempre el arranque
  inicial y el final de la sesión. Informar el objetivo y la separación
  efectiva. No rellenar pausas, empalmar PCM ni escribir ondas.

### Regla única, cuadro a cuadro

1. La puerta recibe sólo valores acústicos actuales, sin cortes de WAV,
   etiquetas, cierres, duración, datos de verificación ni sufijos. Empezar
   bloqueada. Armar después de **24 cuadros consecutivos** de 80 ms sin
   cruces, VAD menor que 0,35 y RMS mayor que cero y menor que 0,002. Exigir
   que ambos indicadores sean bajos durante la duración de la cola habitual.
   Un cero digital bloquea y reinicia el cómputo. Datos faltantes o inválidos
   invalidan el ensayo. Una pausa insuficiente nunca acredita silencio.
2. Un cruce primario de 0,40 o del banco de 0,55 tiene prioridad incluso
   simultáneamente y bloquea la sonda. Usar comparaciones nativas `f32`.
   Un cruce P12 de 0,90 consume la oportunidad aun sin VAD previo. Sólo
   reservar si la puerta estaba armada y hay evidencia VAD en los 24 cuadros
   anteriores. Mantener la espera original de 3 a 10 cuadros. No reintentar,
   reprogramar ni elevar puntuación dentro del episodio. Se requiere una
   nueva prueba de silencio para otra reserva.
3. Auditar después del recorrido. Sólo contrastar una reserva hecha en el
   primer cruce de una oportunidad nativa y con la misma espera, prefijo
   y cuerpo íntegros. Exigir 24 cuadros completos posteriores al cierre.
   Vetar dos cuadros de voz consecutivos, voz final, ceros digitales y
   competencia habitual hasta el último cuadro inclusive. Separar las colas
   que cruzan una junta. Un cruce habitual posterior durante otros 24 cuadros
   se registra como riesgo de competencia tardía, sin alterar el pasado.
   Esa ventana acotada no estima cuánto tardó la verificación.
4. Medir rearmados anteriores al cierre más 24 cuadros, reservas que pisan
   esa ventana, reintentos en la misma entrada, propuestas posteriores a la
   prioridad habitual en la misma entrada y reservas sin referencia nativa.
   Comparar con ventanas publicadas tanto habituales como adicionales. Si se
   pierde el cierre al recortar, marcar incertidumbre. Nunca inventar un
   cierre o traducir una reserva a una publicación. Informar pérdidas por
   motivo, esperas de rearmado y demoras acústicas, sin latencia de servicio.

### Criterio previo

Un rearmado prematuro, una reserva solapada o repetida o un intento tras una
prioridad habitual dentro de la misma entrada refutan la separación segura
por silencio solo. Una pérdida de oportunidad con márgenes completos refuta
la conservación del rendimiento aislado. Con márgenes reducidos medir el
coste de abstenerse, sin cambiar umbrales. Aun si no hay contraejemplos, se
requiere una prueba nativa con estados recurrentes continuos, épocas, colas,
retenciones, descartes, reproducción y tiempos de verificación reales.
Concatenar inferencias reiniciadas por WAV no conserva esos estados. Los
márgenes del generador y las ventanas de referencia pertenecen al montaje
o a la auditoría posterior. No están disponibles para decidir en vivo.
