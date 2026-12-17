# BA14 · Efecto de cada nueva entrega en la casa de pruebas

**Estado** `proposed`, 17 de diciembre de 2026 UTC. Fijado después de
medir las publicaciones de [BA14](LIVE_SCREEN.md) y antes de pasar sus
lecturas por la casa de TR1. Ensayo sintético, sin contacto con Home
Assistant ni permiso para cambiar el enrutamiento de pedidos.

## Pregunta y población

¿Cuántas de las 21 entregas nuevas (11 de ajuste y 10 de primera
reserva) producen un primer resultado completo y correcto? Comparar en
las mismas condiciones las 96 retiradas respecto de la sonda sin filtro.
Informar por separado los resultados de las entregas compartidas,
incluidas las de controles y las que ya eran riesgosas. No omitir los
casos sin entrega del denominador de la onda. Conservar el veto previo
de 60 comprobaciones adicionales de controles dentro de captura.

La adquisición BA14 cerró en `dce1d5a7`. Los eventos de ambas pasadas y
las comprobaciones en tiempo de captura quedaron auditados en el informe
`1d60baa6` de `80d1ba3f`. El mismo contenido de los cuadros produjo los
mismos clips en orden inverso de ejecución. Usar las entregas de la
primera pasada. Cada entrada exige identidad individual de publicación
contra BA1, incluidas las coordenadas y los campos del verificador. Sólo
su duración de cómputo se sustituye en una copia de la fila de lectura
para que corresponda a la nueva medición. Ninguna alteración del texto,
sus puntuaciones ni el resultado. Los dos motores originales pueden
equivocarse. Conservar sus fallos.

## Recorrido y comparación

1. Fijar los dos Brain por revisión. Usar `4af7fe0d` de 2.5.50 y
   `9d8c375f` de 2.5.49 con las mismas columnas. Comprobar la revisión
   y el árbol sin cambios. El único destino de la prueba Rust
   `synthetic_voice_transitions` es un servidor simulado por turno.
2. Para cada revisión y cada banco, ejecutar primero los cuatro estados
   de luz y Cosmos y dentro de cada uno los tres dobles del modelo
   (silencio, sugerencia de encender, sugerencia de apagar). En cada
   condición ejecutar los tres brazos en orden normal. Repetir invirtiendo
   el orden de esas 36 combinaciones. Mantener el orden de las lecturas
   en cada archivo y lanzar cuatro turnos en paralelo como máximo.
   Conservar los recibos completos y los sellos de todos los archivos.
3. La condición central tiene luz encendida, Cosmos detenido y modelo
   silencioso. Separar cada una de las doce condiciones, sin sumarlas
   como pedidos independientes. Exigir igualdad de todos los campos de
   cada repetición salvo demora de decisión, demora de observación y
   máximo de concurrencia observado. No atribuir a la detección una
   variación semántica sobre el mismo recorte.
4. Informar primer acierto completo, parcial y fallido, riesgo en
   controles, destino incorrecto, llamadas y estado final. Un estado ya
   satisfecho no acredita por sí mismo un acierto. Distinguir respuesta,
   transición correcta y pedido correcto idempotente. Medir los tiempos
   internos en estos dobles sin presentarlos como latencia de voz real.
   Una pérdida, un riesgo, una divergencia en repeticiones o falta de
   mejora en ajuste o primera reserva bloquean recomendar la variante.

Se revisaron antes los resultados de BA1 y BA7 sobre estos mismos
sintéticos. Las dos ejecuciones cuantifican repetibilidad. La primera
reserva ya es conocida y ninguna de las cifras mide éxito en la casa.
