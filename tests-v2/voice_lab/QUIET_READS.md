# QD7 a QD9 · Lecturas neutrales de los intervalos nativos

## Prerregistro experimental del 16 de diciembre de 2026

Base de lectura `1863df279c00bb6435ffb3aeb5cea5b30a4cf476`.
Comparar lo recibido por Brain cuando sólo cambia el recorte o su marca
en una misma cronología QD7. La hipótesis relevante es si se conserva la
lectura de un pedido posterior a una apertura débil. También interesan los
finales perdidos, la activación de controles y las publicaciones múltiples.
Este productor no decide el éxito, ni elige un recorte por la respuesta.
Sólo produce evidencia sintética para el simulador aislado de Brain.

Las 612 ondas se reconstruyen con el contrato de `QUIET_FOLLOW.md`,
incluidos los dos informes QD5 y QD6 fijados y los bancos tune y guard.
Se exigen el manifiesto SHA256
`74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f`
y la actividad
`d746bf4798288d00df1278614040abf0a3f567e6185ce03c0ed2866181ab9e70`.
Cada brazo tiene una etiqueta de ensayo, un commit externo de captura
y un SHA256 externo de `output.pins` con los cuatro archivos originales
`commit`, `waves/manifest.jsonl`, `activity.jsonl` y `capture.jsonl`.
Verificar inventario, WAV, orden, marcas, intervalos y mediciones por QD7
en todos los brazos. Exigir trazas de probabilidad idénticas entre brazos
sin comparar tiempos. Conservar ambos sellos de `measure.capture_keys`
de cada brazo. Los commits identifican la procedencia declarada por el
lanzador. No se deduce el binario ejecutado a partir de un JSONL.

Usar EA13 para transcribir cada intervalo publicado exactamente una vez por
onda, en orden de manifiesto, brazo solicitado y publicación. La identidad
del intervalo exige inicio, fin exclusivo y SHA256 del PCM mono f32 LE
a 16 kHz. No deduplicar entre identificadores. Mantener sin publicaciones
las ondas que no las tengan. No suprimir el segundo ni otros recortes.
Las dos lecturas siguen el contrato ya congelado de `boundary_reads.decode`
y la celda 000 de `factor_reads`. La primera usa el recorte original y la
segunda antepone 320 ms de ceros. Turbo local, español, haz 5, FP16, CUDA 0,
un trabajador y dos hilos, sin VAD, prompt ni vocabulario sugerido.
No cambiar la señal, posición, amplitud ni los indicadores del evento.

Reutilizar las guardas de presupuesto de EA13 antes y después de cargar el
modelo y cada diez pares. Antes de cargar se requieren 4096 MiB libres,
temperatura inferior a 77 °C y uso inferior al 30 %. Durante el ensayo se
requieren 1350 MiB libres y temperatura inferior a 79 °C. Una interrupción,
falta de recursos, cambio de insumos, duplicado o discrepancia de lecturas
compartidas invalida la corrida. Publicar el informe sólo después de
revalidar los JSONL completos, incluidos orden y metadatos de cada entrega.
La verificación posterior sin GPU debe reconstruir esos mismos bytes y
las entradas a partir de la evidencia sellada. Se admite otro commit limpio
para el evaluador si el código que fija las lecturas y sus dependencias
conservan sus huellas. Las latencias compartidas corresponden al trabajo
reutilizado. El ensayo no mide concurrencia de inferencia, seguridad de
acciones, funcionamiento en casa ni calidad sobre grabaciones reales.
