# LP200. Dos recortes del mismo pedido antes de cambiar el inicio

## Protocolo exploratorio del 21 de diciembre de 2026

Comparar la primera entrega nativa de la candidata 2.5.70 con LP199.
La pregunta es si recuperar el comienzo cambia la lectura, el nombre,
la intención o los valores. El banco sirvió para diseñar la regla.
No constituye validación independiente. Las grabaciones de este
ensayo son sintéticas. No se usan conversaciones, equipos de captura,
red, Home Assistant ni un ejecutor de órdenes.

## Selección

Reconstruir en este orden VD54, BA1 y VD86 sobre FT97. Para cada
banco, verificar las dos capturas selladas de LP157 en ambos sentidos
y reproducir el informe de contraste registrado. Exigir igualdad
exacta del control desactivado, respetar posiciones sin onda y tomar
todas las diferencias de la rama activa, incluidas las de controles.
Una suite puede carecer de cambios. No se eligen subgrupos a partir
del resultado del reconocimiento.

La única diferencia permitida es adelantar exactamente 3 tramas de
80 ms la primera entrega de una orden sin disputa ni veto. El final,
las otras entregas, las respuestas y contadores permanecen idénticos.
Nunca cruzar de un original de hasta 4 s a uno mayor ni pasar de 7 s.
Una discrepancia ajena a ese cambio detiene el ensayo. Comparar la
onda previa y posterior sin relleno, atenuación ni otra transformación.
Deduplicar por SHA-256 de las muestras mono f32le sin mover posiciones.
Fijar el resumen de selección antes de la primera inferencia.

## Lecturas y comparación

Reutilizar las opciones de inferencia locales y la columna sellada
de CR195, con CPU, un hilo y CUDA oculta. Comparar Turbo, WLA1 y WLA2
en ese orden y recorrer en orden inverso tanto modelos como señales.
Realizar series separadas para int8_float32 y float32. No mezclar
estas mediciones con lecturas de producción en GPU ni derivar de ellas
una latencia hablada. El máximo de memoria acumulado es del proceso
en el instante de lectura y puede incluir columnas previas.

Pasar cada texto al clasificador inerte de FT58. No se ha medido el
fin de decodificación ni la autorización. Las respuestas del
clasificador no prueban ejecución, habitación ni éxito funcional.
Conservar por posición los dos intervalos, la pertenencia a grupos
superpuestos y la referencia completa para las cuentas. Medir las
palabras equivocadas, cobertura, nombre, intención, valores y riesgos,
por banco, sentido y modelo. Un riesgo nuevo, un aumento de errores de
palabra en cualquier par o una pérdida de cobertura o acierto veta
la recomendación de esa variante en esta prueba. Dos efectos opuestos
en posiciones distintas no se compensan. Una inestabilidad entre
sentidos impide concluir equivalencia. Ningún informe otorga permisos.

## Reproducción

Desde el checkout limpio de este ensayo, fijar primero en PYTHONPATH
el worker y el laboratorio originales de WT102, seguidos por este
laboratorio. Usar el directorio privado de pruebas, el router sellado
y los límites de hilos de CR195. Ejecutar
`python -BsuP -m edge_reads "$L" "$binary" int8_float32` y verificar
el resumen con la misma orden y `--verify SHA256`. Repetir con
`float32`. El modo `--prefix` sólo acepta la serie consecutiva de
huellas de las columnas ya completas en el mismo orden, con el mismo
origen y el mismo manifiesto. No reemplazar una columna existente.
