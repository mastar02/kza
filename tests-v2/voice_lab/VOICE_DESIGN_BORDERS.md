# VD54-Z · El arranque del lector y el borde del recorte

Protocolo exploratorio del 20 de diciembre de 2026. Al fijarlo ya se
conocían las lecturas de VD54-I y un piloto con el mismo transductor
NeMo en otra implementación de CPU. En ese piloto el silencio inicial
mejoró mucho más que el final. La prueba descompone ese efecto, sin
considerar independiente a la población ya estudiada.

## Universo y orden

Reutilizar el banco y el registro de primeras entregas VD54-F. Exigir
las cuatro capturas, repeticiones y versiones concordantes, y autenticar
una pasada extendida de VD54-I del mismo modelo y entorno. Conservar las
dos síntesis en el inventario, pero contar una vez cada onda idéntica en
los contrastes. Excluir de las nueve vistas a la vez si falta la entrega
o el margen completo de 160 ms antes, o si al agregarlo se superan siete
segundos. Mantener esos faltantes en los denominadores de cobertura.

En orden de aparición por ranura y vista, separar el PCM por SHA-256 y
leer cada valor distinto una vez en ida y otra en vuelta. Cada lectura
empieza desde cero. El lector recibe sólo PCM mono de 16 kHz. No usar la
etiqueta, el nombre del archivo, las marcas de actividad ni el resultado
de otra lectura para transcribir, elegir un intervalo o reemplazar un
fallo. Retener los truncamientos y medir desacuerdos por separado. La
primera lectura de la primera pasada decide la puntuación.

## Comparaciones pareadas

El recorte, su extensión real de 160 ms y la extensión de 160 ms con
ceros también existen en VD54-I. Contrastar lecturas originales y nuevas
sobre los mismos bytes, por sentido. Las otras seis variantes se fijan
junto con las tres anteriores en `voice_design_borders.VIEWS`.

- Mover los mismos ceros del inicio al final conserva duración y energía.
  Una ventaja al inicio apunta a un efecto de borde y no basta para
  identificar su causa en el extractor o en el reconocedor.
- Con 80 ms de ceros iniciales, comparar los 80 ms reales previos al
  recorte con el fondo generado de ese mismo intervalo. Repetir el
  contraste de señal frente a fondo usando los 160 ms completos.
  Regenerar el fondo para la onda entera y comprobarlo donde sólo puede
  haber fondo. Las marcas de actividad se usan para describir grupos.
- Comparar además silencio con fondo de la misma duración, y mantener
  80 ms al inicio al añadir o quitar otros 80 ms al final.

Medir ganancias y pérdidas de lecturas exactas, invocación, ediciones,
órdenes literales, pérdidas de negación o cancelación y confusiones
entre pago y apagado. Separar el caso en que la captura empieza tarde
de aquel en que ya cubría toda la actividad. Son hipótesis sobre el
audio de laboratorio, sin salida física ni cambio del audio autorizado.
Una mejora de WER no compensa una nueva exposición de un control ni
autoriza a elegir parámetros a partir de este banco.
