# LP5-Q · Cuatro recorridos sintéticos con un solo modelo

Estado propuesto el 17 de diciembre de 2026. Contraste de
[LP5](LATE_PREFIX_MARGIN.md) sobre el recorrido FJ1 fijado antes del primer
lote. Se ensaya el comienzo de la orden. Las lecturas de los dos sentidos se
comparan por separado incluso si no concuerdan.

## Población y montaje

* Usar el ejecutable de prueba de `3a6093fedb40e308401b08ed462a601244026e51`,
  SHA-256 `1df3aaf2caf5566b87c2f5dd45a286ecc58391e0c2336fa53b522d3d3790593f`.
  El único cambio entre A y B es la opción de laboratorio del margen. Se
  requieren dos nombres de prueba y dos esquemas de recibo distintos.
* Conservar ambos sentidos completos de la matriz fijada por FJ1, primero
  variantes (dos lotes), después referencias (uno) y controles (trece).
  Los casos de conexión (`wiring`, un único lote de cuatro filas) no entran
  al informe. Invertir dentro de la cohorte antes de partir en lotes de
  hasta 80. Casa inicial primaria, escena sola, modelo silencioso y sin
  fallos inyectados. La matriz es conocida. No aporta validación ciega.
* Para cada lote solicitar A directo, B directo, B inverso y A inverso.
  Rotar el orden de lanzamiento una posición por lote acumulado. No
  inferir ese orden de los tiempos de las RPC. Mantener cuatro procesos
  nativos, relojes, sockets privados, registros y casas simuladas
  independientes. Cada proceso recibe únicamente las rutas de sus
  entradas sintéticas y un entorno mínimo.
* Usar un solo slot COMMAND de Turbo en GPU 0, la misma identidad de lectura
  de FJ1, sin conexión externa. Calentar secuencialmente los cuatro
  servicios, fuera de muestra. Conservar todos los tiempos, llamadas
  fallidas, censuras y cancelaciones, sin permutar respuestas entre clientes.
  La espera por el modelo es compartida. Estos tiempos miden contención y
  no son comparables a un ensayo en serie o una casa. Un desacuerdo entre
  sentidos obliga a conservar el peor resultado y estudiar la causa.

## Custodia y repetición

`journey_pool` comprueba las huellas antes y después, las entradas de
cada cliente y el fin de todas las llamadas. Se ejecuta como `yo` con los
dos bloqueos de laboratorio, sin ocupar la GPU de producción. El control
de recursos abarca carga, calentamiento, clientes y descarga. Cortar
antes de abrir con menos de 4096 MiB libres de GPU o RAM, GPU al 30 %
o más o temperatura de 77 °C o más. Durante la prueba parar con menos de
1350 MiB de GPU o 4096 MiB de RAM o al alcanzar 79 °C. Ante un error,
cancelar el lote entero. Conservar la evidencia del fallo. Si se repite,
usar un nombre nuevo y los mismos cuatro caminos completos.

La bandera `--preflight` no abre el modelo. `--verify SHA256` relee los
cuatro índices y sus registros desde el directorio privado, valida el
sobre, el mismo productor, modelo, binario y datos, y los vincula al
plan original. Requiere un sello externo de `bundle.json` y nunca vuelve
a ejecutar clientes. El comparador final fija adicionalmente la huella
del productor. La adaptación en memoria de B se permite sólo después de
validar sus bytes originales. No permitir que B ingrese al comparador
histórico de FJ1.

Informar las pérdidas, riesgos, coberturas, resultados y vetos por caso
de [LP5-P](LATE_PREFIX_PAIR.md). Sin seleccionar por resultados ni sumar
los dos sentidos como muestras independientes. Los cuatro caminos sólo
observan dispositivos ficticios y no autorizan ninguna promoción.
