# AR226 · Las cuatro tomas en el intervalo exacto de la ganadora

## Alcance

Prerregistro del 22 de diciembre de 2026 UTC. Experimento de ajuste con
audio sintético. [FT224](../../crates/nexa-brain/tests/e2e/room_lighting/off_request/competing_cut/ft224.rs)
mostró que un ganador sin nombre puede cerrar la oportunidad para otra sala.
La transcripción de ese ensayo fue simulada. Aquí se mide por separado
si las otras tomas tendrían el nombre o el pedido que falta. Ningún
micrófono obtiene una segunda oportunidad de publicar ni de actuar.
No abre una ruta de escucha ni modifica el árbitro instalado.

Usar las 174 filas `near` de `tune` que ya valida
[la medición de activaciones](array_onnx.py). Son tres voces, cada una
con 17 pedidos, 39 controles sin el saludo de referencia y dos controles
con negación y saludo. Conservar todos los controles. No inferir la
intención de una persona real ni extender resultados a voces de prueba
reservadas. Las dos pasadas, los cambios de mezcla y las cuatro señales de
una frase son mediciones relacionadas.

## Adquisición antes de transcribir

- Mantener el orden por identificador. Por onda generar, en este orden,
  `clear`, `gain`, `impact` y `tie` de [la matriz de salas](array_lab.py).
  Mantener los cuatro roles en escritorio, living, cocina y hall. En los
  tres primeros perfiles la fuente es escritorio. En empate el origen
  es indeterminado. No inferirlo a partir de la posición en la lista.
- Ejecutar la entrega por cuadros en el orden ascendente de
  `fixed(id + "/" + role)` y en el orden inverso. Son 696 combinaciones
  por sentido. Volver a generar cada mezcla a partir de su semilla
  `fixed(id)`. El impacto y los retardos son perturbaciones de laboratorio.
  No representan una distancia física o la latencia real de USB.
- Ejecutar la primaria de OpenWakeWord y Silero locales sobre cada mezcla
  única. Conservar huellas y puntuaciones completas de laboratorio.
  Reproducirlas por cuadro con cuatro canales y el árbitro ordinario
  de 2.5.75 con contexto silencioso, sin umbrales alternativos,
  continuación, reproducción ni Parakeet. El orden de avance es impuesto.
  Medir detección, elección, emisión, empates, recorte de inicio,
  publicaciones múltiples y cambios al invertir el orden. Separar siempre
  las tasas de los pedidos de las de los controles.
- Conservar todas las emisiones. Localizar de forma única la secuencia
  exacta publicada en el flujo de la sala elegida. Extraer de cada uno
  de los cuatro roles el mismo intervalo de muestras, sin compensar el
  retardo ni aplicar otra ganancia. Cotejar SHA-256 de las cuatro mezclas
  F32LE y de cada corte con una síntesis independiente. Registrar
  cobertura de la referencia desplazada en cada rol, aunque el árbitro
  no haya marcado un recorte. El indicador de recorte y la cobertura de
  la referencia son condiciones diferentes. No corregirlos con el texto.
- Una publicación con más de una coincidencia de posición, señal parcial
  no reproducible, discrepancia entre huellas, identidad o inventario
  incorrectos invalida el ensayo. Las publicaciones múltiples se cuentan
  como tales. No escoger la más favorable. No retirar filas por su efecto.
  Sin publicación no existe intervalo de esta comparación.
- Deduplicar inferencias por bytes idénticos, preservando su correspondencia
  con cada publicación y rol. No guardar PCM en los informes.

## Contraste de lectura

Congelar este conjunto antes de pasar por ASR. Usar las opciones A del
trabajador de WT102. Comparar Turbo y las adaptaciones locales WLA1 y WLA2
por separado, con las ponderaciones ya congeladas. Comprobar repetibilidad
en orden inverso. Para calcular una tasa por mezcla utilizar únicamente
la primera publicación del primer orden y reportar los cambios de orden
por separado. Mantener como denominador todas las mezclas de la clase,
también las que no detectaron nada o produjeron varias publicaciones.

En cada rol medir con `measure.words` y `measure.edits` el nombre inicial
literal, la frase completa normalizada y los errores por palabra. Para los
controles medir nombres, pérdida de negaciones y coincidencias exactas
con una de las 17 órdenes. Para las frases con dos o más micrófonos
activados contrastar la primera ganadora con las otras tres tomas,
indicando si el otro micrófono llegó a activarse. La existencia de otra
lectura exacta es una cota retrospectiva. Sólo se conoce por disponer
de la transcripción de referencia.

Como contraste practicable, proponer un único testigo entre las otras
tres salas por el mayor pico de la **primaria** desde el comienzo del
intervalo hasta su último cuadro completo. Exigir un pico de al menos 0,40
y máximo único. Sin máximo único se conserva exclusivamente la lectura
original. No mirar ningún texto para elegir el testigo. Distinguir
ganancias, pérdidas y conflictos con la ganadora, incluso si el testigo
no publicó. Ni la existencia del testigo ni el acuerdo autorizan cambiar
destino o invocar la casa. Un solo caso nuevo de orden en un control,
un recorte peligroso o un par de lecturas con destinos incompatibles
impide proponer la sustitución. Este ensayo no prueba ejecución, permiso,
precisión de proximidad real ni tiempos de respuesta de producción.
