# WK265 · Detector segmental sobre las mismas ondas completas

Protocolo de laboratorio del 22 de diciembre de 2026 UTC. Se contrasta
la hipótesis de que permitir diferentes duraciones dentro de la palabra
recupera llamadas que se pierden en una ventana fija. El sistema
doméstico queda fuera de esta prueba. Un cruce de umbral no confiere
autoridad de ejecución, acredita una orden ni habilita un despliegue.

## Qué se congela

- Trabajar en CPU sobre las dos copias verificadas de WN3-A. El SHA-256
  de cada tabla es
  `2a9f5a444150501000cdde919db47d664eaa66a453e1974246672bb91b3fd50d`,
  con productor `892e17c23135e1613eaf7e24185400c4f927f12b`.
  Las 3240 señales y sus intervalos tienen que estar presentes. Separar
  los grupos 0, 7, 14, 21, 28 y 35 antes de ajustar el modelo. Sólo se
  entrenan las otras 2916, según [WK262](SEGMENTAL_NAME.md). No variar
  la receta entre bancos, órdenes de evaluación, salas o voces.
- La reserva interna tiene 324 señales, 36 por rol. Comparte voces con
  el entrenamiento. Las citas con el nombre más adelante, los rivales
  y las fórmulas sin nombre son controles. Las cuatro familias dirigidas
  de negación, pago y retractación se desglosan aparte. Sólo encendido y
  apagado son solicitudes positivas. Para cada primer cruce se distingue
  si ocurre antes de completar el primer símbolo, desde su fin exclusivo
  hasta 800 ms después inclusive o más tarde. Completar a la derecha con
  ceros hasta el borde de 80 ms sólo en esta reserva. Sin recortar el
  inicio y sin usar intervalos para decidir. Vetar un cruce en controles,
  uno anterior al final del primer símbolo dirigido o ninguna detección
  oportuna para encendido o para apagado.
- Repetir sobre BA1, HF2 y WN4 completos, sin recorte ni relleno. Comparar
  P12, WK262 solo y la primera propuesta de cualquiera. Seguir
  [WK266](SEGMENTAL_BA1.md) y [WK264](SEGMENTAL_GRID.md), incluidos sus
  vetos individuales. Son 1204, 512 y 384 ondas respectivamente. Las
  poblaciones se describen por separado. Estos bancos ya se estudiaron
  con otros métodos. No presentarlos como validación independiente.
- Revisar solapamiento exacto de PCM antes del relleno y de los primeros
  960 ms desde la primera muestra de magnitud mínima 32 en S16, si cabe
  el intervalo. Registrar también cuántas señales carecen de un prefijo
  de ese largo. Una coincidencia con el ajuste o entre bancos de prueba
  veta la interpretación como transferencia. No excluir casos para
  mejorar los porcentajes. La prueba de identidad exacta no detecta
  coincidencias de voz, guion o sonido parecido.

## Reproducción y descarte

Cada recorrido ajustar y medir de nuevo desde cero. Invertir el orden de
bancos y de ondas en la segunda pasada. Mantener el orden de entrenamiento.
Conservar únicamente informes agregados, huellas de matrices y sellos de
secuencias, sin PCM ni transcripciones en el informe. Exigir igualdad del
modelo, de los márgenes por bloque en cada entrada, de los primeros
cruces y de los resultados, incluso cuando los totales coincidan. En la
reserva y en cada banco confirmar que el primer disparo es el primer
margen estrictamente positivo. Verificar además, truncando el futuro
en el centro de cada onda, que el prefijo de márgenes es reproducible.

Cronometrar una llamada por onda al detector, incluidas características
y puntuación, separando la primera de las siguientes y excluyendo el
segundo cálculo del prefijo. Comparar el p95 de rango más próximo del
tiempo de procesamiento de la onda completa en caliente con 80 ms.
Es una cota conservadora, distinta del tiempo por bloque y del tiempo de
espera de la palabra. Un solo banco o sentido por encima del presupuesto
obliga al descarte. Los controles de desbordamiento, identidad de
versiones y privacidad se aplican también al releer los informes.
No se estiman falsos positivos por hora ni efectos de dispositivos.
