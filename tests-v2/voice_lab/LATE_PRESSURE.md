# LP1 · Presión de un pico anterior sobre la captura primaria

## Protocolo cerrado antes de ejecutar

Se propone medir cuánto del comienzo y el final de un pedido sobrevive a un
pico fuerte sin voz justo antes del primer cruce natural de la vía primaria.
Un recorte puede existir y seguir incompleto. Un pico inyectado también puede
capturar indebidamente un control. Separar ambos efectos. La hipótesis de
trabajo es que al vencer la primera toma se pierde prefijo aun cuando se
vuelva a detectar la onda. El contraste A/B compara dos fuentes de captura
en las mismas condiciones, sin cambiar parámetros del laboratorio.

A parte de `1bc9a19f4406f663f1354cb2e24a83d8f03aa2b4`, árbol Git
`crates/nexa-audiod/src` = `d9a27d2399ae999f82eb2236aa19d4531610d47f`.
B requiere otro árbol en esa ruta. Registrar los dos commits de ensayo,
diferencias de fuente, huellas de insumos y de herramientas. Usar el mismo
test aislado de `voice-lab` y el mismo plan con SHA-256 externo en ambos.
Congelar el plan antes de medir. Por onda y brazo inicializar un
`RoomPipeline` real en memoria para una sala, con sus guardas propias al
inicio normal. Sin siembra, hardware, salida, modelos secundarios, seguimiento,
reconocimiento de texto, red ni ejecución de órdenes. Una única falsa alarma
puede ocupar una captura sin haber colocado al guard en estado estricto.
Medir los estados observados sin suponer que cambiarán.

## Entradas y colocación

1. Los tres bancos completos y sus cachés de [GP1](GUARD_PRESSURE.md),
   `tune` (348), `guard` (576) y `holdout` (280), en ese orden. Nunca la
   reserva ciega. Verificar manifiestos sintéticos, etiquetas, orden, grilla,
   formato, huellas del archivo WAV, PCM f32le íntegro y por cuadro, caché,
   encabezado y bits de VAD y score primario. No mezclar cortes de ASR.
2. Anteponer 60 cuadros de 1.280 muestras f32 a +0,001 con VAD y score
   cero. Conservar la totalidad del WAV, incluido el silencio final, y las
   trazas originales. Sin rellenar el final ni recalcular inferencias. Los
   modelos no vieron ese prefijo al crear la caché. Se mide la máquina de
   captura ante una trayectoria impuesta, no la reacción de los modelos al
   sonido. Todos los umbrales por cuadro se comparan como f32.
3. Sea f el primer índice, desde cero en el WAV, con primario ≥0,40. Para
   cada distancia d en 31, 32, 33, 34 y 35 cuadros (2.480 a 2.800 ms), el
   único sitio válido es p = 60 + f − d en la señal extendida. Exigir que
   p y los 24 cuadros previos cumplan VAD <0,10 y RMS ≤0,002, y que el
   cuadro p completo termine antes o justo en el inicio anotado. Calcular
   RMS del WAV mediante suma entera de cuadrados, raíz y redondeo a f32.
   Para p < 60 el pulso cae en el prefijo artificial. Para p ≥ 60 cae
   sobre un cuadro del WAV. Informar los dos estratos por separado. Esta
   prueba conservadora de quietud no certifica ausencia física de voz.
   Usar la anotación sólo como veto y para evaluación, nunca para desplazar
   el pulso. Registrar máximos, score original en p, VAD ≥0,35 y ≥0,5
   entre p y el cruce, y voz en los dos cuadros inmediatamente anteriores
   al cruce. Sin cruce o sin quietud demostrable conservar el motivo y
   excluir esa posición del denominador. Sin elegir un segundo cruce.
4. Por cada onda ejecutar un control sin pulso, las distancias elegibles
   en orden ascendente y el mismo control otra vez. Incluir los dos controles
   aunque falte cruce. Intervenir sólo el score entregado en p con 0,99,
   sin modificar los archivos, la señal ni el VAD. Exigir equivalencia
   bit a bit del PCM servido a ambos motores, consumo completo y orden
   VAD/primario, huella de la secuencia de pares de bits efectivamente
   servidos y controles repetidos idénticos. La barrera de drenaje puede
   usar una muestra suelta que no llega a inferencia ni al endpoint.

## Observaciones y decisión

- Registrar por cuadro detecciones, rechazos sin voz, incompletas,
  selecciones, estados del guard y bloqueos. El estado de cada cuadro se
  observa al comenzar el siguiente y el último al cerrar la sala. Verificar
  particiones de estado y voz contra VAD, ausencia de reinicios, saldo de
  publicaciones y descartes. Separar la detección del pulso, la del primer
  cruce y las posteriores. Un valor de score repetido no identifica al dueño
  de una publicación.
- Por publicación exigir una coincidencia única con una porción contigua
  del PCM extendido, inicio en límite de cuadro, fin exclusivo en muestras,
  tipo primario, SHA-256, score, RMS y marcas de corte e incertidumbre.
  Comparar todas las publicaciones ordenadas y, por separado, el primer
  recorte. Medir muestras anotadas cubiertas, inicio y final perdidos,
  inicio tardío por más de 1.600 muestras (100 ms), fin temprano y
  `leading_speech_cut`. Una única publicación que cubra todo el intervalo
  anotado sin marca de corte es el criterio de cobertura íntegra. Contar
  también pérdidas sin marca, ausencias, apariciones y multiplicidad.
  No recomponer dos recortes ni inferir que el ASR entendió el pedido.
- Desglosar por banco, distancia, estrato, pedidos, acciones, controles con
  nombre y sin nombre. Documentar la elegibilidad y el VAD anterior al cruce.
  Contar ganancias y regresiones pareadas de captura, de cobertura y de
  exposición de controles. Calcular control frente a presión en cada
  fuente, A frente a B sin presión y A frente a B en cada distancia.
  Conservar los denominadores nulos. No sumar las cinco distancias como
  pedidos independientes ni convertir exposiciones en falsas acciones.
- Rechazar comparaciones sin equivalencia de plan, herramientas, entradas,
  orden, observaciones verificables, repeticiones o procedencia. Exigir para
  continuar sin regresión controles sin pulso idénticos, cero nuevas
  exposiciones, multiplicidades, cortes, pérdidas de captura, cobertura o
  claridad en pedidos y alguna mejora de cobertura íntegra bajo presión en
  ajuste y primera reserva. Un denominador vacío no demuestra seguridad.
  Registrar cualquier fallo aun si mejora el agregado. Este ensayo acelerado
  no mide frecuencia doméstica, latencia, otras salas, ASR, autorización ni
  actuación. Ningún resultado habilita promoción.
