# WN8 · Verbo y destinatario directamente desde el codificador de Turbo

Propuesta del 17 de diciembre de 2026 UTC, exclusiva del laboratorio.
Un lector que aprendió a completar la frase corrigió palabras pero también
inventó pedidos sobre los controles. Comprobar si el mismo codificador,
sin generador de texto, separa las peticiones de un relato o cancelación.
El veredicto posible es encender, apagar o abstenerse. No elige habitación,
dispositivo ni capacidad. No autoriza ninguna acción.

## Población antes de ajustar

Conservar las particiones exactas de [WN5](WAKE_COMPLETE.md) y la guarda
[WN5-E](WAKE_COMPLETE_WINDOW.md). Rehacer las 7.884 filas de ajuste y
diagnóstico por el lector sellado de [WN6](WAKE_POSTERIOR.md). Exigir
7.344 de ajuste y 540 de diagnóstico, la misma agenda, etiquetas, cierres,
huellas de señal e inventario
`d209f45665b6599f014813c82578850179b49b1801fdf73b876a7073147109c4`.
El clasificador sólo puede abrir matrices de esas particiones para ajustar.
Usar la arquitectura, semilla y 18 épocas de
[WN8-M](WAKE_ENCODER_MODEL.md). Sin selección por el diagnóstico.
El corte sigue siendo 0,99 inclusivo. Exigir igualdad de los pesos,
objetivos y diagnóstico de dos ajustes en CPU.

La transferencia se mide aparte. En las 1.152 señales de BA15 y 384 de
WN4-V se recuperan las 1.468 ventanas cerradas y las 68 abstenciones de
WN5. Para FJ1 usar [WN7](WAKE_JOURNEY.md) con sus 1.204 ondas, inventario
`d78bdb556b21d6ec07c5f47f3228288f05ef458515b3d851126ae25903c153c9`
y 1.099 cierres. No abrir la reserva ciega. Verificar que ni los originales
ni las ventanas de evaluación se repitan en el entrenamiento o diagnóstico.
Mantener en el recuento todos los cierres ausentes. Hay voces y frases
conocidas. No se postula independencia de los sintetizadores ni del audio
que ven otras variantes.

## Codificación reproducible

- Sólo CPU para Silero con ONNX Runtime 1.24.3, como WN5. Es la única
  diferencia en los paquetes fijados de FA1. No hay VAD del decodificador.
  Revalidar los cinco archivos SI1, sus rutas y las versiones. Usar el
  codificador Turbo FP16 de [WLA1](WHISPER_TRANSFER.md), GPU 0 exclusiva
  de la prueba y dos hilos. Verificar presupuesto FA1 al cargar, cada
  diez entradas y al terminar. No competir con el dispositivo del servicio.
- Medir por ventana desde la extracción hasta recuperar la matriz y
  descartar el relleno. El corte siempre termina en un cuadro completo
  de 1.280 muestras. Retener cuatro pasos de 1.280 coeficientes por
  cuadro en FP16 little endian. Contrastar los bytes de cada entrada y
  de cada matriz en procesos independientes y orden opuesto.
- Registrar versión, modelos, plan, condiciones de carga, distribución
  de tiempo, máximo residente y huellas por posición. Separar las salidas
  de ajuste de las de transferencia. Al consumirlas reconstruir la
  población, verificar los dos recibos y leer cada matriz autenticada.
  Rechazar cambios de entrada, orden, forma o contenido. No guardar audio
  doméstico ni habilitar la inferencia en los servicios.

## Criterios comparativos

Comparar primero con WN5 sobre los resultados autenticados por onda,
usando los mismos cortes, inventario y evidencia temprana de WN4.
[WN6-P](WAKE_POSTERIOR_PAIRS.md) fija el emparejamiento, los desgloses
y los vetos. En FJ1 aplicar [WN7-M](WAKE_JOURNEY_SCORE.md) con WN5 como
referencia y WN8 como segundo lector. La clave histórica del segundo
lector en el cálculo no indica uso de CTC. Conservar separados ambos
informes y sus identidades de modelo. No atribuir la diferencia únicamente
a Turbo porque también cambia la red. Contrastar además los recuentos
con WN6 sobre los mismos inventarios.

Rechazar cualquier cambio de orden que altere las decisiones o el registro
por onda. Para seguir estudiando una opción exigir que pase los vetos de
ambas mediciones, sin nuevas exposiciones, errores de sentido, peticiones
incompletas aceptadas ni pérdidas en los apagados literales acertados.
El clasificador solo es la hipótesis principal. Los brazos condicionados
al nombre son análisis separados. Ni siquiera un resultado favorable
habilita promoción o sustituye los permisos y controles de la casa.
