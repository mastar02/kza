# LP5-S — Oportunidades acústicas independientes del disparo

Propuesta sobre `552dcbfa`, antes del barrido. Para las 1.204 ondas de
`journey_inputs.bank` (80 referencias, 142 variantes, 982 controles),
¿cuántas contienen una ventana compatible con el margen de LP5? Se cuenta
cada onda una vez por indicador y también cada posición posible de W0.
No hay selección por reconocimiento, resultado de casa ni recortes previos.

## Señal y denominadores

- Usar `journey_crops._tracks`, escena `solo`, escritorio, sin desplazar,
  normalizar, añadir, quitar o repetir muestras. Verificar SHA, cabecera mono
  S16LE de 16 kHz y bloques enteros de 1.280 muestras. El cuadrado de cada
  entero y su suma por cuadro caben en 41 bits. Con escala potencia de dos,
  dividir la suma por 1.280 y por 32768², raíz en f64 y conversión a f32
  reproduce `dsp.rs:17–28`, incluso en el extremo negativo.
- Silero fijado por WN4, ORT 1.24.3 CPU. `wake_complete_window._peaks`
  empieza en frío una vez por onda. Iguala el calendario de
  `hw/onnx/mod.rs:120–156`, contexto 64, paso 512, máximo de los 2/3
  bloques que terminan dentro del cuadro, sin completar el último resto.
  Se considera un proxy hasta comparar salidas nativas bit a bit. La falta
  de una probabilidad válida o un PCM no canónico invalida la corrida.
- Cada W0 de índice 24 hasta el último cuadro inclusive se prueba una vez
  con sus 24 anteriores. Los primeros 24 o menos se excluyen explícitamente.
  W0 necesita lecturas válidas, pero no integra las tres de voz del inicio.
  La primera anterior con VAD ≥ 0,35 debe caer en [9,12] para retener 15 o
  [4,7] para retener 20, posiciones relativas a los 24. Aplicar la regla
  acústica de `runtime/late_prefix.rs:28–94` con las constantes f32 de LP5.
  Informar el primer veto en orden de ausencia de voz, posición, VAD de
  los tres, nivel de los tres, VAD anterior, cero, exceso antes del enlace
  y enlace demasiado alto. Contar aparte los enlaces débiles admitidos.

## Interpretación

`late_prefix_screen.run(root: Path)` devuelve sólo agregados y huellas.
`all`, `by_cohort` y `by_control` separan las poblaciones. `either`
es la unión sin duplicar ondas de `keep15` y `keep20`. En `idle` se exige
además que la base eligiera ese largo suponiendo reposo, sin cruces previos,
reproducción, cortes ni pérdidas. El p20 usa los últimos 125 niveles con
VAD < 0,20 incluido W0 cuando corresponda (`runtime.rs:2859–2869`).
La diferencia se cuenta. No se conocen el ruido adaptado real, la
procedencia, los permisos, los vetos de cláusula o deuda ni la competencia.
La unión sólo acota la prueba acústica sobre esta traza fija. No es una cota
universal de ejecución, una publicación ni una mejora de transcripción.

Contrastar el inicio base y el ampliado cuatro cuadros con el inicio de
síntesis. Una pérdida positiva de hasta 5.120 muestras es geométricamente
recuperable. Separar margen insuficiente, comienzo ya cubierto, W0 anterior
al inicio y margen íntegramente posterior a la señal. Comparar por separado
la marca de inicio desplazada ±1 cuadro (contar fuera de dominio), mover
W0 ±1 conservando el largo supuesto (contar bordes), y mover una sola
frontera acústica por vez ±1 ULP f32. Estas sensibilidades no eligen ajustes.
Los indicadores existenciales por onda pueden solaparse. Sólo los recuentos
por posición de cada partición se suman. No exportar identificadores, tiempos
individuales, audio ni texto. No se cambia LP5 ni se habilita ninguna acción.
