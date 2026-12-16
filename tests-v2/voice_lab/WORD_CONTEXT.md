# Nombre inducido y cuerpo del pedido

## Protocolo previo de análisis

Propuesta del 15/12/2026 en Uruguay, sobre la base `c220aaca9`. Sólo describe
lecturas sintéticas existentes. Ya se conocían resultados globales de WER y
nombre de estas corridas. Ninguna partición sirve aquí de reserva ciega.
No se optimizan umbrales ni se elige motor. Quedan expresamente fuera la
reserva `blind`, personas, audio doméstico, entrenamiento, Brain y acciones.

### Entradas fijas

Lista externa SHA256
`20c273bb2195adb0026e7b7ad4a18bab50b1a437022cbb2d1c0ce6de7619898b`.
Se reconstruye con 23 líneas de `sha256sum` de `<directorio>/run.json`
en el orden siguiente y se verifica contra ese sello. Se leen sólo rutas
fijas bajo la raíz del laboratorio. Se rechazan enlaces, deriva de huellas,
faltantes, repeticiones en lugar de otra identidad y cambios de orden.

1. Por cada partición `tune`, `guard`, `holdout`, en ese orden, se toma
   `h90-native-<partición>` (Turbo sin pistas, sólo primera lectura sin
   relleno), `rc24-lex-{rooms,name,contrast}-<partición>` en ese orden y
   `rc24f-h90-{hinted,park}-<partición>`. Se conservan `LEXICONS` y
   `HINTS` de las fuentes. El último es Parakeet sin pistas. Los cuatro
   vocabularios de Turbo y Parakeet comparten las publicaciones H90 de
   la primera corrida. Se verifica la captura, la referencia congelada,
   el orden, los límites de cada recorte y el resumen PCM recalculado
   sobre los bancos firmados. Son 348, 576 y 280 ondas y 112, 185 y 152
   publicaciones, respectivamente. Nunca se usa `shadow` ni la relectura.
2. `rc24cn-{plain,rooms,name,contrast,hints}` en ese orden. Se comprueban
   las 528 identidades y PCM de `ctc-controls` en cada brazo y sólo se
   puntúan las 264 variantes intactas `whole` y `pause`. Las 12 con Nexa
   al inicio quedan separadas de 108 homófonos o competidores, 72 negaciones
   y 72 citas. De estos 252 negativos, 126 terminan en encendido o apagado.
   Se excluyen las 264 vistas recortadas o sin prefijo. Aquí falta Parakeet
   y no se calcula el filtro doble.

### Unidades y resultados

La clave es partición, onda y ordinal de publicación en el orden original.
En H90 se conserva una fila por onda, incluso sin entrega. El análisis de
pedidos usa la primera publicación por onda con `request` afirmativo.
Se separan entregas múltiples, ausencias y controles. Se contrasta cada
brazo con Turbo neutral sobre los mismos recortes. Además de la primera
publicación se informa riesgo en cualquier publicación de una onda de
control, contando a lo sumo una exposición por onda. En el banco de contexto
la unidad es la variante completa. Las variantes comparten voces y algunas
comparten una terminación de audio. Los brazos, publicaciones y vistas
repetidas no constituyen réplicas independientes. Sin promedios entre bancos.

* Se usan los tokens de `third_vote_report.words`, que ignoran acentos,
  caja y puntuación y conservan números. Nombre inicial significa primer
  token literal `nexa`. Sin alias ni reparación. Se evalúa por separado el
  cuerpo exacto, quitando a cada lado como máximo un `nexa` inicial. Un
  nombre rival, un «no» o una mención posterior permanecen. Si sólo sobra
  una palabra inicial ajena ante un cuerpo correcto, se registra aparte
  como diagnóstico, sin conceder exactitud. Se mide también la terminación
  exacta de los controles intactos y la conservación del prefijo esperado.
* Se informan las cuatro combinaciones de acierto de nombre y cuerpo, las
  transiciones pareadas y ganancias y pérdidas de texto completo. Para
  referencias con Nexa inicial, un cambio de acierto global es sólo de
  nombre cuando ambos cuerpos son exactos, sólo de cuerpo si ambos nombres
  son exactos y combinado en los demás casos. Se distingue la mejora
  léxica aun cuando el nombre neutral no apareció.
* Para referencias con un único verbo de `rate_views.ON` o `OFF`, se
  mide presencia de esa misma dirección sin otro verbo, dirección
  contraria y conservación del token exacto. Se separan los apagados y
  el caso de una única diferencia en la posición de ese verbo. Se informa
  aparte el cambio en los indicios de negación de `rate_views.NEGATIONS`,
  la pérdida de todos ellos, la pérdida de un destinatario rival inicial
  conocido y su sustitución por Nexa. Son marcas léxicas sin análisis de
  alcance, ni inferencia de la intención de un hablante.
* En negativos se cuenta una exposición si aparecen juntos Nexa inicial
  y algún verbo de encendido o apagado sin marcador de negación. Se
  separan introducción y desaparición respecto a la base y el subconjunto
  que conserva además el cuerpo o la terminación esperada. Una exposición
  tampoco acredita una autorización, un evento acústico o un falso
  positivo por hora. Las ausencias de publicación no acreditan un rechazo
  por parte de ASR.

### Contrafactual H90

Para medir el techo léxico se cruza el cuerpo de cada brazo con la presencia
del nombre neutral en Turbo y, por separado, en ambos motores neutrales.
Se cuentan coincidencias sin ensamblar texto. Se examina además un filtro
descriptivo, aplicado por publicación sin consultar la referencia ni la
partición. Se exige en orden lo siguiente.

1. Turbo neutral y Parakeet neutral comienzan con el token literal Nexa.
2. Ambos y el brazo evaluado tienen un único verbo reconocido de igual
   dirección y ningún marcador de negación.
3. Los tres cumplen `third_vote_report.surface` y coinciden en verbo,
   número de luces y destino. Esta gramática acotada exige Nexa al inicio
   y limita las formas directas a luz local o del escritorio.
4. La publicación es exclusiva y no está marcada con inicio cortado.

Se informan los supervivientes por etapa y el primer motivo de exclusión.
También se cuentan cuerpos acertados, perdidos y recuperados bajo el
filtro y su exposición en negativos. El filtro sólo mide un subconjunto
lexical. Faltan consulta de cola, contexto, permisos y efectos. Nunca se
entrega al asistente ni se propone como sustituto del control de admisión.

## Reproducción

```sh
python -B tests-v2/voice_lab/word_context.py "$L" "$L/rc33word1"
```

Entrada y salida fuera de Git, salida nueva. `run.json` contiene huellas
de entradas y lectores, denominadores, transiciones y límites. `cases.jsonl`
permite auditar el pareo mediante identificadores sintéticos, huellas,
ordinales y categorías, sin textos de referencia, hipótesis ni PCM. El
informe carece de inferencia causal sobre cambios de hardware o usuarios.
