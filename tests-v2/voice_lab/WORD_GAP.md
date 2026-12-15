# Una pausa después de la vocal del nombre

## Protocolo previo al ensayo

**Propuesto** el 15 de diciembre de 2026 sobre
`0d442a94f3316c288a1efc686d00f0a5c0241500`. Cuando el nombre y la
palabra siguiente se enlazan, el reconocedor puede perder el verbo.
Se contrasta una sola intervención acústica sobre una frontera vocálica
observable. No se presume que una «a» compartida permita reconstruir
«apagá». La ausencia de una segunda vocal explícita obliga a abstenerse,
incluso si eso deja sin cubrir la mayoría de los pedidos.

### Datos congelados

Usar los 977 recortes del [estudio de repetibilidad](PHASE_REPEAT.md)
en el mismo orden. Los tres bancos H90 aportan 112 de `tune`, 185 de
`guard` y 152 de `holdout`. Los confusores `controls` aportan 528.
Mantener todos los SHA-256, identificadores, índices, referencias, copias
de PCM y controles de procedencia de `phase_repeat_inputs.reference`.
Verificar además las cuatro series de `rc30p01`, cuyo `run.json` tiene
SHA-256 `9d524029343c9251f93cb36ec1c5757c8121921af0b0976cf5c52a850a625304`.
Exigir que A, B y el archivo compartan palabras y los tres puntajes.
Verificar antes y después. No usar `blind`, otras ondas ni audio doméstico.
Los bancos son sintéticos y ya se exploraron.

### Frontera fija sin etiquetas

1. Recibir solo el PCM F32 mono de 16 kHz sobre la grilla S16/32768.
   Mantener la conversión S16 exacta, sin normalizar el audio de Turbo.
   Para localizar, usar `initial_ctc.Engine` IPA cuantizado y su
   normalización, las dos huellas de `ctc_crops.PINS`, CPU con dos
   hilos, softmax completo y el anclaje de `ctc_crops.first_gap`.
   Aplicar `ctc_crops.Rule(0.025, 6, 1)` al posterior del nombre,
   descontando coda y rivales. Un recorte menor que un campo de 400
   muestras no tiene evidencia.
2. Exigir también que las primeras cinco emisiones de la ruta codiciosa
   colapsada formen el prefijo IPA de `initial_ctc.Prefix`, con la «n»
   antes del límite de anclaje. Colapsar repeticiones antes de retirar
   blancos. No saltar símbolos ni reiniciar la búsqueda. La sexta emisión
   debe pertenecer a las vocales de `ctc_crops.Boundary`. Entre el último
   cuadro de la quinta y el primero de la sexta debe haber de 1 a 10
   blancos CTC. Exigir probabilidad máxima de al menos 0,25 en cada
   emisión vocálica. Una sola vocal seguida de consonante no da evidencia
   suficiente de la frontera buscada.
3. Tomar los centros `320 * cuadro + 200` de esos dos cuadros, numerados
   desde cero. Comparar la energía S16 en ventanas de 160 muestras
   centradas en cada marca y en cada candidato entre el primer centro
   más 160 y el segundo menos 160, inclusive, con paso 16. Ambas marcas
   deben alcanzar RMS 64. Elegir la energía mínima, luego la menor
   distancia al punto medio y por último el índice menor. Exigir que
   cuatro veces su energía no supere la menor de las dos marcas.
   Los blancos CTC por sí solos no demuestran silencio acústico.
4. Registrar motivo de abstención, masa anclada y rival, marcas,
   confidencias, intervalo de búsqueda, número de centros que satisfacen
   el límite y energía relativa del mínimo cuando correspondan. La ventana
   de 25 ms y el salto de 20 ms acotan la resolución de la red. Ningún
   índice se considera una referencia humana ni un límite de palabra
   garantizado. No ajustar con resultados, idioma doméstico, etiquetas,
   duración esperada del nombre o texto de una lectura.

### Intervención y control

- Leer `neutral` sobre una copia del original. Si hay frontera, leer además
  `gap` con 2560 ceros F32 (160 ms) justo antes de la muestra elegida y
  `prefix` con esos mismos ceros al inicio. Esta última vista controla el
  desplazamiento de todas las muestras posteriores a la marca. En las
  abstenciones heredar la lectura neutral para ambas variantes sin otra
  inferencia, registrarlo y mantener sus denominadores.
- No interpolar, atenuar, recortar, duplicar ni añadir muestras de voz.
  Exigir ceros binarios, longitud, huellas F32LE del original, de cada
  variante y de la recomposición exacta tras retirar solo el intervalo
  añadido, también después de decodificar. Mantener el máximo original de
  476 000 muestras. Ninguna vista alcanza los 30 segundos.
- Una sola carga de Turbo FP16 local con GPU 0, español, haz 5 y las
  mismas opciones neutrales y dos calentamientos de `phase_repeat`.
  Sin sugerencias, VAD, vocabulario, contexto previo ni edición de texto.
  En cada banco, numerar desde cero solo las filas con frontera. Aplicar
  cíclicamente las seis permutaciones de `(neutral, prefix, gap)` en
  el orden de `itertools.permutations`. Las demás solo ejecutan `neutral`.
- Conservar filas, lecturas y huellas verificadas. Publicar el conjunto
  íntegro o un error de etapa. Informar carga, calentamiento, p50/p95/p99
  de localización, preparación, decodificación y coste serial medido,
  CPU, máximo RSS y memoria GPU muestreada disponible. Distinguir siempre
  coste de una lectura real y herencia de una lectura.

### Resultados y regla de descarte

- Comparar `gap` con `neutral` y `prefix`, y `prefix` con `neutral`
  por identidad. Medir también deriva del neutral nuevo frente al archivo.
  Separar cobertura, abstenciones y cambios en los recortes tratados.
  Informar WER con y sin omisiones. Solo el primer recorte suma aciertos.
  Los pedidos sin entrega siguen en el denominador. Conservar publicaciones
  adicionales para examinar exposiciones.
- Usar `measure.words`, dirección, negaciones y marcadores de corrección
  de [TIME_ORIGIN](TIME_ORIGIN.md). Medir ganancias y pérdidas de nombre,
  texto exacto, verbo de encendido o apagado, polaridad y objeto. Cuando
  la referencia tiene un único verbo de ese tipo y un sufijo, definir el
  objeto como todas las palabras posteriores. Para el acierto conjunto
  exigir nombre inicial, un único verbo literal correcto, objeto idéntico y
  conservación de negaciones. No montar una frase con varias lecturas.
- Separar pedidos de apagado, negativos, citas identificadas por grupo
  o indicio léxico, controles con nombre, rivales, prefijos dañados y
  controles intactos. No asignar texto completo a una referencia dañada.
  Mantener los vetos de `time_origin_score.vetoes`, incluidos pérdida de
  nombre, texto, dirección, negación y correcciones. Contar también pérdida
  de objeto o del acierto conjunto, nuevas negaciones en pedidos, pérdida
  de negaciones observadas en una lectura de control y nuevas exposiciones
  en controles. Examinar especialmente nombre inicial con verbo de riesgo
  sin negación (`ON`, `OFF`, «poné», «dejá», «activá», «conectá», «abrí»).
  Una frase de control sigue sin autorizar acciones aunque contenga el
  nombre correcto. Registrar los vetos por fila y las ganancias y pérdidas
  brutas aun si el saldo global mejora.
- Para merecer más estudio, exigir en **ambos** bancos de pedidos,
  contra **ambas** referencias, aumento estricto de textos exactos y
  de aciertos conjuntos y ninguna regresión de WER. Exigir cero nuevas
  exposiciones y cero vetos en los cuatro conjuntos, sin deriva en las
  palabras o puntuaciones neutrales. Cero cobertura no es mejora.
  No inferir causalidad en habla real ni precisión de ejecución. La
  herramienta no contacta servicios, no interpreta órdenes y nunca
  autoriza promoción, cambio de permisos ni acción física.
