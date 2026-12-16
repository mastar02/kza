# BA3-C · Cruce de P12 y verificación fonética en dos bancos sintéticos

Estado propuesto. Protocolo anterior a la implementación y a medir la
hipótesis. Base `79ec300a04517c19872ccee475714b6b4d0c21df`. Laboratorio
local de CPU, sin entrenamiento, cambios de detector ni permisos. Pregunta
única sobre las mismas ondas completas. ¿Qué primeras detecciones de P12
conservaría un veto fonético fijo que exige Nexa al inicio?

## Procedencia fija

Bajo la raíz externa se requieren los siguientes SHA-256.

| Archivo | Huella |
| --- | --- |
| `ctc-controls/manifest.json` | `38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c` |
| `rc24c-ipa/run.json` | `79da16b59a3b955c62f8e2972f5ad78a6061a6a98fa136ece19b0a2039bb7e6a` |
| `rc36hf2bank1/bank/manifest.json` | `cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da` |
| `rc36hf2eval1/compare.json` | `b20e554471c186ecd73ccc5b1324313c6241b33d33731d5e3f3fa8c774de9205` |

Se verifican los activos de `wake_contrast.fixed_inputs(assets, False)`
y `ctc_crops.PINS`, los manifiestos, las ondas y las fuentes antes y
después. Se controlan la secuencia de PCM del ensayo IPA anterior y el
primer cruce de cada señal HF2 respecto del informe de referencia. No se
generan muestras ni se consultan reservas nuevas.

## Relojes, motores y regla

* P12 procesa S16 mono a 16 kHz, dividido por 32768 en f32. Se reinicia
  el historial OWW en cada onda. Se reutilizan la ventana de 12 cuadros
  y la comparación inclusiva f32 de 0,90 de `wake_contrast.scan`. Cada
  cuadro dura 80 ms. Se conserva exclusivamente el primer cruce. La
  referencia es P12 solo con un hilo de inferencia.
* En `name_controls` se reproduce `wake_contrast_v2.Pair`. Se anteponen 30
  cuadros de ceros, se completa el último cuadro y se añaden 10 cuadros
  de ceros. Se excluyen los cruces del prólogo del laboratorio y se
  conserva su historia. El primer índice posible es 1 del reloj original.
  En HF2 se usa el WAV sin añadidos. El primer índice posible es 12.
* IPA evalúa cada PCM S16 original completo, sin añadir ni quitar muestras,
  con `ctc_crops.Engine`, dos hilos y `Rule(0.025, 8, 0.25)`. Se comprueba
  que coincide con `fit.selected` del informe sellado. Se ejecuta también
  si P12 no cruza. Se conservan las masas suficientes para recalcular
  exactamente el veto sin modelo.
* La intersección sólo conserva el primer cruce si IPA lo admite. No se
  buscan segundos cruces. Se separan ausencia, prematuro, oportuno y tardío
  según el extremo del cuadro respecto de `(inicio, fin + 800 ms]`. En HF2
  se usan las marcas de síntesis y la posición relativa de menciones. En
  `name_controls` se usan los márgenes nominales de síntesis de 320 y 640 ms.
  La vista parcial empieza directamente en el fragmento previo, sin el
  margen inicial. Son límites de generación, no fronteras fonéticas medidas.
* Oportuno describe el cruce de P12 conservado a posteriori. La decisión IPA
  utiliza toda la onda, con el silencio final y las mezclas que contenga.
  Se informa aparte si la decisión conjunta sería oportuna aun esperando
  hasta el final del WAV, sin sumar tiempo de cómputo. Se miden carga,
  tiempo de pared, CPU, percentiles y coste relativo a la duración. No se
  infiere una latencia de producción.

## Denominadores y descarte

Se procesan 528 entradas de `name_controls`, en orden de grilla y vistas.
Los 12 Nexa completos incluyen 6 órdenes de encender o apagar, 3 consultas
de hora y 3 pedidos de mantener el estado. Los 252 negativos intactos sin
nombre inicial incluyen 108 rivales y 144 negaciones o citas previas, enteras
o con pausa. Se informan aparte los 120 nombres recortados, los 72 contextos
parciales y los 72 contextos ausentes que son gemelos exactos de los 12
Nexa completos. Se exige igualdad de resultados para PCM idéntico. No se
cuentan los gemelos como aciertos ni como negativos intactos.

Se procesan también las 512 ondas HF2, con sus cuatro voces y cuatro perfiles.
Los 192 pedidos incluyen 128 órdenes y 64 consultas. Los 256 negativos
intactos sin nombre inicial son 192 rivales fonéticos y 64 menciones. Otras
64 frases empiezan con el nombre correcto y no contienen un pedido válido.
Sus cruces son exposición acústica aunque el nombre se haya reconocido bien.

Se comparan P12, IPA y la intersección por tipo, voz, perfil y vista.
Se contabiliza cualquier cruce en un control. Un cambio de temporización
no puede quitar una exposición. Se bloquea la hipótesis si se pierde un
solo cruce oportuno de un pedido completo, si aparecen nuevas exposiciones
o si en algún banco no baja estrictamente el total de cruces en negativos
intactos. Se publican también las exposiciones residuales, los gemelos y los
cambios por cada pareja. Una discrepancia de procedencia, integridad o
referencia invalida el contraste. Ningún resultado autoriza actuar ni
informa por sí solo sobre la intención, el destino o la ejecución.
