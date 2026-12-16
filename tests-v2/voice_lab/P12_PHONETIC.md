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

## Reproducción

Protocolo fijado en `ac65afd5740d21db6252d8a734051c26bf32d123`. Desde la
raíz de una revisión limpia se usa el Python del laboratorio con NumPy y
ONNX Runtime CPU. `L` es la raíz absoluta del laboratorio fuera de Git.
La salida requiere un hijo nuevo y directo de `L`. Conviene conservar la
huella por separado antes de cualquier traslado.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=tests-v2/voice_lab/p12_phonetic.py
out="$L/rc40ba3c1"
seal=$(nice -n 10 python -B "$tool" "$L" "$out") &&
  printf '%s\n' "$seal" &&
  python -B "$tool" "$L" "$out" --verify "$seal"
```

Se crea únicamente `report.json` con permisos 0600 en una carpeta 0700.
Una corrida completa devuelve su SHA-256 aun si la hipótesis falla.
Un error de referencia o integridad invalida la corrida. La verificación
requiere el mismo commit limpio y los mismos insumos, incluidos los pesos
que se comprueban por huella sin abrir sesiones de inferencia. Vuelve a
calcular la grilla, los cortes de decisión y los agregados. La autenticidad
de las observaciones y de los relojes depende del sello externo. Para
comprobar repetibilidad de inferencia se necesita otra corrida.

* `rows` vincula cada ID sintético y su SHA-256 de PCM con los bits f32 de
  P12 desde el primer cuadro puntuable, las masas IPA, los dos tiempos en
  nanosegundos por etapa en orden pared y CPU, y la decisión. No se guarda
  audio.
* `summary.groups` separa `names` y `hf2`. Para cada grupo se puede
  contrastar `p12_in_window`, `joint_in_window`, `timely_lost`,
  `earliest_late` y los recuentos de exposición en cualquier instante
  `p12`, `ipa` y `joint`. Una confirmación sobre la onda entera HF2
  siempre sería tardía por su cola de al menos 40 cuadros. Tampoco
  convierte un disparo prematuro en una detección oportuna. `joint`
  clasifica el primer cruce original si la verificación posterior lo
  conserva. `earliest` clasifica el instante más temprano de disponibilidad
  del resultado conjunto, suponiendo inferencia de coste cero. Un cruce
  prematuro puede tener verificación tardía. Identificarlo requiere leer
  ambos campos y no cuenta como acierto a tiempo.
* `summary.controls` mantiene el desglose por contexto y recorte de
  `name_controls`. `summary.hf2_pairs` contrasta el cruce oportuno y la
  exposición a un rival con el mismo cuerpo en 192 parejas por voz,
  perfil e ítem. No se deben sumar entre sí cortes por distintos atributos.
* `summary.cost` informa pared, CPU y tiempo relativo a la duración del
  PCM original. `ipa_on_hits` restringe el coste observado de IPA a los
  casos que P12 detectó. No mide una segunda implementación en cascada.
  `summary.blockers` identifica criterios incumplidos y `summary.issues`
  señala los casos sintéticos con cruces oportunos vetados o controles
  que aún cruzan.
