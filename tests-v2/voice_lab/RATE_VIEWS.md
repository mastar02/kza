# Dos velocidades adicionales en el mismo recorte sintético

## Protocolo fijado antes de medir

Se investigará si un cambio pequeño de velocidad y tono permite que Turbo
recupere palabras perdidas. El experimento es exclusivamente acústico y de
transcripción. No consulta el hogar, no vuelve a ejecutar el detector, no
envía frases al cerebro y no modifica la reproducción del asistente.

1. Conservar los límites y el PCM mono a 16 kHz de cada recorte H90. En
   el ensayo separado de confusores conservar el WAV completo de cada
   control. Usar el primer texto neutral archivado y su tiempo original
   tras comprobar versiones, opciones, pesos, huellas, orden y longitudes.
   Se mide la conservación exacta de la lectura archivada. La estabilidad
   de una inferencia neutra repetida queda fuera del ensayo.
2. Generar dos vistas por entrada, fijas a 0,94× y 1,06×. Sus longitudes
   son el techo de N × 50/47 y N × 50/53, respectivamente. Aplicar en CPU
   el mismo filtro polifásico de sinc con ventana de Kaiser, parámetro 10
   y 48 lóbulos por lado. Compensar el retardo del filtro y usar ceros
   fuera del recorte. Mantener el nivel, limitando al intervalo de PCM
   normalizado y contabilizando cada muestra limitada. Alternar el orden
   de las vistas por recorte. No usar las etiquetas para transformar audio.
3. Decodificar ambas vistas con el mismo worker de Turbo FP16, GPU 0,
   español, haz de cinco, temperatura cero, sin vocabulario, indicaciones,
   contexto previo, VAD o relleno. Registrar por separado el remuestreo,
   el reconocimiento y la suma de tiempos de ambas vistas.
4. Normalizar como en el laboratorio. El nombre exige el primer token
   exacto `nexa`, sin alias. Medir por separado la coincidencia del texto,
   el nombre inicial, los marcadores negativos y los verbos de encendido o
   apagado. Una condición obtiene consenso con dos de tres lecturas. Para
   una condición conjunta, ambas partes deben coexistir en cada lectura
   que vote a favor. No se recomponen palabras ni se inventa confianza.
5. En H90 contar el primer recorte de cada caso una sola vez y mostrar
   las pérdidas anteriores a ASR. Procesar también publicaciones repetidas.
   En los confusores separar las menciones posteriores intactas, las citas,
   las negaciones, los nombres rivales y el contexto parcial o ausente.
   Las copias idénticas con prefijo eliminado no son pedidos ni errores
   de destinatario intactos. Ninguna métrica establece autorización.

## Ejecución sin red

Usá un checkout limpio y el mismo entorno de Python que generó las
referencias. Se comprueban Faster Whisper 1.2.1, CTranslate2 4.9.1 y las
versiones archivadas de NumPy y psutil. H90 requiere además el mismo
SoundFile. El remuestreo usa NumPy en CPU. Las dos lecturas adicionales
usan el mismo Turbo local con dos hilos de CPU y GPU 0.

Las variables de entrada apuntan a carpetas externas a Git. `L` contiene
los bancos y pesos, `D` es una carpeta de trabajo existente y cada salida
debe ser nueva. `H90` contiene la corrida nativa correspondiente al banco,
`CONTROLS` los WAV de `name_controls.py` y `PLAIN` la corrida neutral de
`contrast_names.py`. Fijá de antemano los SHA-256 de los dos `run.json`.
Cada comando es independiente.

```sh
R=tests-v2/voice_lab/rate_views.py
CUDA_VISIBLE_DEVICES=0 python "$R" "$L/tune" "$L/assets" "$D/rate-tune" \
  --native "$H90/run.json" "$H90_SHA"
CUDA_VISIBLE_DEVICES=0 python "$R" "$CONTROLS" "$L/assets" "$D/rate-controls" \
  --plain "$PLAIN/run.json" "$PLAIN_SHA"
```

El modo nativo admite exclusivamente H90 de `a332f34e` con umbrales
0,40 y 0,90, los hashes de los detectores originales y los manifiestos
fijados de `tune`, `guard` o `holdout`. Para cada banco se requiere su
propia referencia. El otro modo comprueba la grilla de confusores,
las relaciones entre sus recortes y el perfil `plain`. Ambos verifican
las fuentes relevantes, el modelo Turbo, las opciones, las huellas de
la evidencia y la identidad del PCM antes de medir. Cada fila
de `views.jsonl` registra el SHA-256 del protocolo, de la fila original y
de los tres PCM. El hash de la fila excluye su propio campo `row_sha256`.
No se escriben WAV nuevos.

## Lectura de los resultados

Usá únicamente `run.json` con `state=complete` y `stage=done`. Cada
condición de `result` indica su denominador `n`, su frecuencia `neutral` y
el número de casos en que aparece en al menos una lectura (`any_view`).
Para `slow`, `fast` y `two_of_three`, `gained` y `lost` cuentan transiciones
frente a la lectura original. Un aumento de `opposite_polarity`, por ejemplo,
representa más inversiones. `text_agreement` cuenta transcripciones
normalizadas no vacías repetidas al menos dos veces, incluso incorrectas.
La coincidencia con la referencia se mide por separado en `exact_text`.

En H90, `requests` contempla el primer recorte entregado. `two_of_three_all`
usa todos los pedidos, incluidas las omisiones anteriores a ASR.
`asr` muestra WER por vista, condicional y contando omisiones.
`leading_cut` es un desglose superpuesto y `extra_clips` queda separado.
En los controles, `intact_noninitial` excluye los nombres cortados y los
prefijos parciales o ausentes. `groups` los muestra por separado y
`names` detalla los rivales y las apariciones después de un corte.
No se puntúa el texto completo donde falta parte del original.

Las negaciones son marcadores léxicos. `negative_sequence` compara orden y
cantidad, `negative_before_name` examina la posición y `lost_all_negatives`
registra la pérdida total. La polaridad sigue un repertorio explícito de
verbos. Ni el alcance de una negación ni la intención se infieren de esos
datos. Un voto combina condiciones observadas en cada lectura sin formar
un texto nuevo ni decidir una acción.

`timing` separa los percentiles p50, p95 y p99 de la neutral archivada,
el filtro y la inferencia por vista. `additional_serial_ms` suma ambas
vistas por caso antes de calcular percentiles. La suma con los tiempos
archivados estima el coste en serie. El circuito completo queda sin medir.
El pico de GPU se muestrea cada diez entradas y puede omitir transitorios.
