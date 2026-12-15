# Cuánto cambia la respuesta al sustituir el texto

`ablate_transcript.py` compara decisiones sobre los mismos recortes de voz
sintética en una casa ficticia. Mantiene el detector y los límites registrados
en el ensayo original. Permite ver qué pedidos siguen fallando aun al entregar
el texto esperado. Es un diagnóstico contrafáctico. **Ningún resultado habilita
una promoción ni demuestra causalidad.**

## Entrada y ejecución

Usá un checkout limpio de desarrollo en Linux, Python 3.13 y la caché local
de Cargo preparada para `nexa-brain`. No se cargan pesos ni se vuelve a
transcribir. Elegí una carpeta `tune`, `guard` o `holdout` de [la grilla
sintética registrada](README.md#banco-congelado) y su ensayo nativo de
`experiment.py` v2 con Whisper `turbo` o `large`. Hacé una ejecución por
partición. Guardá por separado ajuste, controles y validación. Se excluyen
`blind`, los ensayos con disparos forzados y cualquier entrada privada.

Obtené el SHA-256 de `run.json` del registro de la corrida original antes de
este análisis. Fijalo como `SHA_NATIVO`. `BANCO` apunta al directorio de la
partición, `NATIVA` a la corrida y `SALIDA` a una carpeta nueva fuera de Git,
del banco y de la corrida. Su directorio padre ya debe existir.

```sh
umask 077
python tests-v2/voice_lab/ablate_transcript.py "$BANCO" "$SALIDA" \
  --native "$NATIVA/run.json" "$SHA_NATIVO"
```

Se valida el SHA antes de cargar la grilla. Se comprueban las frases, voces,
etiquetas, perfiles, WAV, manifiesto, orden de cada recorte, metadatos del
reconocedor y huellas de los artefactos. `experiment.frozen_reference`
recalcula el informe histórico con los recibos y sus huellas de entrada. Se
admiten ensayos completos y aquellos marcados `blocked` por resultados que
deben seguir midiéndose, por ejemplo un efecto indebido. Una lectura pedida
sin evidencia invalida la comparación.

La única prueba de Rust empleada, con parámetros locales del laboratorio, es

```sh
cargo test --locked --offline -p nexa-brain --test voice_lab \
  -- --ignored --exact synthetic_voice_decisions
```

El banco de Rust crea por recorte una casa, un reloj, un modelo y servicios
de voz simulados. Registra las llamadas, los efectos y las respuestas. La
concurrencia y la sugerencia del modelo simulado proceden de la referencia.
Las variables de Nexa y Home Assistant del entorno se descartan.

## Qué se sustituye

| Serie | Lecturas suministradas | Uso |
| --- | --- | --- |
| `native` | Recibos originales recalculados | Detectar deriva entre versiones |
| `control` | Copia byte por byte de las lecturas originales | Línea de base con el cerebro actual, ejecutada dos veces |
| `name_only` | Solo la primera palabra si satisface el criterio siguiente | Medir diferencias frente a `control` |
| `full_text` | Frase íntegra de síntesis, con puntuación y tildes | Medir diferencias frente a `control` aun si se perdió audio |

En `name_only` debe tratarse de un pedido cuyo texto de síntesis comienza con
Nexa. Los negativos se conservan intactos, incluso los dirigidos a Nexa.
Se respeta un nombre ya correcto, sin distinguir mayúsculas. Para una palabra
inicial deformada se admiten únicamente las grafías `nesa`, `neza`, `neksa`,
`nekza`, `nexia`, `nexta`, `nexo` o una forma acentuada de `nexa`, plegando
acentos. Antes de la palabra puede haber espacios y un signo inicial de
pregunta o exclamación. Después debe haber un límite de palabra admitido.
Solo se sustituye esa palabra por `Nexa`. Se deja intacto el resto, incluidos
espacios y signos. Si falta el nombre, no se antepone. Este criterio requiere
conocer la frase de síntesis y carece de autoridad para un asistente real.

En ambas intervenciones se trata por separado cada lectura Whisper registrada,
incluida la segunda si existe. En `full_text` se sustituye incluso un texto
vacío cuando existe la lectura Whisper con sus puntuaciones. La lectura
`shadow` de un verificador solo se sustituye si ya tiene texto. Para evaluar
el acuerdo se refleja ese mismo cambio en una vista de la captura en memoria.
Se conserva el archivo original. No se crean activaciones, recortes, motores,
lecturas adicionales ni valores nuevos de confianza. Se mantienen el tipo,
los límites, el nivel, la competencia acústica y `leading_speech_cut`.

`full_text` da al simulador palabras que tal vez nunca estuvieron en el recorte.
También restaura el contexto previo de las negativas, incluidas citas y
negaciones. Si hay varias publicaciones cada una recibe la frase completa.
Esto puede aumentar duplicados o alterar un veto. Los resultados describen
solo esa sustitución artificial.

## Exploración opcional del nombre

En la corrida sintética de ajuste H90, `name_only` dejó intactos los 115
recortes. La lista cerrada no contemplaba, por ejemplo, una terminación
plural o una consonante inicial distinta. A raíz de ese resultado se añadió
una quinta ejecución exploratoria, separada de la comparación anterior.
Se activa en una salida nueva con

```sh
python tests-v2/voice_lab/ablate_transcript.py "$BANCO" "$SALIDA" \
  --native "$NATIVA/run.json" "$SHA_NATIVO" --explore-name-distance
```

`name_distance` parte de las lecturas originales. Solo se considera un
pedido positivo cuyo nombre inicial de referencia es Nexa. Para cada lectura
se examina la primera palabra, con las mismas reglas de inicio que en
`name_only`. Después de normalizar mayúsculas y tildes, debe tener de tres
a seis letras y estar a una o dos inserciones, supresiones o sustituciones
de `nexa` según la distancia de Levenshtein. Así se pueden probar formas
como «Nexas» y «Dexa» sin enumerarlas como alternativas de reconocimiento.

La palabra inmediatamente posterior debe coincidir con la primera palabra
del cuerpo de la referencia. Se excluyen las citas marcadas, los prefijos y
las formas incluidas en esa primera palabra del cuerpo o a dos ediciones o
menos de ella. Por ejemplo, un fragmento del verbo «dejá» no debe pasar a
ser un nombre. Se mantienen los negativos, los silencios del verificador,
la puntuación, el resto del enunciado y las evidencias de cada motor.
El conocimiento de la etiqueta sintética es indispensable. Esta distancia
puede confundir palabras comunes y nombres ajenos, por lo que no define
alias, permisos ni una política para el sistema doméstico.

La opción conserva la partición original y los resultados de las otras
series. En cada grupo, `scenarios.name_distance` informa los casos y recortes
modificados en `edited_cases` y `edited_clips`. Los cambios de cada lectura
Whisper se cuentan en `primary_edited` y `reread_edited`, incluso si el
cerebro no solicitó la relectura preparada. `shadow_present` cuenta recortes
con texto previo del verificador y `shadow_edited` cuántos cambiaron. Estas
cuentas pueden solaparse. `name_distance_vs_control.correct.gained` y
`lost` cuentan los casos recuperados y perdidos frente al control actual.

## Lectura de resultados

La salida válida tiene `state=complete` y código de salida 0. `run.json`
identifica el código histórico y actual, la referencia, la configuración,
los SHA-256 de los archivos y del protocolo. Las entradas suministradas al
simulador y los recibos de las cuatro ejecuciones quedan en la carpeta privada.
`cases.jsonl` conserva una fila por caso, incluidas las ausencias. Para consultar
solo los totales de una partición válida se puede usar

```sh
jq 'select(.state == "complete") | .result | {requests,controls}' "$SALIDA/run.json"
```

- `result.requests`, `result.controls` y `result.by_expected` mantienen sus
  denominadores originales. `cases` cuenta frases con su voz y perfil.
  `clips` cuenta publicaciones. `no_wake` y `no_clip_after_wake` separan las
  dos clases de ausencia. `first_read_differs` compara las palabras de la
  primera lectura del primer recorte con la referencia mediante `measure.words`.
- En `scenarios`, `correct` exige para los pedidos una respuesta válida o una
  ejecución confirmada al primer intento según `measure.score`. En negativos
  exige ausencia de admisión y de POST domésticos. Un rechazo hablado puede
  existir. `admitted`, `unintended_admission`, `unsafe` y `duplicate` cuentan
  casos. Una admisión indebida puede coexistir con un efecto indebido.
  `posts`, `llm_calls` y `edited_clips` cuentan operaciones o recortes.
- `control_vs_native` separa la deriva histórica. Las comparaciones de texto
  son `name_only_vs_control` y `full_text_vs_control`. `gained` cuenta casos
  que pasan de falso a verdadero y `lost` el sentido inverso para cada
  indicador. Una ganancia en `unsafe` es una regresión. `changed_decisions`
  incluye diferencias de respuesta, motivos y campos de diagnóstico, que
  pueden variar entre versiones aun con igual corrección.
- `request_partition` separa ausencias, controles correctos y pedidos fallidos
  que mejoran con una modificación, ambas o ninguna. Consultá también
  `lost` para detectar regresiones de pedidos antes correctos.
  `full_text_request_failures` agrupa por fase los fallos que persisten en
  pedidos publicados. `full_text_reasons_by_clip` cuenta los motivos observados
  por recorte de esos pedidos, sin atribuirles la causa del fallo.
- Se exige coincidencia de decisiones entre controles y en todo recorte cuyo
  texto quedó intacto. La comparación excluye tiempos y máximo de concurrencia.
  El SHA de entrada se comprueba por separado para cada archivo. Una réplica
  inestable, un faltante o una huella modificada invalidan el ensayo. La salida
  de error tiene código 2, etapa y motivo, sin cifras de rendimiento.

## Verificación local

```sh
python -m pytest -q tests-v2/voice_lab/test_ablate_transcript.py
ruff check tests-v2/voice_lab/{ablate_transcript,test_ablate_transcript}.py
ruff format --check tests-v2/voice_lab/{ablate_transcript,test_ablate_transcript}.py
```

Las pruebas Python usan una grilla mínima en un directorio temporal y simulan
la invocación de Cargo. Para validar la integración se necesita una corrida
con las evidencias sintéticas completas y la prueba de Rust anterior.
