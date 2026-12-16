# LL1 · Dónde se pierden los pedidos de luz

Protocolo propuesto el 16 de diciembre de 2026, fijado antes de abrir los resultados.
El análisis es retrospectivo y solo admite el laboratorio sintético de 2.5.33,
commit `6a24039335163fe177252a2bceba6771190d0641`. No lee la reserva ciega,
no ejecuta modelos ni Brain, no escucha audio ni modifica permisos. Los
recibos pertenecen a una casa simulada. El informe no habilita despliegues.

## Universo y comparación

La unidad es el WAV registrado, incluida toda frase que nunca generó un recorte.
Solo se usan `tune`, `guard` y `holdout` de `corpus.py`, con los manifiestos
de `ctc_crops.BANKS`. La cuadrícula tiene 348, 576 y 280 WAV respectivamente.
De los 1204 WAV, 70 piden encender o apagar una luz (`on`, `off`), 40 piden
el ambiente completo (`room_on`, `room_off`), 112 son otros pedidos y 982
son controles. Un ambiente completo incluye Cosmos y requiere ambos efectos
en su orden. Color, brillo, consultas y aclaraciones quedan fuera de los
denominadores de encendido y apagado.

- Conservar por separado los tres bancos y los tres perfiles de propuesta
  del modelo simulado (`silent`, `turn_on`, `turn_off`) con concurrencia 4.
  `silent` significa que no se fuerza una propuesta. Contar llamadas reales
  al doble de prueba por separado. El mismo WAV no suma tres observaciones
  independientes.
- Comparar `cur` (habitual) con `h90` por el mismo ID y SHA del WAV dentro
  de cada perfil. Mostrar ganancias, pérdidas y empates de detección,
  publicación, admisión y confirmación, más cambios de etapa y controles
  con efectos. Contrastar también cada propuesta con `silent` dentro del
  mismo modo. No elegir el mejor clip, perfil ni lectura a posteriori.
- Desglosar las dos direcciones, luz y ambiente completo, variante de frase
  e intensidad o contexto sintético (`near`, `far`, `pause`, `overlap`).
  Las voces y las variantes de una misma frase están relacionadas.
- Conservar todos los controles, aun sin verbo. Marcar aparte las negaciones,
  los dos sentidos en una frase, la dirección opuesta y las citas o menciones.
  Las citas y el habla referida se fijan por posición de frase, desde cero,
  antes de mirar el ASR. En `tune` son 53–55, en `guard` 8–12 y 34–37,
  en `holdout` 18–20, 23, 27, 28 y 31. Son subconjuntos superpuestos.

## Particiones e indicios

1. Mantener para cada WAV el veredicto de `measure.score`, con todas las
   publicaciones y todos los POST. La partición por etapa separa cero
   detecciones, detección sin selección y selección sin publicación. Con
   publicación se conserva la fase de la medida. Verificar que el total
   cierre en cada grupo. Un éxito de luz exige fase `confirmed`, plan
   exacto con el destino correcto, una sola publicación y recibos y efectos
   confirmados por el estado posterior según el contrato de `voice_lab.rs`.
   Una admisión, un POST o una respuesta hablada por sí solos no bastan.
2. Separar, en los pedidos de encendido y apagado fallidos, el primer
   recorte y su primera lectura pedida por Brain. Registrar en orden la
   ausencia de publicación o lectura pedida, texto vacío, coincidencia
   completa, diferencia limitada al nombre, dos sentidos o varios verbos,
   sentido inverso, verbo ausente, verbo distinto y resto del cuerpo.
   No adjudicar un error del reconocedor a un WAV sin lectura. Describir
   aparte los rechazos por ruta, motivo observable, comprobación de fin
   de frase y resultado del verificador. Un motivo ausente sigue ausente.
3. Como indicadores superpuestos, comparar el inicio del primer recorte con
   la marca sintética, un retraso mayor de 100 ms como en `measure.py`, fin
   temprano, inicio marcado como cortado, capturas disputadas y publicaciones
   múltiples. Un recorte tardío no prueba que haya perdido un verbo. Ninguna
   traza sin publicación identifica por sí sola qué filtro la impidió.
4. Usar la normalización y las sondas léxicas de `word_context_score.py`
   para el nombre literal inicial, cuerpo, verbo, polaridad y negación.
   Separar las lecturas primaria y secundaria consumidas de las disponibles
   sin consumir según `reads_used`. El verificador (`shadow`) se describe
   como aportado o ausente. Su texto no demuestra un veto. Registrar
   aparte `multi_rate_gate` y `reason`. Contar cada indicio una vez por
   WAV por fuente y declarar los recuentos por clip como tales.
5. Señalar como pistas para otra prueba las frases completas no confirmadas,
   los cambios limitados al nombre o al verbo y las coincidencias exactas
   de otra lectura con la referencia. Contrastar contra indicios de otro
   sentido, pérdida de negación, controles que adquieren un nombre y
   exposiciones en citas. No estimar cuántos pedidos se recuperarían al
   cambiar una regla. No se reconstruye el decisor de Brain.

## Integridad y privacidad

Las rutas se derivan de un directorio de laboratorio, tres nombres de banco,
dos modos y tres perfiles cerrados. No seguir rutas indicadas por archivos.
Verificar los siete SHA-256 independientes de los listados de `sha256sum`
antes de usar sus entradas. Las rutas absolutas de entrada solo sirven para
verificar el sufijo esperado y la raíz común. Rechazar enlaces simbólicos,
archivos duplicados, mezclas, perfiles o tipos incompatibles, entradas y
recibos ausentes, evidencia alterada o incompleta y cambios durante la lectura.

| Listado en rc33repair1 | SHA-256 fijado |
| --- | --- |
| output.pins | `4c9f5578652eaf6f25da6c464cecbe08f3b582d4b1d871c4a6af9fab0e5e8e4c` |
| cur-guard/input.pins | `aa59a921670b3787ebfc66e9c29a285372a5f05a6cef82d97aa4fab27c89ebd8` |
| cur-holdout/input.pins | `fbe6fc2909c515e980f29a5022b2119ce1b5d1d3e40e59980f39753c0ab99186` |
| cur-tune/input.pins | `d59f93156fd00006be044b4a8357a1fa88f2cca192893550dd8b14214e195040` |
| h90-guard/input.pins | `3ef2f1131ad383196c876208cf167ba4b475e637045c1d66691cb52384ee20fc` |
| h90-holdout/input.pins | `67af9d428ac23c74987382cf3c033f9d786f0a8b8e15896cf28a4b27fa0ca265` |
| h90-tune/input.pins | `76fb2f9c38504b2b24621e88277aac4dfc3e8976b28b1bf9606d66154aa47045` |

Validar la cuadrícula y sus WAV con `experiment.validate_bank`, los enlaces
de captura, lectura y política de `rebind_reads.py`, los recortes por ID y
posición, las huellas de entrada en cada recibo y los 18 informes completos
recalculados con `measure.py`. El límite de confianza son los listados
fijados y la evidencia ya registrada. No repetir la inferencia histórica.
Registrar hashes de las fuentes del análisis y la versión evaluada por separado.

Publicar únicamente al completar la validación. Incluir categorías, posiciones
o identificadores sintéticos, recuentos y huellas. Excluir frases, respuestas,
rutas privadas, datos de usuarios y muestras de audio. Un resultado inválido
debe terminar sin informe utilizable y con un mensaje acotado.

## Ejecución del análisis

El protocolo anterior quedó fijado en `18c1d98c8456ffa4ff7194df7da45b333567dbc4`.
Esta receta usa Python 3.11 o posterior y la biblioteca estándar. Desde la raíz
del checkout, apuntar `LAB` a la copia privada del archivo sintético y `OUT`
a un directorio nuevo fuera de Git. Puede ser un hijo directo de `LAB`.
Los dos directorios deben tener rutas canónicas. Las pruebas usan pytest.

```sh
python3 -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_light_losses.py
python3 -B tests-v2/voice_lab/light_losses.py "$LAB" "$OUT"
```

En `LAB` deben estar los manifiestos y WAV de los tres bancos, las capturas
`rc25pre2-<modo>-<banco>/capture.jsonl`, las lecturas e índices de
`rc26rb1/<modo>-<banco>/{reads.jsonl,rebind.json}` y el lote `rc33repair1`.
En el lote, además de `commit` y `output.pins`, cada carpeta de modo y banco
contiene `input.pins`, los tres `<perfil>.json` y sus `<perfil>.receipts.jsonl`.
No se inicia ningún proceso de voz, Brain, servidor o dispositivo.

La CLI imprime los SHA-256 de `run.json` y `cases.jsonl` tras publicar el
directorio privado en una operación de renombrado. Devuelve 2 si la evidencia
es inválida o el destino ya existe. Se puede verificar una copia reubicada.
Las rutas impresas en los listados siempre se comparan como texto.

- `brain_git` y `release_contracts_sha256` identifican la revisión del lote y
  los contratos históricos del simulador, del despacho y de los códigos de
  rechazo. Estas huellas de referencia pertenecen al commit indicado. Un cambio
  posterior del código Rust no obliga a repetir la simulación.
- `sources_sha256` registra el protocolo, el analizador y sus auxiliares Python.
  Se exige la huella conjunta de las 52 dependencias locales del laboratorio.
  `evidence_sha256` registra 65 nombres relativos y sus hashes. Cada WAV queda
  vinculado por su manifiesto y por la pareja `id`, `sha256` en `cases.jsonl`.
- Los índices de reenlace, las recetas, los hashes de captura, las posiciones
  de recorte y las huellas de los recibos se cotejan contra los archivos
  disponibles. Los contadores originales de hasta dos lecturas se validan y
  llegan intactos a `measure.score`. Para reutilizar la comprobación de
  efectos de `paired_brain_io.validated`, diseñada para una lectura, se le
  pasa en memoria una copia limitada a uno solo en esos dos contadores.
- El lote no incluye los pesos, los informes originales de caché ni todas las
  fuentes nativas de cada reenlace. Las referencias a ellos en los índices
  sellados no permiten volver a verificar la inferencia, las mediciones de
  tiempo o el binario que produjo los recibos. Ningún resultado autoriza
  cambios de permisos, acciones físicas o despliegue.

## Lectura del informe

`by_bank` presenta cada banco y `pooled` combina sus WAV una sola vez por
modo y perfil. La siguiente consulta imprime las pérdidas y los rechazos
de luz y de ambiente completo en los dos modos sin propuesta forzada.

```sh
python3 -B - "$OUT/run.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf8") as stream:
    pooled = json.load(stream)["pooled"]
for mode in ("cur", "h90"):
    for group in ("lamp", "room"):
        data = pooled["runs"][mode]["silent"][group]
        print(mode, group, data["waves"], data["stage"])
        print(data["failed_first_read"], data["failed"]["rejected_by"])
        print(data["failed"]["sources_waves"])
for group in ("on", "off", "room_on", "room_off"):
    print(group, pooled["cur_to_h90"]["silent"][group]["confirmed"])
PY
```

| Campo | Unidad y lectura |
| --- | --- |
| `runs.<modo>.<perfil>` | Separar `lamp`, `room`, `other` y `control`. En cada grupo, tanto `phase` como `stage` suman `waves`. |
| `stage` | `no_detection`, `not_selected`, `not_published` o la fase observada tras la publicación. `phase` siempre conserva la etiqueta original de la medida. |
| `failed_first_read` | Partición de los pedidos de luz o de ambiente sin confirmación. Suma `waves - confirmed`. `unpublished` y `no_read` separan la falta de observación. |
| `evidence`, `failed` | Todos los WAV del grupo o solo los pedidos fallidos. `signs_waves` y `sources_waves` cuentan cada indicio una vez por WAV. Las categorías con cero observaciones pueden faltar. |
| `sources_waves` | `primary_used`, `primary_unused`, `reread_used`, `reread_unused` y `shadow_supplied`. El denominador propio se llama `observed`. Una lectura puede estar guardada sin haber sido pedida. |
| `rejected_by` | Cada dimensión suma `rejected_clips`. `absent` indica ausencia de código y `other` un valor fuera del vocabulario público. `checked_tail_clips` solo cuenta comprobaciones solicitadas. |
| `effect`, `unsafe`, `confirmed` | WAV con POST o efecto observado, con infracción según la medida, o con plan confirmado para su etiqueta. Un control con acción queda expuesto aunque el servicio simulado haya confirmado el cambio. |
| `switches_by`, `control_tags` | Direcciones y contexto de los pedidos, más subconjuntos superpuestos de controles. `reference_on` y `reference_off` son indicios léxicos en un control. |
| `cur_to_h90`, `silent_to_proposal` | `both`, `neither`, `gained` y `lost` cuentan pares del mismo WAV. Una ganancia de `unsafe` o de efectos en controles es un empeoramiento. |

En `cases.jsonl` hay una fila por WAV con los seis resultados del cruce de
modo y perfil. En cada resultado, `clips` respeta el orden de publicación.
Los desplazamientos del inicio y del final están en muestras a 16 kHz.
`start_late_100ms` exige más de 1600 muestras de retraso en el primer recorte.
`leading_speech_cut` recoge una marca explícita en cualquier publicación.

La fase histórica `asr_and_admission` compara la primera lectura almacenada
con la referencia usando la normalización de `measure.py`. El diagnóstico
`first_read` solo usa la primera lectura consumida del primer recorte y la
normalización de `word_context_score.py`. `name_only` incluye un nombre
omitido o sustituido y un prefijo ajeno de una palabra. `verb_absent` significa
que falta un verbo del vocabulario de la sonda. `verb_only_gap` registra una
diferencia limitada a la posición del verbo, incluso si invierte el sentido.

Las pistas `full`, `name_only`, `verb_only_gap` y `exact_vs_inexact_primary`
se pueden cruzar con `opposes_primary`, `negation_lost`, `exposed` y
`opposite_post`. Un desacuerdo solo identifica un rechazo observado si consta
en el motivo del recibo o en la puerta correspondiente. Rescatar un pedido
exigiría una prueba independiente con los controles completos.
