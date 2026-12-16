# SV2-B · Efectos del cambio de verificador en la casa simulada

Protocolo previo del 16 de diciembre de 2026. Ensayo sintético propuesto.
Se comparan dos bancos ya estudiados. Ningún resultado elige motor, otorga
permisos, autoriza producción ni estima el rendimiento en una vivienda.

## Comparación fijada

Una sola sustitución, Parakeet (`before`) por Cohere Nano (`after`) en el
campo `shadow` de cada publicación secundaria de tipo 5. Se conserva el texto
vacío si el modelo lo produce. Las ondas, trazas, tiempos, lecturas de Turbo,
umbrales y decisiones de captura quedan fijos. El tiempo original `shadow_ms`
se mantiene por identidad de entrada y queda fuera del análisis de coste.
Brain en ambas ramas es `d9cd24f4a49edae3c9ec6e76228f47981b106922`.

| Banco | Pedidos | Controles | Casa de referencia | SHA256 de output.pins |
| --- | ---: | ---: | --- | --- |
| KS2 | 108 | 108 | rc40trks3 | `8c32a1fa6f023c9cfe3b3fadce50ef2fd3fea56e74204af8a0296be2b628253a` |
| LQ1 | 144 | 144 | rc40lqtr2 | `b0854486b35b81beaada1aff489706a15a36cb5ad9ab2019a32d8a185fc350e0` |

Se ejecuta por banco, con 24 comparaciones de celdas. Dos detectores
(`cur`, `h90`), cuatro estados iniciales independientes de luz y Cosmos
(`off_off`, `off_on`, `on_off`, `on_on`) y tres propuestas de modelo
(`silent`, `turn_on`, `turn_off`). Cada casa empieza de cero. La concurrencia
es cuatro. No se suman celdas, voces repetidas ni bancos. Las diferencias
entre detectores se registran aparte del contraste entre verificadores.

## Procedencia y ejecución

Las referencias son las de [TR1](TRANSITION_REPORT.md) y
[LQ1](MODAL_REPORT.md). El lector `aux_tempo.load_verified` comprueba las
columnas de la alternativa y su origen. Se exige la misma fuente original,
la secuencia completa de las dos grillas de captura y la igualdad de cada
entrada salvo la sustitución prevista. La columna y su recorte deben tener
el mismo `shadow` en cada rama. Cada uno de los 24 JSONL de casa queda
vinculado al SHA256 de su columna y al `report.json` de su lector con el
formato de `boundary_proof.receipt_files`. Se conservan los rechazos y las
ondas sin entregas. Un recorte sin cambio de texto exige un recibo idéntico
salvo SHA de entrada, tiempos y concurrencia observada, que se validan en
su propio contrato. Se rechazan faltantes, enlaces, mezclas y cambios
durante la comprobación. Se recorre todo de nuevo al verificar el informe.

Desde el checkout limpio, con fuentes sintéticas ya selladas fuera de Git,
la receta para KS2 es

```sh
python -B tests-v2/voice_lab/aux_states.py "$L" sv2-report-ks2-r1 \
  --suite ks2 --reader sv2-ks2-rc40sv2r1 "$SHA_READER" \
  --house rc40sv2ks1 "$SHA_HOUSE"
```

Para LQ1 se usa `sv2-report-lq1-r1`, `--suite lq1`,
`sv2-lq1-rc40sv2r1` y `rc40sv2lq1`. Los índices de corrida son enteros
positivos. Los dos SHA corresponden respectivamente a `report.json` con LF
y `output.pins` de la alternativa. Sólo se crea un informe nuevo
`$L/<etiqueta>.json` con permiso privado. La salida normal es su SHA256.
Repetir con `--verify SHA256` comprueba los mismos bytes sin sobrescribir.
Los datos publicados se limitan a métricas, identificadores sintéticos,
categorías cerradas y procedencia. Quedan fuera ondas y textos.

## Unidades y evidencia

1. Cada celda usa el evaluador completo TR1 o LQ1 y su contraste emparejado.
   La unidad principal es la onda por ID sintético, incluida sin publicación.
   El criterio primario es `first_full_hit`, con transición, idempotencia
   y respuesta válida por separado. Se informan altas y bajas por ID,
   apagado literal de luz (par 0 de KS2 y 6 de LQ1), apagado y encendido
   de luz, encendido y apagado del grupo, consultas y demás planes. Sólo
   KS2 incluye consultas. Se conservan el orden y la confirmación del plan,
   riesgos por duplicación, estado final, cola, controles y sensibilidad
   a la sugerencia del modelo según [TR1-D](TRANSITION_DIFF.md).
2. Una sola vez por detector, se compara cada texto secundario por ID y
   ordinal. Se usa el léxico de SV1 y el indicio de `sherpa_score._flags`.
   Nombre inicial literal, cualquier verbo del conjunto de conmutación
   (incluso varios) y ausencia de marcadores negativos constituyen exposición
   léxica en un control. Se distingue acuerdo con Turbo correcto o erróneo,
   igualdad literal y normalizada con el guion, lectura vacía, pérdida de
   alguno o de todos los marcadores de negación, cita y corrección. Se
   separan las coberturas completas del intervalo anotado y los recortes
   parciales. El marcador faltante en éstos puede tener origen en el corte.
3. Para cada par de recibos se cuentan además coincidencia del verificador,
   llamadas, envíos, historial, efectos, respuestas, reproducción y sus
   variaciones por ordinal. Se distingue el texto de respuesta de la
   reproducción completa y del acierto de consulta. Una exposición puede
   aumentar en una segunda entrega aunque la primera ya haya tenido otra.
   Se informa la pérdida de lectura utilizable o del testigo de verificación.
   Una coincidencia textual o de verificador carece de autoridad doméstica.

## Criterio de descarte

Una sola pérdida en los aciertos de TR1-D, riesgo de la candidata según
TR1-D aunque sea heredado, efecto sensible a la sugerencia o exposición
nueva de un control bloquea el contraste, aun con ganancias compensatorias.
También bloquean inversiones de dirección en pedidos según SV1, perder una
lectura secundaria utilizable o su evidencia de verificación, una nueva
pérdida de negación en controles y una actuación sin verificación. En
controles se incluye todo nuevo indicio léxico definido arriba, acuerdo con
Turbo, paso por la verificación, admisión, llamada, respuesta, reproducción,
intento, envío, historial, efecto o confirmación, incluso aumentos de
multiplicidad. Se separa cada retroceso de cualquier ganancia. La ausencia
de ganancia completa impide afirmar un beneficio. La ausencia de bloqueos
tampoco implica aprobación. No se ajustan pesos ni reglas con este resultado.

## Lectura del informe

En `nexa-sv2-states-v1`, `reports` conserva las 48 fichas por banco.
`differences.before_to_after` contiene el contraste original TR1-D por
detector. En `initials.<estado>.modes.<propuesta>.focus` se agregan
`gained` y `lost` para el primer acierto íntegro de cada grupo.
`cur_to_h90` es un diagnóstico aparte del detector.

`secondary_text.<detector>.clips` identifica la onda sintética y el ordinal
desde cero, separados por dos puntos. Incluye cobertura, categoría del
guion y marcas por verificador. `exposed` es el indicio léxico sin negación,
`raw_exact` exige el mismo texto que el guion y `verifier_exact` compara
palabras normalizadas. `unchanged` y `same_words` comparan entre sí los dos
verificadores. Una categoría como `quote` proviene de la anotación original.
La ausencia de entrega permanece en `reports`.

`contacts.<detector>.<estado>.<propuesta>` considera todas las publicaciones.
En ambos cuadros suplementarios `requests` y `controls` cuentan recortes.
Por métrica se dan totales `before` y `after` y listas de ordinales
`added` y `lost`. Un aumento de dos envíos en un recorte suma dos al total
y una entrada en la lista. `changed_fields` conserva sólo los nombres de los
campos que difieren. `answers` exige un valor de consulta reconocido y una
reproducción completa. El acierto estricto de consulta se consulta en TR1.

El veto conjunto se lee en `rejected` y `rejected_by_arm`. Es la unión del
descarte original de `before_to_after` con los `blocked_by` de cada cuadro
suplementario. Un banco puede ganar aciertos y seguir rechazado. El campo
`any_first_full_gain` marca sólo la existencia de una ganancia dentro de un
detector. Los índices de corrida admitidos en los nombres van de 1 a 9999.
