# SV1 · Vinculación de lecturas sintéticas a los recortes H90

## Contrato de entrada

`shadow_inputs.load(root: Path, split: str)` lee un solo banco por llamada.
La raíz debe ser absoluta, canónica y externa a Git. Se aceptan `tune`,
`guard` y `holdout`. El cargador devuelve la misma tupla de cuatro elementos
de [VP2](verifier_io.py), con una selección fija de columnas en la última.

* `corpus` es el diccionario del manifiesto completo por ID original.
  `events` y `frozen` son listas en el orden original de las capturas y
  lecturas Turbo. Se conservan ambas lecturas, tiempos y metadatos de Turbo.
* `alters` está indexado por ID de publicación tipo 5. La columna `base`
  conserva el registro VP2 de 320 + 320 ms, incluidas sus claves originales.
  Cada columna siguiente contiene exactamente `text`, `latency_ms` y
  `cpu_ms` de la primera ejecución archivada. El orden es `moon`, `ctces`,
  `rnnte`, `canary`, `omni`, `nano`, `cohere`, `adapted`. Una lectura
  vacía se conserva. No se añaden probabilidades ni se elige un ganador.

| Banco | Ondas | Entregas H90 | Tipo 5 | SHA-256 de VP2 |
|---|---:|---:|---:|---|
| tune | 348 | 112 | 68 | `e218db53495fd98be98b41309056b4097b5bbe78107deb5a8a413d78547b4136` |
| guard | 576 | 185 | 88 | `43e83b55e8aa16fdd26c7ec69fcd7c202859532acb068281e82125b3b5930edf` |
| holdout | 280 | 152 | 46 | `423d0f5bb981fa0f4249ee4d8e0d184baaf6e624ab36a44a85649faf30879f43` |

## Evidencia comprobada

Se reutilizan [sherpa_inputs.load](sherpa_inputs.py) y
[verifier_io.bind](verifier_io.py) sobre `<split>/manifest.jsonl`, sus WAV,
`rc25pre2-h90-<split>/capture.jsonl`, `rc26rb1/h90-<split>/reads.jsonl` y
`rc36vp2extract1/<split>.jsonl`. Se verifica la coincidencia literal de base
y réplica de VP2 con el verificador original. También se comprueban todos
los recortes tipo 1 del banco antes de devolver las columnas tipo 5.

La raíz de confianza de [SM1R](SHERPA_MATRIX.md) es el SHA-256
`536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368`
de `rc37sm1rerun1/output.pins`. Sus 18 entradas comprenden `commit`,
`preflight`, ocho índices y ocho archivos de tiempos. Cada índice fija
`report.json`, cuatro archivos de lecturas y cuatro de repeticiones.
Sólo se abren nombres previstos por el código. Se verifican las huellas
del inventario completo y las identidades de archivo al terminar. Sólo
se reconstruye el audio sintético del banco solicitado.

El SHA-256 de `verifier_io.encode(sherpa_matrix.lineage())` en el commit
`222af8b30975543ed128f504acccd07c4588ff3c` es
`f509f2abc3a19f3828f997085d4fc5e135d113e7e8c77c03152a4a06c67c482a`.
Se comprueban los informes contra esa revisión, los recursos de cada
modelo y las huellas de la extensión y del adaptador. `adapted` es el
control de Cohere con la compilación de Nano. Debe distinguirse del brazo
`cohere` en la evaluación. Se admiten los 16 avisos de Canary sobre la
alternativa al fin de secuencia. Se exigen cero errores nativos y ausencia
de deriva declarada en los cuatro grupos.

Para el banco solicitado se recalculan la firma de entrada de
[sherpa_matrix](sherpa_matrix.py), el orden, tipo, tamaño y huella del PCM
por recorte y los resultados de [sherpa_score](sherpa_score.py).
La repetición de cada posición múltiplo de 29, incluida la primera, debe
coincidir textualmente con su lectura original. Los tiempos pertenecen a
la ejecución histórica. La verificación no ejecuta modelos, modifica
archivos, concede permisos ni prueba efectos en dispositivos.

## Prueba local

Desde `tests-v2/voice_lab`, ejecutar `python -B -m pytest -p no:cacheprovider
-q test_shadow_inputs.py`. Los ensayos usan rampas enteras pequeñas,
motores ficticios e inventarios temporales. La prueba sobre los archivos
sellados se realiza por separado en el laboratorio.
