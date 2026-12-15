# Alcance del verificador de verbos v1

Diagnóstico posterior al [prerregistro](VERB_CTC.md) de `6984bbf6` y al
código de `fe004251`. Estas comprobaciones usan secuencias de símbolos,
logits ficticios y archivos sintéticos de prueba. Se ejecutan con
`pytest -q tests-v2/voice_lab/test_verb_ctc_qa.py`. No modifican el
verificador, la grilla ni el criterio de selección.

## Vetos por subcadenas

La rama conservadora se abstiene cuando detecta una subcadena rival en
cualquier posición. Con un camino CTC de probabilidad uno, agregar
«cocina» o «pasillo» activa /si/, «lavadora» o «aspiradora» activa /ora/,
«estante» activa /esta/, «parque» activa /ke/ y «horno» activa /no/.
En esos siete contraejemplos la rama léxica sigue reconociendo *prender*.
Dos oportunidades independientes de /si/ con probabilidad 0,013 cada una
ya acumulan 1 − 0,987² = 0,025831, por encima del veto 0,025.

En nueve transcripciones fonéticas ideales de los nueve mandatos objetivo
distintos de `tune` hubo cero cruces de esos dos vetos. Esta prueba no
estima una tasa acústica. Para contar los mandatos con evidencia rival en
la corrida original se pueden sumar los tres grupos de `full_tune`.

```sh
jq -e 'select(.schema == "nexa-verb-ctc-v1" and .status == "completed")
 | .reports.full_tune.by_group
 | [.prender, .encender, .apagar]
 | {mandatos: map(.n) | add, rival: map(.rival) | add,
    no: map(.no) | add}' "$D/verb-ipa/run.json"
```

Los dos conteos pueden solaparse. El informe v1 tampoco permite aislar
cuántas abstenciones produjo exclusivamente un veto. Para otro ensayo
sobre ajuste, contrastar las mismas órdenes con y sin esos destinos,
conservar las correcciones posteriores y medir la posición relativa de
cada rival al verbo. Restringir todos los vetos a antes del verbo perdería
«apagá la luz, mejor no». Esta hipótesis queda sin aplicar.

## Comprobaciones de contrato

- `initial_ctc.py:202–219` convierte logits a float64 antes del softmax
  sobre las 392 columnas. Una masa inválida deliberadamente inyectada
  en el autómata se rechaza. La entrada normal de 12 segundos con logits
  float32 simulados conserva también la masa del símbolo ajeno al léxico.
- `experiment.py:237–273` comprueba cada WAV antes de crear el motor.
  Alterar el último archivo de ajuste detiene el ensayo sin inferencias.
  `name_controls.py:421–424` admite SHA-256 solo en minúsculas.
- `verb_ctc.py:108–114` desempata por el **mayor corte**. El campo
  `blocked` usa el ajuste y los WAV completos de validación definidos en
  el protocolo. Los recortes y controles se informan aparte.
- `rate_views.py:303–307` distingue `both` y `none`. La clave
  `absent/0->1` representa ausencia de «no» en la referencia, ausencia en
  Turbo y presencia fonética en IPA.
- La tabla de prueba cubre todas las variantes de símbolos requeridas y
  verifica que una ausencia impida construir el detector. Los tokens con
  diacríticos o compuestos fuera de las clases declaradas consumen masa
  sin completar el patrón. Su efecto acústico requiere medir el modelo.
