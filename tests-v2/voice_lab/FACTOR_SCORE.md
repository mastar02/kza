# FA1-S · Qué cambia en la segunda lectura de los mismos cortes

## Prerregistro del 16 de diciembre de 2026 UTC

Estado propuesto. Referencia de código `27f1f280c3f4492b95457845616be68c59971ade`.
Antes de observar resultados, queremos separar qué aporta cada cambio al
pasar de `000` a `111`. La hipótesis es que las pistas pueden aumentar el
nombre inicial sin recuperar el verbo y también introducirlo en controles.
El relleno y el VAD pueden cambiar la cobertura de texto o interactuar con
las pistas. Se informarán todas las celdas, sin seleccionar una combinación
por su desempeño. Este análisis léxico carece de autoridad para actuar,
aprobar respuestas, cambiar permisos o diagnosticar la voz en una casa.

### Muestra y unidades

`factor_score.summarize(cases, observations)` recibe un banco completo de
`spanish_inputs.load` por vez, en orden de manifiesto. Se conservan las
348 ondas de ajuste, 576 de control o 280 de la primera reserva ya estudiada.
`observations` debe repetir sus claves en orden y dar para cada onda una
lista cronológica de todos sus cortes, incluso una lista vacía. El productor
verifica identidades PCM y la correspondencia de los cortes con SC1. Esta
API sólo puede verificar la grilla, los tipos y las cotas observables. No
puede detectar un intercambio de dos textos válidos dentro de esa grilla.

Cada corte contiene exactamente ocho claves de tres bits en orden lógico
`pvh`. Los bits activan respectivamente 250 ms de ceros F32 por extremo,
VAD y las pistas de vocabulario de la segunda lectura de pedidos de
`archive/mod.rs`, líneas 789–813. Son 16 000 bytes por extremo a 16 kHz.
Se cruzan los tres factores también para controles, aunque las pistas en
el archivo se reserven para pedidos. Cada valor contiene sólo `text`
(cadena UTF-8), `compression_ratio`, `avg_logprob` y `no_speech_prob`
(flotantes finitos también tras conversión a f32). Un error estructural
invalida la evaluación. Una lectura desfavorable es parte de la muestra.

### Proyección y criterios léxicos

Aplicar en todas las celdas `review/mod.rs:996`, `archive/mod.rs:187` y
`archive/comparison.rs:59–96` en ese orden. Más de 4096 bytes de texto
es fallo de calidad. Dentro del límite, sólo espacio Unicode de Rust o
U+FEFF, o la cadena vacía, da vacío antes de mirar los umbrales. Los
intervalos inclusivos f32 son [0, 0.7] de probabilidad de silencio,
[−1.1, 0] de logprobabilidad media y [0.1, 2.4] de compresión.
Separar legibilidad, rangos numéricos y las tres salidas excluyentes de
aceptación, vacío o calidad. Se presupone respuesta del modelo esperado,
sin simular fallos del transporte, agenda, cifrado o almacenamiento.

1. Usar el primer corte de cada onda y conservarlo aunque esté vacío o
   falle. Comparar texto crudo y texto filtrado por separado. En el segundo
   caso un rechazo proyecta hipótesis vacía. Una onda sin corte queda en
   cobertura, nunca como intento del lector, rechazo, éxito o acuerdo.
2. Sobre palabras de `measure.words` contar coincidencia exacta y errores
   Levenshtein de `measure.edits`. WER micro sobre ondas con corte, más
   otra WER con todas las palabras de ondas sin corte como borrados. Cada
   hipótesis vacía aporta todos sus borrados. Porcentaje nulo sin palabras.
3. Separar pedidos, conmutaciones, `off_here`, `off_escritorio` y `room_off`
   según SI2-L. Seguir `sherpa_score.py:161–207` para nombre inicial,
   dirección y negación. Para el acierto de conmutación exigir nombre
   inicial y un único verbo en el sentido esperado sin marcador negativo.
   Medir sentido contrario también con y sin ese requisito, nombre sin
   acierto y riesgo de inversión en cualquier corte. La dirección nunca
   acredita objeto, destino, autorización ni ejecución.
4. Para controles medir nombre y exposición en el primero, en cualquier
   corte y por recorte. Exposición exige nombre inicial, algún verbo de
   conmutación, incluso múltiple, y ningún marcador negativo. Separar
   citas, negaciones, controles sin invocación y sin la palabra Nexa en
   toda la referencia. Son grupos superpuestos. Señalar pérdida de todas
   las negaciones y de al menos una instancia en hipótesis con palabras,
   manteniendo aparte la abstención completa. Una exposición posterior
   cuenta aunque el primer corte no muestre ninguna.

### Contrastes cerrados

Comparar dentro de la misma onda, con un único voto por onda para cada
indicador binario. Informar entradas y salidas de cada indicador por
separado entre `000` y `111` y en las doce aristas de apagado a encendido
de un factor. En errores de palabras, contabilizar las ondas que mejoran
y empeoran aparte de la diferencia en errores. Una nueva exposición o
inversión y cualquier pérdida de acierto se conservan aunque mejore el
saldo. Incluir las ondas cuyo signo cambia según los otros dos factores.

Por métrica aditiva informar la media de las cuatro diferencias de cada
factor. Para cada pareja de factores calcular la diferencia de diferencias
en cada nivel del tercero. La interacción triple es la de la pareja
`pv` con `h=1` menos la de `h=0`. Para repartir exactamente el cambio
total, usar además el promedio de contribuciones en los seis órdenes de
incorporación (Shapley). Ponderar las cuatro aristas de cada factor con
2, 1, 1, 2 y dividir por seis. Los marginales simples no necesariamente
suman el contraste directo. Los cálculos usan recuentos y errores, con
denominadores fijos por grupo. El informe sólo contiene agregados de
categorías cerradas. Sin identificadores, textos, rutas, huellas ni
inferencia de independencia entre voces o perfiles repetidos.

## Cómo leer el resultado

La salida `fa1-s-v1` se obtiene con una llamada por banco. Por ejemplo,
estas consultas aíslan el contraste directo con el filtro de Brain,
además de la misma medición léxica antes del filtro.

```python
r = factor_score.summarize(cases, observations)
apagado = r["filtered"]["off_here"]["named_direction"]["direct"]
nombre_nuevo = r["raw"]["off_here"]["new_name_direct"]
riesgo = r["filtered"]["controls"]["any_exposed"]["direct"]
citas = r["filtered"]["quote"]["by_cut"]["exposed"]["direct"]
calidad = r["filters"]["first"]["quality"]["counts"]
```

`apagado["gained"]` y `apagado["lost"]` cuentan aciertos nuevos y perdidos.
`riesgo["gained"]` cuenta controles antes sin exposición y ahora expuestos.
Si el riesgo se desplaza de un corte a otro de la misma cita, el recuento
por onda puede quedar igual mientras `citas` registra una entrada y una
salida. `new_name_direct` sólo considera nombres iniciales nuevos. Divide
esos casos en aciertos y nombres sin acierto. Las inversiones con nombre
son un subconjunto de estos últimos.

- `coverage` conserva los denominadores por grupo. `with_cut` y `no_cut`
  suman `waves`. Para calcular cobertura o acierto sobre todos los pedidos
  usar `waves` del grupo correspondiente, incluso si no hubo ningún corte.
  `filters.first` usa sólo ondas observadas y `filters.clips` usa todos los
  cortes. `oversize` es un subconjunto de `quality`. `readable` e `in_range`
  se calculan independientemente. `accepted`, `quality` y `empty` forman
  la partición. Un signo de puntuación puede ser legible y carecer de
  palabras en `measure.words`.
- `raw` y `filtered` usan las mismas ondas. `any_` cuenta una vez por onda
  entre todos los cortes y `by_cut` repite el análisis por corte. En
  `unaddressed` puede haber una mención del nombre en medio de una cita.
  `without_name` exige que tampoco exista esa mención. En `negated`,
  `negation_lost` significa pérdida de todos los marcadores y
  `negation_dropped` de al menos una instancia.
- `counts` sigue `order.cells`. `direct.delta` resta la primera celda de la
  última. Cada elemento de `edges` da el número de aumentos y disminuciones
  según `order.edges`, cuatro pares por factor. Para `word_errors` el signo
  positivo indica más errores. `direct.more` y `direct.fewer` son ondas,
  mientras `delta` es una diferencia de errores. Los numeradores exactos
  de WER están en `word_errors.counts` y `wer.all_errors`. Sus denominadores
  son `coverage[group].with_cut_words` y `coverage[group].ref_words`.
- `marginal`, `reversals` y `shapley_x6` siguen `order.axes`. La suma de
  `shapley_x6` es seis veces `direct.delta`. En `order.interactions`, el
  sufijo fija el nivel del factor omitido. Por ejemplo, `ph1` mantiene el
  VAD activo. Una celda vacía de observaciones tiene recuentos cero y
  porcentajes sin denominador nulos.

## Comparar la corrida con la primera lectura de SI1

Conservar el directorio externo de [FA1-R](FACTOR_READS.md), los tres
sellos impresos por el productor en orden y el directorio SI1 original.
Ejecutar en CPU en el entorno de las mismas versiones.

```sh
export CUDA_VISIBLE_DEVICES=""
python -B tests-v2/voice_lab/factor_audit.py "$L" "$FA1" "$SI1" \
  "$SHA_TUNE" "$SHA_GUARD" "$SHA_HOLDOUT" "$L/fa1-audit.json"
```

Repetir con `--verify` y el sello impreso para reconstruir y comparar el
informe entero sin volver a inferir. El informe comprueba también el
resultado de la celda sin transformaciones en cada recorte contra la
ejecución original de Turbo. Si `baseline_drift` es verdadero, consultar
`groups[split].baseline` antes de atribuir diferencias entre ejecuciones
a una transformación. Los contrastes factoriales usan siempre la referencia
de la misma ejecución. Los máximos de memoria de GPU son muestras periódicas
del proceso. La memoria libre y la temperatura pertenecen a la tarjeta
compartida. Ninguna lectura modifica el permiso de una orden.
