# Retardo artificial y sala publicada

## Prerregistro del 15 de diciembre de 2026

Experimento diagnóstico propuesto para ejecución local en Linux. Base
`22271c27b77657e788e8fa58438113ed933ff6e0`. La huella de las 77 fuentes
de `array_persistence.source()["runners"]` es
`cee94ef7c6742a9b9b5b840d82be375e5412fef546101351909debe5fbd03415`.
La de `array_validation_plan.model_pins()` es
`d21608bebcac0936c9a1b66e4b30cd4d1288203eaba75e4a34facf55c945e30e`.
Ambas usan `nbest.fingerprint`. El estudio reutiliza entradas de validación
con resultados previos conocidos. Es exploratorio y **no es ciego**.
Se excluyen audios reales, ASR, Brain, acciones y ajuste de políticas.

### Pregunta y contraste

El diseño anterior de `array_lab.profile` favorece al origen en tiempo y
nivel. Sus retardos por rol son 0, 1, 2 y 1 bloques de 80 ms. Rotar los nombres
de sala conserva esa asociación. Mediremos cuánto cambia la publicación nativa
al permutar exclusivamente el retardo de entrada de cada rol. Distinguimos
tres mecanismos comprobables.

1. Si siempre se publica el primer cruce único de umbral, una publicación
   única de otra sala lo refuta. Contar también empates, ausencias y pérdidas.
2. Si basta la identidad de la señal y la ganancia por rol, cambiar el retardo
   conserva la sala y su ambigüedad. Un cambio reproducible en el par lo
   contradice en el simulador. Separar cambios de cruce, publicación y claridad.
3. Si el orden de entrega dentro del mismo bloque es inocuo, invertirlo conserva
   la firma publicada. Informar toda discrepancia y separar los pares en que un
   extremo sea inestable. Ninguna diferencia aislada autoriza calibrar Nexa.

### Matriz fijada

Usar el manifiesto sintético `holdout` de 280 entradas con SHA256
`ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140`.
Validarlo entero con `array_validation_plan.plans`. Tomar todos los 30 WAV
`near` con nombre, dos voces por 15 pedidos. Esta variante reduce interferencia
y evita confundir el contraste con pausa, distancia o superposición. Conservar
el identificador canónico, bytes, inicio, final, semilla, rotaciones de sala y
ambos órdenes de entrega originales. Los alias temporales del lector nativo
solo cambian nombres de archivo. Comprobarlos antes y después de cada corrida.

- Cruzar `clear` y `gain` con las doce permutaciones distintas de 0121,
  incluida 2101, y una sincronía 1111 con la misma demora media. Cada rol
  llega primero en tres de las doce permutaciones, segundo empatado en seis
  y último en tres. Mantener cada bloque de ocho rotaciones y órdenes junto.
  Ordenar las variantes por `lab.fixed(id + "/" + perfil + "/" + código)`
  y desempatar por código. Cada variante tiene 240 filas, 60 por origen.
- `clear` da ventaja de nivel al origen. En `gain` el producto señal por
  ganancia del rol 1 supera al del rol 0. Esto permite distinguir tiempo
  y nivel sin buscar una magnitud que maximice las diferencias. `early_far`
  repetiría la misma señal medida que `clear`. Excluir impactos y
  `invalid_far` porque su instante también cambiaría con el retardo.
- Mantener `quiet`, `tie` y `disconnected` originales una vez por bloque de
  ocho filas y WAV. Son controles sin verdad de origen evaluable. En el último
  caso informar la alternativa de respaldo aparte.

Por brazo hay 6.240 filas de origen y 720 controles. Las 6.960 ocurrencias
están correlacionadas. Cada comparación enfrenta exactamente la misma onda,
rol, perfil de nivel, rotación y orden contra 0121. La síntesis conserva la
semilla de ruido anclada a la salida. Cambia la fase del ruido respecto de la
voz. Los bloques artificiales y la simulación acelerada no estiman tiempos de
vuelo, latencias de hardware ni condiciones de las habitaciones reales.

### Análisis congelado

Dos pasadas del ejecutor `synthetic_array_onnx` con recuperación `pair`.
La primera sirve para cotejar el brazo primario. Las publicaciones de la segunda
son la evidencia en `primary`, `desk_p12` y `all_p12`. Sin vetos posteriores.
El primer cruce es el primer bloque de la traza aplicada a cada rol que cruza
el umbral nativo, antes de guardas. No usar el disparador programado como
detección. Distinguir primer rol único, empate y ausencia, primera sala y
sala finalmente publicada. Una sala clara exige una única publicación y
`ambiguous=false`, siguiendo `array_onnx_score.outcome`. Desglosar también
las recuperadas y las claras sin recuperación, antes de cualquier autorización.

Informar cantidades y tasas sobre todas las filas del grupo, incluidas cero
o múltiples publicaciones, con denominador explícito. Para cada brazo y perfil
mostrar 0121, 2101, 1111, el conjunto balanceado de doce sin sincronía, y las
doce por demora del rol 0. Desglosar por origen. Informar cada control aparte.
Dentro de cada comparación contar cambios de primer cruce, ganador y claridad,
pérdidas y ganancias de correctas claras, apariciones y retiros de erróneas
claras y pérdidas de publicación. Separar pares estables ante ambos órdenes.
No considerar la referencia repetida como observación nueva. No inferir
significación, promoción ni superioridad de un modelo por estos resultados.

### Integridad y exclusiones

Rechazar la corrida completa ante entradas, fuentes, parámetros, trazas,
identidades de mezcla, duración o señales incompatibles, filas faltantes,
comandos fallidos o divergencia del primario entre pasadas. Mantener los
límites temporales del ejecutor nativo. Cualquier aborto deja los archivos
parciales sin dictamen. Verificar hashes del banco, modelos, planes, observaciones
y trazas. La relectura exige SHA256 externo del informe. No descartar silencios,
empates, duplicados, pérdidas ni resultados que contradigan las hipótesis.

## Reproducción en Linux

Usar la cuenta de desarrollo y el checkout limpio de implementación posterior
a `4adc8844`, con ese commit de prerregistro disponible en Git. Las fuentes
congeladas deben coincidir con la base. El entorno CPU local y los tres activos
`MODELS`, `ORT` y `P12` son los de [validación](ARRAY_VALIDATION.md#reproducción-en-linux).
`HOLDOUT` es el directorio `holdout` completo. Los dos destinos deben ser
directorios nuevos fuera de Git, del banco y de los modelos.

```sh
S=tests-v2/voice_lab/array_delay.py
python -B "$S" "$HOLDOUT" "$RUN" --onnx "$MODELS" "$ORT" "$P12"
python -B "$S" "$HOLDOUT" "$CHECK" --reuse "$RUN" "$RUN_SHA"
```

Tomar `RUN_SHA` del campo externo `report_sha256` del primer comando. La
relectura vuelve a calcular los resultados a partir de `primary` y `paired`,
sin Cargo ni modelos. Las dos carpetas guardan plan, trazas y publicaciones,
ligadas por SHA256 a `run.json`. Las copias WAV temporales se retiran incluso
si falla la evaluación. Un código 2 indica evidencia incompleta o incompatible.
El código 0 indica medición completa con cualquier resultado.

### Cómo leer el informe

En `summary.<brazo>.levels.<perfil>`, cada grupo informa `all` y `by_origin`.
`measured` resume las publicaciones y los cruces. `vs_original` contrasta
las filas con 0121, cuya propia diferencia es cero en el balance de doce.
`stable_vs_original` retiene ambos órdenes solo si en cada extremo coinciden
sala, ambigüedad, recuperación, indicador solitario y multiplicidad. Cada
conteo y porcentaje usa su propio `n` de filas. El grupo vacío tiene `n=0`
y mapas vacíos. Los indicadores se superponen.

- `minimum_delay_first` y `minimum_delay_won` indican si el rol de menor
  retardo cruzó primero en solitario o ganó la publicación única. En sincronía
  no hay mínimo único. `first_overruled` exige primer cruce único y otra
  sala publicada en solitario. `winner_changed` y `clarity_changed` exigen
  una publicación en cada extremo. `publication_changed` cubre la firma completa.
- `role_shift_residual` cuenta filas con algún rol que cruzó en ambos extremos
  y cuyo desplazamiento de cruce difiere de la variación de retardo impuesta.
  `role_crossing_added` y `role_crossing_lost` separan cruces que aparecen o
  desaparecen. Estos diagnósticos incluyen interacción con ruido y detector.
- En `summary.<brazo>.controls` leer `published` en silencio, `clear_unrecovered`
  en empate y `fallback_selected` en desconexión. Ninguno acredita localización.
  Los brazos P12 son simulaciones de competencia local de detectores. No miden
  el comportamiento del servicio secundario en producción.
