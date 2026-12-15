# Efecto de la sala elegida sobre una lectura fija

## Prerregistro del contraste simulado

**Estado** `proposed` · 15 de diciembre de 2026. Laboratorio local
sintético. Queremos medir qué decisión habría tomado Brain con una
lectura correcta y la atribución que produjo la matriz de cuatro salas.
No hay inferencia de voz en esta prueba. No estima la tasa real de éxito,
la frecuencia de falsas activaciones, la latencia en casa ni la
interpretación de las frases que contienen los WAV de la matriz.

### Población y comparación

1. La única entrada acústica procede de [la validación independiente](ARRAY_VALIDATION.md)
   en `b7bc0713c992f78eaafd690ebd4f152cc06e4eb0`, con huella canónica
   de sus 78 referencias
   `3abbafe0f98c316aaf1cd8c5af171c137e1558aa54d38c5f59c39425ad648e0a`.
   Exigir la huella externa de `run.json`, el informe original de ajuste,
   el manifiesto `holdout`, todos sus WAV sintéticos y los recibos nativos.
   Recalcular el informe completo desde las trazas primarias y pareadas
   con los mismos controles, planes, semillas y regla congelada. La
   eventual refutación del veto en ese informe no excluye filas.
   No se lee `blind` ni audio privado.
2. Conservar `near`, `far`, `pause` y `overlap` por separado, con las
   políticas `primary`, `desk_p12` y `all_p12`. Mantener las 1920 filas
   de cada matriz por política, sus dos entregas y cuatro rotaciones.
   Se distinguen los 1200 casos con origen definido de los tres grupos de
   240 controles de desconexión, empate y silencio. No inferir la posición
   del hablante a partir de un ganador en esos controles.
3. Reutilizar el ganador y la publicación original con su sala,
   recuperación, marca de activación única y ambigüedad. El segundo caso
   pareado solo cambia una elección única clara vetada por
   `array_persistence_score.assess`. Pasa a ambigua y pierde la marca de
   activación única. Nunca se cambia de sala, oferta, texto o estado
   inicial. Con cero publicaciones registrar ausencia en todos los
   denominadores sin invocar Brain. Con varias, conservar y evaluar
   cada una por separado, marcar la fila múltiple y no acreditar éxito.
   No se simula una sesión compartida entre publicaciones diferentes.

### Lecturas e intervención

Usar una casa aislada por entrada distinta, con una hoja de luz por sala,
un grupo por hoja y Cosmos en escritorio. Inicialmente todas las luces y
Cosmos están encendidos, salvo en la lectura de encendido donde comienzan
apagados. El destino de la lectura explícita es la sala de la rotación,
fijada antes de observar quién ganó. Se usa la gramática natural «del
escritorio», «del living», «de la cocina» o «del hall».

| Caso | Texto sintético de prueba | Cola |
| --- | --- | --- |
| `off` | Nexa, apagá la luz | `quiet` |
| `on` | Nexa, prendé la luz | `quiet` |
| `explicit` | Nexa, apagá la luz del escritorio, con la sala de cada rotación | `quiet` |
| `negated` | Nexa, no apagues la luz | `quiet` |
| `continued` | Nexa, apagá la luz | `continued` |
| `unknown` | Nexa, apagá la luz | `unknown` |

El piloto ofrece dos lecturas idénticas por si se pide verificación,
con logprobabilidad media −0,2, probabilidad de silencio 0,01 y compresión
1,0. Fijar puntuación 0,85, RMS 0,04, 32000 muestras, sin corte inicial
ni sombra. No se envían muestras de la matriz a Brain. La cola es un estado
programado del ensayo, no la cola observada en una conversación.

Deduplicar antes del ensayo por igualdad exacta de todos los campos de
entrada salvo el identificador. Cada entrada distinta se ejecuta una sola
vez y se reentrega una vez el mismo protobuf. Exigir un descarte duplicado
comprobado por entrada. Conservar un mapa completo a los identificadores
deduplicados. Hay 23040 combinaciones de matriz, política y fila, con seis
controles y dos versiones por combinación. Las 276480 posiciones son
ponderaciones contrafactuales, no ejecuciones ni hablantes independientes.

### Interpretación previa a medir

- Publicar por matriz, política, lectura y clase de origen los conteos
  pareados de ausencias, publicaciones múltiples, ambigüedad, aclaración
  efectivamente emitida, admisión, POST, destino y operación, confirmación
  y errores. Conservar la transición entre versiones para cada categoría
  y separar los recuentos ponderados de las sesiones distintas.
- En origen definido y lectura positiva exigir una única publicación,
  un único POST correcto sobre la hoja de esa sala, confirmación, estado
  final de toda la casa coherente, cola consultada y silencio, sin fallo
  ni lectura faltante. No acreditar un acierto implícito en una elección
  ambigua aunque por casualidad coincida el destino. La lectura explícita
  se juzga por el destino dicho. Mostrar por separado los efectos de esa
  lectura en controles sin verdad de origen.
- Señalar cualquier acción implícita con origen dudoso, en silencio,
  desconexión o empate, cualquier acción en negación o cola sin silencio,
  destinos u operaciones erróneos, efectos extra, órdenes perdidas y
  aclaraciones ausentes cuando correspondían. Una aclaración no es
  ejecución. Contar también los errores evitados y las confirmaciones
  perdidas frente a la decisión original. Registrar los contraejemplos
  sin ajustar el veto ni el guion en función de la medición.
- Los POST y recibos corresponden a servicios simulados. La evaluación
  es descriptiva. Ningún desenlace habilita producción o autoriza acciones.

## Ejecución local en Linux

Usar un checkout limpio integrado con el piloto `array_brain` descrito
en `tests-v2/voice_lab/ARRAY_BRAIN_NATIVE.md`. Mantener en la historia
las revisiones originales de adquisición y prerregistro. El origen del
informe de validación difiere del checkout de decisiones. Se leen los
78 archivos originales directamente de sus objetos Git y se exige
coincidencia de sus huellas SHA-256. También se contrastan contra esa
revisión los lectores Python en uso. Se registran por separado las
huellas de los árboles Git de medición y decisión y las de Brain actual.
No se hace checkout de otra rama ni se vuelve a inferir.

Como cuenta de desarrollo, con Cargo offline, indicar el directorio
`holdout`, el archivo `rc30wi2.json`, el directorio original de
validación con sus ocho recorridos y la huella externa `report_sha256`
de esa validación. Los directorios `RUN` y `CHECK` deben ser nuevos y
estar fuera de Git, de los bancos y de los recibos originales.

```sh
S=tests-v2/voice_lab/array_decisions.py
python -B "$S" "$HOLDOUT" "$TUNING" "$VALIDATION" "$VALIDATION_SHA" "$RUN"
python -B "$S" "$HOLDOUT" "$TUNING" "$VALIDATION" "$VALIDATION_SHA" "$CHECK" \
  --reuse "$RUN" "$RUN_SHA"
```

El primer comando genera `inputs.jsonl`, `occurrences.jsonl`,
`receipts.jsonl` y `run.json`. Usar su huella externa `report_sha256`
para `RUN_SHA`. El segundo comando reconstruye la prueba, coteja archivos
y vuelve a puntuar sin Cargo. El código 2 indica evidencia incompleta o
inválida. El código 0 indica una medición íntegra, incluso si contiene
órdenes equivocadas. No reutilizar carpetas de intentos incompletos.

### Lectura del informe

En `run.json`, `summary.sessions` cuenta las ejecuciones distintas del
piloto y sus reentregas. El tiempo de decisión se mide solo sobre esas
ejecuciones. `summary.matrices.<variante>.<política>.<caso>.<clase>`
contiene los recuentos ponderados con `original`, `persistence`,
`paired` y `transitions`. La clase es `source`, `fallback`, `tie` o
`quiet`. Las categorías de transición son excluyentes. Los diagnósticos
pueden coincidir en una misma fila.

- `target_post` exige la hoja y la operación esperadas. `confirmed`
  indica lo que informó el piloto. `correct_confirmed` además exige que
  el control se pueda acreditar en la sala conocida. Una discrepancia
  de efectos, destino, estado o confirmación permanece en el resultado.
- `clarified` exige que se haya emitido la pregunta. Un motivo
  `ask_explicit_room` o `recovered_room` sin reproducción comprobada no
  basta. `clarified_when_expected` también exige que no haya efecto.
- `wrong_avoided` solo acredita la desaparición de un POST erróneo si
  la decisión alternativa carece de efectos. `lost_correct` identifica
  la pérdida de un acierto confirmado. Revisar juntos ambos contadores.
  `forbidden_effect` incluye intentos incluso sin confirmación.
- En `occurrences.jsonl` las referencias de cada lectura y versión
  indican los identificadores a buscar en `inputs.jsonl` y
  `receipts.jsonl`. Una lista vacía conserva la ausencia de elección.
  Un mismo identificador puede aparecer miles de veces. `duplicate_skips`
  en esos grupos cuenta referencias ponderadas al mismo descarte.

### Silencio, destino y pérdidas

- La clase `quiet` simula ausencia de voz. Incluso en `explicit`, una
  lectura inyectada no autoriza actuar en ese control. Todo efecto se
  cuenta en `forbidden_effect`. Es distinto de la cola `quiet` posterior
  a una frase. En `tie` y `fallback` sí hay voz. Solo el destino explícito
  puede acreditarse allí, aparte, en `explicit_control_confirmed`.
- «La luz del escritorio» nombra la luz. Su grupo simulado tiene una sola
  hoja, `light.fixture_escritorio`. Se exige ese único efecto y que Cosmos
  conserve el estado inicial. «El escritorio» designa el conjunto de luz y
  Cosmos, una orden distinta que no forma parte de estas lecturas.
- Para `source` y cada lectura positiva (`off`, `on`, `explicit`), calcular
  por versión las órdenes sin envío como `n − with_post` y las que no se
  completaron correctamente como `n − correct_confirmed`. Ambas incluyen
  `absent` (sin publicación). La segunda incluye también envíos erróneos
  o sin confirmar. No sumar estas cifras. `paired.lost_correct` cuenta
  solo los aciertos originales que se perdieron al aplicar el veto.
