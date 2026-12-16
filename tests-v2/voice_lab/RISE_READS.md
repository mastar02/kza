# Reconocimiento pareado de inicios extendidos

## Protocolo propuesto antes del reconocimiento

16 de diciembre de 2026 UTC. Extensión del prerregistro [RISE_FRAME](RISE_FRAME.md)
con los lectores de `4d923769b937401f5fdeae407dfc7314306889a6`. Todo el
experimento usa síntesis. No leer la reserva ciega, grabaciones, dispositivos
ni cuentas de ejecución. No usar este informe para habilitar producción.

1. Exigir huellas SHA256 externas del informe de geometría y de
   `changes.jsonl`. Reproducir su contraste base/candidata desde los cuatro
   bancos y las capturas fijadas, incluidos los auxiliares y el muestreo de
   cola. Verificar todos los WAV. La referencia histórica solo pertenece al
   informe geométrico. Respetar la lista completa en el orden de `tune`,
   `guard`, `holdout`, `pairs`, manifiesto y ordinal original de publicación.
2. Transcribir exclusivamente las parejas atribuibles que incorporan 1280
   muestras al principio y mantienen el final, el tipo primario y la evidencia
   de publicación. Excluir la onda si tiene bloqueos. Usar la cola nativa
   para una frase y la consulta de 250 ms para pares. Excluir diferencias
   del estado de cola empleado en la decisión. Nunca sustituir esa consulta
   por la tardía. Registrar cada exclusión y conservar todos los bloqueos
   originales, incluso en ondas sin cambios de recorte.
3. Un único modelo local de Whisper v3 turbo, CUDA 0, float16, dos hilos CPU,
   búsqueda de cinco hipótesis, español, sin VAD del motor, pistas ni contexto.
   Verificar los cinco archivos fijados. Alternar el orden de los brazos por
   pareja elegible, empezando por base. Ejecutar para cada brazo el recorte
   exacto seguido de la misma señal precedida por 320 ms de ceros. Verificar
   ambos PCM F32 de entrada y la huella de cada hipótesis. Nunca elegir
   lecturas por su parecido a la referencia. El simulador pide la relectura
   solo si corresponde.
4. Entregar a Brain ambos guiones íntegros con el mismo binario declarado,
   cuatro instancias concurrentes y tres modelos simulados por separado
   (`silent`, `turn_on`, `turn_off`). La casa se reinicia por recorte.
   Los recibos deben coincidir en orden, identidad y SHA256 de la entrada.
   Los ordinales se conservan aunque falten los anteriores en esta selección.
5. Acreditar un acierto solo cuando la publicación cubra íntegra y únicamente
   una petición, sin otros contactos en ese cuerpo, con evidencia de admisión,
   guardas y recibo correcto o respuesta contrastable. Un efecto cuya
   atribución sea parcial, múltiple o dudosa no obtiene crédito. Comparar
   también los planes confirmados de la base aunque el origen fuese parcial.
   Un mismo cuerpo repetido con otras pausas no equivale a varias pruebas
   independientes. Mantener separados los perfiles y particiones.
6. Vetar por cualquier bloqueo geométrico, exclusión, pérdida de garantía,
   inversión, efecto erróneo, efecto sobre control, duplicado, efecto sin
   verificación o sin atribución inequívoca en la variante o pérdida de un
   acierto de la base. Informar los vetos aun en cero. La lectura aislada no
   permite afirmar que funcionen la sesión, las reentregas ni las publicaciones
   sin cambios. Registrar esas limitaciones incluso con cero fallos.

## Ejecución externa a Git

Todas las carpetas de trabajo son independientes y privadas. `COMPARE` es
la salida de `rise_compare.py`, `BASE` y `VAR` son las capturas originales
y `ASSETS` contiene `models/whisper-v3-turbo/`. Los dos primeros hashes se
entregan por separado. Conservar los SHA256 obtenidos en cada etapa.

```sh
export PYTHONPATH="$PWD/workers/nexa-ml/src"
CUDA_VISIBLE_DEVICES=0 python -B tests-v2/voice_lab/rise_reads.py \
  "$COMPARE" "$BASE" "$VAR" "$ASSETS" "$OUT" \
  --sha256 "$RUN_SHA" --changes-sha256 "$CHANGES_SHA" \
  --tune "$TUNE" --guard "$GUARD" --holdout "$HOLDOUT" --pairs "$PAIRS"
```

Ejecutar `cargo test --offline --locked -p nexa-brain --test voice_lab --
--ignored --exact synthetic_voice_decisions` para cada combinación. Establecer
`NEXA_LAB_CONCURRENCY=4`, `NEXA_LAB_DECISIONS=$OUT/$arm.decisions.jsonl` y
`NEXA_LAB_RECEIPTS=$RECEIPTS/$arm.$profile.receipts.jsonl`, con `arm` igual
a `base` o `variant`. Quitar `NEXA_LAB_SUGGESTION` en el perfil `silent`
y asignarle el nombre de perfil en los otros dos. Usar rutas absolutas.

```sh
python -B tests-v2/voice_lab/rise_reads_score.py "$OUT" "$RECEIPTS" "$SCORE" \
  --sha256 "$READ_RUN" --brain-git "$BRAIN_GIT" \
  --base-pins "$BASE_S" "$BASE_ON" "$BASE_OFF" \
  --variant-pins "$VAR_S" "$VAR_ON" "$VAR_OFF"
```

Los archivos de decisiones contienen solo texto sintético y permanecen
fuera de Git. Las salidas de consola son recuentos y huellas. El código de
salida 0 indica un informe completo, aun si hay vetos. El código 2 indica
que la evidencia no se validó.
