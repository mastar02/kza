# El nombre inicial en recortes del simulador

`ctc_crops.py` mide si el recorte empieza por «Nexa». Sólo admite entradas
sintéticas. El resultado es diagnóstico y nunca da permiso para responder
o actuar. La evaluación reutiliza el modelo IPA de
[la prueba de WAV íntegros](INITIAL_CTC.md) y la grilla de confusiones
congelada con `name_controls.py`.

## Entradas y ejecución

Usar un checkout limpio, NumPy y ONNX Runtime locales. Las entradas y la
salida nueva deben quedar fuera de Git. `$L` contiene los bancos `tune`,
`guard` y `holdout`. `$ASSETS/ipa/` debe tener estos archivos.

| Archivo | SHA-256 |
| --- | --- |
| `model_quantized.onnx` | `4a37c09cf848075f9d35e7b9e28418615a1514066009000b5bca9e338313c7bf` |
| `vocab.json` | `d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0` |

Elegir tres corridas nativas v2 de la misma versión, modelos y configuración
de captura. `$TUNE`, `$GUARD` y `$HOLDOUT` son las carpetas originales de
las corridas. Fijar previamente las tres huellas de `run.json` y la de
`$CONTROLS/manifest.json`. Conservar todos los archivos de evidencia.

```sh
python tests-v2/voice_lab/ctc_crops.py "$L" "$ASSETS" "$D/ipa-crops" \
  --tune "$TUNE/run.json" "$TUNE_SHA" \
  --guard "$GUARD/run.json" "$GUARD_SHA" \
  --holdout "$HOLDOUT/run.json" "$HOLDOUT_SHA" \
  --controls "$CONTROLS" "$CONTROLS_SHA" --threads 1 2
```

Se verifican el SHA-256 de cada manifiesto y WAV, los generadores del
experimento v2 antes y después de agregar `settle_ms`, la evidencia de
`experiment.frozen_reference` y el PCM reconstruido con
`experiment.verify_crops`. La ventana de cada clip procede de
`capture.jsonl`. Las marcas anotadas de habla y los textos no entran al
verificador. Se repiten los controles de integridad al finalizar.

## Método y límites

Se reutilizan la normalización, la salida IPA y el cálculo CTC originales.
En `run.json` cada perfil de CPU incluye las siguientes variantes.

- `ipa_025` exige probabilidad de prefijo de al menos 0,025.
- `prior_only` también desestima alineaciones nuevas de la «n» después de
  detectar actividad previa seguida por 240 ms de pausa. La energía se mide
  en bloques de 20 ms y se exigen dos bloques altos consecutivos. Un ruido
  previo puede ocultar una llamada válida.
- `prior_rivals` compara además contra la probabilidad de otros inicios,
  entre ellos «Nexia», «Nexus» y «Alexa».
- `prior_coda` descuenta una sibilante final cercana a la «a» que podría
  convertir «Nexa» en «Nexas». Se conservan las rutas donde la sibilante
  llega tras más de seis blancos CTC o va seguida de vocal en cinco pasos,
  como al empezar «subí». Los blancos de CTC no equivalen a silencio.
- `boundary_fixed` combina ambos controles. La masa conservada debe superar
  la de los rivales y la sibilante final juntas.
- `calibrated` sólo aparece si hay un ajuste admisible. Antes de evaluar
  los controles, se prueban 125 combinaciones en el primer perfil y sólo
  en `tune`, sobre WAV íntegros y primeros recortes. Se exige conservar cada
  acierto de referencia en pedidos y no aumentar falsos positivos en ninguno
  de los dos conjuntos. Se minimizan falsos, se maximizan aciertos y, en
  empate, se eligen mayor margen, ventana y umbral, en ese orden. El segundo
  perfil reutiliza el ajuste congelado.

`request_first_all` incluye los pedidos sin publicación como omisiones.
`request_first_published` sólo considera los que llegaron al verificador.
Los negativos con nombre inicial (`named_nonorders`) se informan aparte.
Se distinguen falsos por categoría, por cualquier recorte y detecciones
adicionales. Los controles separan nombres completos, nombres recortados,
negaciones, citas, contextos parciales y prefijos totalmente retirados.
Cuando los bytes del sufijo coinciden con una llamada, las decisiones deben
coincidir. Ningún algoritmo que sólo reciba el sufijo puede recuperar la
intención original.

Se informan p50, p95 y p99 por entrada para el cálculo conjunto de las
variantes, sin lectura de disco ni carga inicial. Las dos pasadas reciben
las mismas entradas y comparan sus veredictos. Son tiempos de CPU y reloj
para evaluación local completa. No estiman latencia en streaming.
Los bancos se usaron antes para diagnóstico, por lo que esta comparación
es exploratoria y no constituye una nueva validación ciega.
