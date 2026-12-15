# Nombre inicial con CTC

Este ensayo local mide si una **frase sintética empieza por Nexa**. También
cuentan las órdenes negadas y las citas que empiezan por el nombre. El ensayo
carece de integración con Nexa, Home Assistant y los permisos domésticos.

## Entradas

Usar un checkout limpio y rutas externas a Git. `$LAB` contiene `tune/` y
`guard/` con las huellas de la investigación del 15 de diciembre. El ensayo
verifica los dos manifiestos, grillas y WAV íntegros. No utiliza marcas de
inicio o final de voz para puntuar. Sólo el PCM mono de 16 kHz entra al modelo.

Las dos conversiones indican Apache-2.0 en sus fichas públicas. Copiar
previamente los siguientes archivos debajo de `$ASSETS`, sin el subdirectorio
`onnx/`. Las revisiones están fijadas en los enlaces. `PINS` en
`initial_ctc.py` verifica el SHA-256 de los mismos bytes que carga el proceso.

| Carpeta | Conversión | Archivos |
| --- | --- | --- |
| `char/` | [Wav2Vec2 español](https://huggingface.co/XDcobra/wav2vec2-large-xlsr-53-spanish-ONNX/tree/ce8c6ded2261a6dd5b902cbbcd46d330f7e92c37) | `model_int8.onnx`, `vocab.json` |
| `ipa/` | [Wav2Vec2 fonético multilingüe](https://huggingface.co/KraZho/wav2vec2-xlsr-53-espeak-cv-ft-ONNX-int8/tree/65a4450e0c663fd15a8e288660246ee8cd3890ab) | `model_quantized.onnx`, `vocab.json` |

Con NumPy y ONNX Runtime locales, elegir una carpeta nueva por ejecución.

```sh
python tests-v2/voice_lab/initial_ctc.py "$LAB" "$ASSETS" "$LAB/ctc-char" --model char
python tests-v2/voice_lab/initial_ctc.py "$LAB" "$ASSETS" "$LAB/ctc-ipa" --model ipa
```

## Lectura del resultado

El modelo opera en CPU con dos hilos por defecto (`--threads 1`, `2` o
`4`). Se normaliza la señal completa con media y varianza del WAV. Se compara
la ruta de mayor probabilidad por trama (`greedy`) con la suma de las
probabilidades de todas las rutas CTC que empiezan por el nombre
(`posterior`). Las repeticiones consecutivas se colapsan antes de borrar los
blancos. Ninguna ruta puede saltarse un sonido inicial para volver a empezar.

- Letras admite `n[eé](x|cs|ks)[aá]`, con separador de palabra o fin de audio.
- Fonemas admite `n[eɛ][kɡɣ][sz][aɑɐ]`. Su vocabulario carece de separadores
  y puede confundir una palabra más larga, por ejemplo «Nexas».

En `run.json`, `fit.sweep` recorre umbrales fijos sólo en `tune`. Entre los
que detectan algún nombre inicial se minimizan los falsos positivos, luego se
maximizan los aciertos y finalmente se elige el umbral más alto. Si ninguno
detecta el nombre, `selected` y el informe `posterior` quedan nulos. El umbral
se congela antes de puntuar `guard`. Este último sólo tiene controles.

`name_recall` incluye todas las frases con nombre inicial. `request_recall`
y `named_controls` las separan en pedidos y controles. `false_initial_name`
mide falsos positivos por frase sin nombre inicial. `false_by_group` muestra
las confusiones, incluidas las categorías sin muestras con `n=0`. Los
intervalos de Wilson son descriptivos porque se repiten voces y frases.

El tiempo por WAV incluye normalización, inferencia y decodificación, excluye
lectura de disco y carga inicial y conserva la primera inferencia. `rtf` es
tiempo de cálculo dividido por duración del audio. La red ve todo el WAV.
Estas cifras no miden latencia en streaming ni disponibilidad en producción.
