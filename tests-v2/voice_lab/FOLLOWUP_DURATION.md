# OF9-A · Duración interna de la síntesis del verbo

Protocolo del 16 de diciembre de 2026, previo a observar las duraciones.
[OF8-P](FOLLOWUP_PHONES.md) reprodujo las voces de ajuste y comprobó las
entradas al sintetizador. [OF8-R](FOLLOWUP_PRONUNCIATION.md) encontró
que los cuatro motores solo transcribían bien el apagado en una de tres
voces, incluso al sintetizar el cuerpo de la frase sin el nombre.

## Hipótesis

Piper podría asignar pocos cuadros al centro del verbo aun cuando
recibe el fonema de la consonante y las vocales. Comparar la asignación
al símbolo intervocálico `ɣ`, sus dos vocales vecinas y el acento final
en las tres voces. Mirar tanto los propios símbolos como la suma con el
separador que los sigue. Conservar todas las duraciones y la proporción
del tramo interior sobre la palabra completa en las cuatro frases de
apagado por voz. Se cuentan la forma original con coma, la de punto y
las dos grafías del cuerpo aislado. El corte con 240 ms reutiliza el
mismo cuerpo y no constituye una quinta medida independiente.

La predicción previa es que el intervalo desde la segunda vocal hasta
el final de la tercera será menor que en la voz bien reconocida en los
dos casos de la frase original y los dos del mismo cuerpo aislado
en minúsculas. Informar comparaciones individuales estrictas. La escala
temporal también puede diferir por voz. La fracción del verbo es una
segunda medida separada. No deducir inteligibilidad del valor de un
token ni cambiar etiquetas, filtros de entrada o permisos.

## Comprobaciones

- Partir del informe sellado de OF8-P, sus modelos y señales sintéticas.
  Solo se usan las tres voces de ajuste. Rechazar archivos sustituidos.
- En CPU, publicar como segunda salida de una copia volátil del grafo
  la duración redondeada que alimenta la suma acumulada. Confirmar la
  topología y la lista de identificadores con símbolos y separadores.
- Repetir cada parte de OF8-P. Exigir identidad bit a bit de la salida
  de la red original y la instrumentada, y de las medidas de Piper
  hasta el PCM de referencia. Exigir un entero por token y tantos
  grupos de 256 muestras como indican las duraciones. Guardar también
  las duraciones de las otras frases como testigos.
- Trabajar sin red, sin activar un micrófono y sin inferir sobre audio
  doméstico. No guardar grafos, audios, pesos, activaciones intermedias
  ni transcripciones. Los relojes del sintetizador no son una
  segmentación acústica observada. Un resultado positivo solo motiva
  un ensayo controlado de pronunciación.

## Ejecución

Ejecutar con el entorno de OF8-P, ONNX instalado, una revisión limpia,
`L` externo al proyecto y la carpeta y sello de generación de OF8-P.
Repetir la inferencia y comparar los bytes del único informe.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=tests-v2/voice_lab/followup_duration.py
a=("$L" "$L/of9-duration-run1" --phones "$PHONES" "$PHONES_SHA")
seal=$(python -B "$p" "${a[@]}") &&
  python -B "$p" "${a[@]}" --verify "$seal"
```
