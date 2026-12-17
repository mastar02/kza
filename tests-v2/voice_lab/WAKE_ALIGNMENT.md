# WN3-A · Duraciones del sintetizador para el entrenamiento

## Protocolo del 17 de diciembre de 2026 UTC

Medir si las duraciones internas de las tres voces de Piper permiten
situar los tokens de WN2 en los 3.240 ejemplos sintéticos fijados por
WLA2 y WN2. La hipótesis requiere reproducir los 3.240 PCM S16LE byte
a byte. Informar por separado las señales reproducidas y las alineables,
por rol, voz y causa de descarte. No seleccionar la mejor réplica.

Estas marcas describen la fabricación del audio. No miden los límites
acústicos del habla humana. Sólo se podrán usar como supervisión en la
partición de entrenamiento. No abrir bancos de evaluación ni usar marcas
para elegir cortes, ajustar umbrales, puntuar BA15 o transcribir en vivo.

## Método fijado antes del piloto

1. Abrir sólo las entradas sintéticas autenticadas por
   `wake_sequence_fit.bank(root)`, su receta y las voces verificadas
   de `assets/voices`. Conservar el orden del banco al entregar resultados.
   Generar la frase una vez para los dos perfiles de cada voz y guion.
   Repetir sin cambios la pausa del guion, la mezcla, la cuantización y los
   márgenes de 3.840 muestras. Una diferencia de PCM invalida la corrida.
2. Usar la sesión original con ORT CPU, un hilo interno y uno externo.
   En una copia ONNX sólo en memoria exponer la única salida de Ceil
   consumida por CumSum como en OF9. Entregar exactamente las mismas
   entradas a ambos grafos y utilizar sólo el audio de la ruta original.
   Exigir igualdad binaria de las salidas de audio, duraciones enteras no
   negativas y cobertura exacta del bloque a 256 muestras por unidad.
3. Reconstruir los identificadores enviados a Piper, incluidos el inicio,
   los separadores y el fin. Agrupar los fonemas por espacios, puntuación
   y bloques. Comprobar las palabras del guion por parte sintetizada y las
   comas internas observables. Usar `wake_sequence_decode.labels` sin
   modificar los tokens. Conservar juntos los pronombres de los verbos
   compuestos, los destinos, el preámbulo y la retractación correspondiente.
4. Tomar desde el primer símbolo de cada grupo hasta el separador posterior
   al último. Excluir de los bordes el espacio y la puntuación. Convertir
   los extremos acumulados con el techo de la razón exacta a 16 kHz.
   Verificar la misma señal remuestreada y el recorte de `corpus.render`.
   Intersectar con la parte retenida y sumar margen, partes anteriores y
   silencios insertados. Usar intervalos semiabiertos. No interpolar.
   Ante ambigüedad, duración inválida o intervalo vacío descartar la
   alineación completa del ejemplo y conservar el motivo.

## Ejecución local

En el entorno de los bancos con ONNX instalado, ejecutar primero
`python -B tests-v2/voice_lab/wake_alignment.py "$L" --pilot`. Limitar
el piloto a los primeros cuatro destinos en todas las voces, perfiles y
roles, 216 entradas. Para el recorrido completo quitar `--pilot`.

`wake_alignment.align(root)` devuelve `(spans, report)`. Cada fila de
`spans` es una lista de `(token_id, inicio, fin_exclusivo)` en muestras
de 16 kHz o `None`. Los índices de `report["unaligned"]` son de base
cero en el banco original. La CLI imprime sólo el informe. No guardar
audio, modelos instrumentados ni secuencias fonéticas.
