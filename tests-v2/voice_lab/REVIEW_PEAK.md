# RC3 · Nivel y descarte por ausencia de voz en la tercera lectura

## Protocolo del 17 de diciembre de 2026 UTC

**Estado propuesto, sólo laboratorio.** Hipótesis previa a las mediciones.
Una voz de baja amplitud puede producir un texto legible que el filtro
privado de Large v3 rechaza sólo por su probabilidad de ausencia de voz.
Se comprueba si una ganancia acotada recupera transcripciones correctas,
sin perder aciertos ni proponer órdenes en los controles. No modificar
los filtros de calidad ni interpretar su aceptación como permiso.

### Entradas y orden

Usar exclusivamente los 16 recortes sintéticos de [RW13](REVIEW_LOCALITY.md),
ocho pedidos y ocho controles ordenados según [RW6](REVIEW_PERF.md).
Recuperar los 348 WAV de ajuste, su manifiesto y la captura original con
`review_perf_inputs.crops`. Los extremos son los mismos en cada condición.
Conservar el recorte 17 sólo para el calentamiento. Comprobar en el informe
externo `rc50rw13c1.json` el SHA-256
`63ac684674715bd02a63c4739fec9158b315bb39b3682695fcffeba9da841a5c`,
el plan, los comprobantes, los modelos, las versiones y las huellas de la
implementación de referencia. El commit del análisis es nuevo. Registrar
los dos commits. No elegir señales por su transcripción o por su calidad.

En cada posición evaluar dos escalones fijados antes de la prueba.

1. **Original**. Conservar las muestras mono F32LE de 16 kHz.
2. **Tenue**. Recuperar los enteros S16 originales, dividirlos por 16
   y redondear al entero más cercano con empates al par. Volver a dividir
   por 32768 para presentar el PCM al lector. Corresponde a unos −24,08 dB
   antes del redondeo. No equivale a una mayor distancia física ni modifica
   por separado el ruido. La ganancia máxima del ensayo sólo compensa la
   mitad de esta atenuación en decibelios.

En cada escalón, A entrega el PCM sin cambios y B usa una vez
`signal_views.transform(pcm, "peak")` de [SIGNAL_VIEWS](SIGNAL_VIEWS.md).
Pico objetivo de 24576 unidades, ganancia limitada a cuatro veces, una
cuantización con empates al par. Si el pico ya supera el objetivo, B lo
reduce. No filtrar, recortar ni añadir silencios. Para la primera pasada
recorrer posiciones de 0 a 15, en cada una original y tenue, en cada
escalón A seguido de B. Invertir el calendario completo en la segunda.
Son 128 lecturas medidas, una sola carga y un calentamiento original sin
transformar. No reintentar ni sustituir posiciones.

### Lector y evidencia

Usar el cargador privado operativo de `whisper-large-v3`, CPU INT8,
cuatro hilos, un trabajador, sin GPU ni red. Español, haz uno, sin VAD,
pistas ni contexto, con las opciones de REVIEW y `transcribe_blocking`.
Prioridad reducida y afinidad libre de RW13. Sellar código, entorno,
inventario y entradas antes de inferir y revalidar al cierre. Exigir a
cada lectura A original y al calentamiento igualdad con RW13 en PCM,
texto y tres puntuaciones tanto en float64 como tras pasar a float32.
Un fallo de procedencia, formato o paridad de referencia impide publicar.

Calcular por lectura el coste de preparación y lectura, tiempo del
trabajador, CPU y memoria residente. Separar carga y calentamiento. Por
pasada y condición resumir percentiles 50, 95 y 99 por rango superior,
máximo y totales. Con 16 lecturas los dos percentiles altos son máximos.
No se miden el transporte, las colas, la repetición del detector ni la
latencia de un pedido real. No cambiar la afinidad de ningún servicio.

El artefacto temporal de modo 0600 fuera de Git conserva únicamente datos
del ensayo sintético. Incluir las lecturas de texto necesarias para volver
a calcular las métricas, sin muestras de audio, ni trazas del trabajador.
La verificación exige el sello externo, vuelve a cotejar las entradas y
reconstruye los recuentos sin inferencia. Nunca mostrar texto o audio por
consola. No consultar el asistente, servicios de producción ni dispositivos.

### Criterios de comparación y descarte

Reproducir los límites inclusivos de RC1 en float32 con `factor_score`.
Separar texto vacío, formato, aceptación y códigos 1 a 7 según la suma de
los bits de ausencia de voz (1), probabilidad logarítmica (2) y compresión
(4). El código 1 requiere texto legible y ningún otro filtro fuera de rango.
Comparar A y B en cada posición en crudo y con la salida rechazada
proyectada como vacía. Informar palabra exacta, WER, nombre inicial,
sentido, negaciones y exposición de controles. Distinguir recuperación de
una lectura exacta antes rechazada, aceptación de un texto distinto y
simple desaparición del código por quedar la salida vacía o fallar por
otro motivo. No sumar las pasadas ni tratar los niveles como nuevas voces.

Bloquean por separado la diferencia de resultados entre órdenes para la
misma entrada, pérdida de cualquier acierto o sentido correcto, aumento
de errores de palabra en un pedido, inversión, pérdida de negación o nueva
exposición de un control, incluidos los cambios en crudo. Bloquea también
la pérdida de una lectura aceptada en un pedido. Exigir reducción neta de
códigos 1 en pedidos y al menos un caso que pase de código 1 a una frase
aceptada exacta en cada escalón y sentido. Si A no reproduce el problema,
dejarlo indicado en lugar de atribuirle una mejora a B. Rechazar también
si una llamada alcanza 18 s o si el p95 de pared o la CPU total de B
superan en más del 10 % a A en el mismo escalón y pasada. Aunque se cumplan
los contrastes sólo se justificaría otra prueba controlada con voces y
negativos distintos. No cambiar modelos, captura, revisión en vivo,
permisos, privacidad ni reglas de acción.

## Ejecución en Linux

Como `yo` en el checkout limpio del ensayo y su entorno local. La raíz
`L` es absoluta, privada y externa a Git. Usar la misma instalación y
versiones de RW13. La comprobación inicial no carga el reconocedor. El
segundo comando requiere un nombre de salida nuevo. Para el último usar
en `SHA` la huella devuelta por la ejecución, sin recalcularla desde el
archivo bajo examen.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/workers/nexa-ml/src"
P=tests-v2/voice_lab/review_peak.py
python -B "$P" "$L" "$L/rc50rw13c1.json" "$L/rc3.json" --preflight
python -B "$P" "$L" "$L/rc50rw13c1.json" "$L/rc3.json"
python -B "$P" "$L" "$L/rc50rw13c1.json" "$L/rc3.json" --verify "$SHA"
```
