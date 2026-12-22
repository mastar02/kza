# CP223 · Comparación local de dos decodificadores en la misma toma

## Alcance y población

Ensayo exploratorio del 22 de diciembre de 2026 UTC. El piloto con
[CP216](read_capacity.py) ya mostró la sensibilidad al largo del contexto.
Se descartan los intentos de acortar el espectrograma. No cambiar el audio
de entrada, el modelo de atención ni el extremo usado para autorizar una
acción. Cada cálculo pertenece a una sola toma sintética y se descarta en
el mismo proceso. Los dos modelos comparten el entrenamiento de Turbo y en
dos brazos también la representación de la señal. El acuerdo no constituye
una verificación independiente.

Conservar la selección de CP216 sobre los recortes de [LP200](EDGE_READS.md).
Sólo los 22 PCM distintos de entre 5.120 y 64.000 muestras, inclusive.
Se coteja el conjunto íntegro antes de seleccionar. No usar información
del texto, calidad, equipo simulado o acierto para cambiar el conjunto.
La referencia de CPU son las cuatro lecturas independientes ya selladas
en CP216 con cuatro hilos. Repetir cada modo en el orden inverso, sin
aumentar el denominador.

## Brazos y reloj

Cada modo se ejecuta en un proceso nuevo con los pesos locales de
[WT102](CT2_TRANSFER.md) y la receta A del mismo trabajador.

| Modo | Lectura inicial | Segunda lectura |
| --- | --- | --- |
| cpu | Turbo, CPU int8_float32, cuatro hilos | WLA2, CPU int8_float32, cuatro hilos, misma salida del codificador |
| mixed | Turbo, GPU 0 FP16 | WLA2, CPU int8_float32, cuatro hilos, salida copiada a CPU FP32 |
| base | Turbo, GPU 0 FP16 | Ninguna |
| wla2 | WLA2, GPU 0 FP16 | Ninguna |

En los dos primeros brazos exigir una codificación completa de 3.000
columnas y una sola reutilización. Verificar también forma y contenido
de las entradas al codificador. Cualquier falta, llamada adicional o
divergencia de señal invalida la corrida. No se intenta otra toma.
El segundo decodificador recalcula la preparación de la señal. El
reloj de cada lectura incluye esa preparación y el de la pareja abarca
ambas invocaciones. La carga de pesos se registra aparte. El reloj de
la codificación puede medir el envío de trabajo asíncrono en GPU. Para
comparar coste efectivo usar también el tiempo total de la pareja. La
transferencia puede incluir la espera de trabajo pendiente. Los tres
tiempos son intervalos anidados y no se suman.

## Protocolo de lectura

Desde el checkout de laboratorio y con el lector histórico WT102 como
primera ruta de importación, ejecutar `python -BsuP -m feature_budget
ROOT MODO ORDEN`. Usar `forward` y `reverse`. El proceso de CPU y todas
las verificaciones usan CUDA oculta. Los otros brazos usan exclusivamente
la GPU 0 con las guardas de recursos de WT102 y exclusión mutua de laboratorio.
El archivo por proceso queda en `cp223-MODO-ORDEN/summary.json`.
Repetir cada comando con `--verify SHA` desde CPU. Exigir que todos los
sellos externos y el inventario vuelvan a coincidir. No se vuelven a
cargar modelos al verificar.

Separar cambios de texto, cambios de palabras normalizadas y variación
de las puntuaciones del motor. Contrastar la rama inicial con Turbo
independiente en el mismo dispositivo. Comparar la segunda lectura con
WLA2 independiente en CPU y también en GPU. Las diferencias de precisión
numérica y de arquitectura pueden alterar el resultado. Aunque coincidan
las 22 salidas, la integración con capturas privadas, caducidad, revocación,
colas, carga de producción y uso de recursos concurrentes requieren ensayos
separados. Este informe no guarda estados ocultos ni habilita lectores
en producción.
