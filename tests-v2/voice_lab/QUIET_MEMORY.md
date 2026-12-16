# QD2 · Memoria de activación durante una cola de bajo nivel

## Prerregistro sintético del 16 de diciembre de 2026

Propuesta experimental sobre `ff45dcaf0bb56c37c218be6ba2e8c3cc3b72d01d`.
[PC2](PRIVATE_STARTS.md) observa el nivel y la actividad de los 14 cuadros
anteriores y del cuadro de apertura. El detector puede depender de una
ventana mayor. Este ensayo pregunta si cambiar sólo el prefijo anterior
a **15 cuadros idénticos de bajo nivel** puede cambiar un primer cruce.
No modifica la captura, permisos, umbrales ni la consulta al socket.

La [geometría de PC1](PRIVATE_WAKE_COVERAGE.md) incluye 480 muestras de
solape, ocho filas mel por cuadro, 76 filas por vector y 16 vectores
para el clasificador primario. El primer cuadro de la cola puede contener
solape del prefijo. A más tardar el vector 11 ya procede sólo de la cola.
P12 usa doce vectores y debe coincidir desde el cuadro 22. El primario debe
coincidir desde el 26. Las tres cotas son inclusivas. Se comprueban durante
toda la cola, incluso tras una coincidencia temprana o un puntaje saturado.

## Matriz fija

- Reutilizar en CPU los cuatro modelos verificados, la conversión S16 a
  float32, el truncado del adaptador y los fondos deterministas de
  [QF1](QUIET_FLOOR.md). Conservar los umbrales float32 del primario
  (0,40) y de P12 (0,90). Una tarea secuencial y un hilo por sesión.
- Usar sólo el banco sintético `tune` con las 348 ondas comprobadas y
  manifiesto SHA-256 `c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da`.
  Seleccionar en las tres voces y ambos perfiles las frases de índices 0
  y 1 (peticiones con nombre), 17 y 18 (mismos verbos sin nombre). Usar
  los primeros 34, 37 y 41 cuadros completos de cada onda. El inicio
  anotado está en el cuadro de índice 30, con fase variable. No alinear
  al pico, completar la frase, suavizar el corte ni seleccionar por éxito.
  La etiqueta describe la onda de origen, sin dar por completo el nombre.
- Añadir como prefijos sin voz los primeros 34, 37 y 41 cuadros de cada
  familia de QF1 a 512 unidades. Quedan 84 prefijos experimentales.
- Seis fondos para las colas. Cero digital, `white` a 1 y a 90,
  `filtered` a 40, `mains` a 90 y `pulsed` a 12 unidades RMS de QF1.
  Extraer los cuadros de índices 50 a 89 inclusive de cada minuto ya
  generado. Verificar en cada cuadro RMS normalizado ≤0,004 antes del
  truncado. No reescalar si un control falla.
- Para cada par, usar en el control los cuadros [50−p, 50) del mismo
  fondo, siendo p la longitud del prefijo, y sustituirlos por el prefijo
  experimental en el otro brazo. Concatenar la misma cola, idéntica bit a
  bit y sin relleno. Reiniciar entre señales, nunca en el empalme. Reusar
  cada uno de los 18 controles idénticos. Total de 504 pares y 20.160
  posiciones de comparación, correlacionadas por construcción.

## Criterios previos

1. Para cada cabeza contar por cuadro de cola (1 a 40) la diferencia
   exacta de puntaje float32, el máximo desvío absoluto y los cruces
   simultáneos, exclusivos y ausentes. Separar el inicio de una racha
   del arrastre desde el cuadro previo, incluido el último del prefijo.
   Distinguir el primer cruce desde el arranque de la señal. Una ventana
   aún incompleta no aporta un puntaje. Medir diferencias binarias de
   vectores, sin almacenarlos. Desglosar por tipo de prefijo, corte y
   fondo, manteniendo los denominadores por par y por cuadro.
2. Indicador principal por cabeza. En +15 a +25 inclusive, ¿hubo al
   menos un par con un cruce en el brazo experimental, sin cruce de su
   control en ese cuadro y sin cruce anterior de esa cabeza en **ninguno**
   de los brazos desde el inicio? Contar también el sentido inverso.
   El criterio principal de la hipótesis es al menos un caso directo
   del primario. Una diferencia numérica por sí sola no lo cumple.
   Los cruces exclusivos con antecedentes se muestran por separado.
   Si hay diferencias sólo antes de +15 o ninguna, no se atribuye una
   explicación a la recurrencia observada. Las pruebas no permiten
   estimar su frecuencia.
3. Invalidar toda la corrida si desde +11 los vectores difieren, si
   desde +22 difiere P12 o si desde +26 difiere el primario. Verificar
   además cada control frente al fondo sin recortar y los primeros 150
   cuadros de los seis fondos mediante la comprobación independiente de
   `WakeReplay` de QF1. La entrada, modelos, código y banco deben conservar
   sus huellas. Rechazar cambios, valores no finitos o salidas existentes.
4. Informar sólo huellas, agregados sintéticos, versiones y costos fuera
   de Git. No guardar audio, vectores, textos ni secuencias individuales de
   puntajes. Sin Silero, guardia, reservas, arbitraje, comandos o acciones.
   Un cruce experimental no acredita un inicio PC2 ni su desenlace. Una
   transición abrupta también puede excitar el detector. El efecto medido
   incluye esa frontera. No extrapolar a las salas ni autorizar despliegues.

## Reproducción y lectura

Desde un checkout limpio, con los recursos locales sellados de QF1 y
`tune`, usar rutas absolutas canónicas y un archivo de salida nuevo.

```sh
umask 077
nice -n 10 python -B tests-v2/voice_lab/quiet_memory.py \
  --assets "$L/assets" --bank "$L/tune" --output "$L/rc37qd2.json"
sha256sum "$L/rc37qd2.json"
python -B -m pytest -p no:cacheprovider -q \
  tests-v2/voice_lab/test_quiet_memory.py tests-v2/voice_lab/test_quiet_floor.py
```

- `criterion.primary_exclusive_first` aplica el criterio principal.
  `primary_reverse`, `probe_exclusive_first` y `probe_reverse` conservan los
  otros contrastes. Se cuentan pares, sin ponderarlos como llamados reales.
- En `overall` y `by.prefix`, `by.tail`, `by.length`, la fila de `by_frame`
  de índice 0 representa +1. Los índices 14 y 25 representan +15 y +26.
  `changed` designa el prefijo experimental y `control` el fondo continuo.
  `rise` empieza una racha, `carry` la continúa y `first` es el primer cruce
  de ese brazo. `direct` y `reverse` requieren ambos historiales sin cruces
  previos. `only_prior` indica exclusividad con un cruce anterior en al
  menos un brazo. Se cuentan todos los cuadros con ventana completa en
  laboratorio, incluso los de P12 a partir de su propio cuadro 12.
- `pairs_15_25` cuenta una vez cada par que satisface el indicador en
  cualquier cuadro de la banda. Las categorías pueden solaparse entre
  cuadros. `last_diff` es un histograma del último cuadro diferente, con
  0 para la igualdad en toda la cola. `stable_from` cuenta pares iguales
  desde el cuadro indicado inclusive hasta +40. `max_delta` es la mayor
  diferencia absoluta de puntaje entre los dos brazos en ese cuadro.
- Al repetir la ejecución con otra salida, comparar `measurements_sha256`.
  Cubre `overall`, `by`, `controls`, `criterion` y la huella ordenada
  `paired_input_scores_sha256` en JSON compacto de claves ordenadas. Las
  huellas de puntajes cubren float32 little-endian desde la primera ventana
  completa. Las duraciones quedan fuera de esta comprobación. El informe
  sólo se publica al completar todos los controles, en modo 0600.
