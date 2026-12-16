# QF1 · Cruces de activación en fondos sintéticos sin habla

## Prerregistro del 16 de diciembre de 2026

Hipótesis experimental previa a la inferencia. El detector primario a
0,40 podría superar su umbral en más fondos sintéticos de baja amplitud
que P12 a 0,90. Comparar el mismo fondo en los dos detectores. Mantener
los umbrales y modelos fijados en [la prueba de señal](WAKE_SIGNAL.md).
No cargar grabaciones, bancos de voz, micrófonos ni datos domésticos.

### Señales fijas

Una escena de cero digital y cuatro familias por siete amplitudes.
Cada escena dura 60 segundos, con 750 cuadros seguidos de 1280 muestras
mono a 16 kHz. Total de evidencia de 29 minutos y 21 750 cuadros.
Reiniciar la historia solo al cambiar de escena. Cada familia conserva la
misma realización al variar la amplitud. Los siete niveles solicitados
son 1, 12, 40, 90, 130, 256 y 512 unidades RMS de PCM16.

Generar por familia una secuencia uniforme blanca con PCG64 de NumPy.
Tomar los 16 bits altos de cada entero crudo de 64 bits, restar 32767,5
y dividir por 32768, en float64. Fijar estas cuatro transformaciones.

| Familia | Semilla | Señal antes de ajustar su RMS |
| --- | --- | --- |
| `white` | 20261216 | Ruido blanco uniforme |
| `filtered` | 20261217 | Media móvil de 32 muestras consecutivas, generando 31 adicionales al inicio |
| `mains` | 20261218 | Seno de 50 Hz más 0,45 veces un seno de 100 Hz con fase de 1,2 radianes y 0,15 veces el ruido |
| `pulsed` | 20261219 | Ruido por una envolvente repetida cada 50 cuadros, sin reiniciar el generador |

Para `pulsed` aplicar sucesivamente ganancias de 1, 4, 0,25, 2, 1 y 0
durante 16, 2, 12, 3, 7 y 10 cuadros. Ajustar la ganancia una sola vez
por minuto completo, incluidas las pausas. Redondear al entero más
cercano con empates al par y rechazar saturaciones. Convertir a float32
dividiendo por 32768. Registrar por separado el RMS efectivo después de
la multiplicación por 32767 y truncado del adaptador. Un nivel de entrada
distinto de cero puede producir cuadros enteros de cero tras esa conversión.

### Historia, control de identidad y métricas

- Ejecutar en CPU, una sola tarea y un hilo por sesión. Para cada minuto
  obtener en una llamada a `wake_contrast.Stream` la historia causal, con
  solape de 480 muestras y estado inicial de unos. Evaluar las dos cabezas
  sobre los mismos vectores respetando el ancho temporal de cada ONNX.
  Antes de disponer de la ventana completa la cabeza está pendiente.
- Separar del resultado principal los primeros cuadros de calentamiento.
  Usar el mayor entre 30 y la ventana más larga más 10 cuadros para
  reemplazar toda la historia mel inicial. Informar además el minuto
  completo. No reiniciar al terminar el calentamiento ni durante las pausas.
- En una evaluación de control independiente de cada minuto, comparar los
  primeros 12 segundos con `WakeReplay` de `wake_signal.runtime`. Repetir
  en el recorrido por cuadros sus 30 cuadros previos y 10 posteriores de
  ceros. Exigir identidad del máximo float32 y primera posición de ambas
  cabezas en los 150 cuadros más la cola. Exigir además que los puntajes
  del intervalo común posterior al calentamiento sean idénticos a los del
  minuto continuo. No sumar estas repeticiones a la exposición medida.
- Un cuadro cuenta si el puntaje alcanza o supera el umbral float32 de su
  cabeza. Un episodio empieza con el primer cuadro de una racha consecutiva
  y se atribuye a la fase en la que empieza. Identificar rachas que siguen
  activas al entrar en la fase estable. Registrar máximos con la primera
  posición desde 1, cuadros con cruce, episodios y cuadros emparejados con
  cruce de ambos, de uno solo o de ninguno. Agregar por familia y nivel.
- Criterio principal sobre **28 fondos distintos de cero** durante la fase
  estable. Un fondo cuenta una vez por cabeza si tiene algún cuadro con
  cruce, aun si el episodio comenzó durante el calentamiento. La hipótesis
  se cumple en esta matriz solo si hay más fondos exclusivos del primario
  que de P12. Mostrar también el subconjunto de 1 a 130 y dejar el cero
  digital como control aparte. No seleccionar niveles después de medir.

Registrar huellas de código, modelos, señales y puntajes, versiones,
duraciones y conteos agregados. Un fallo de integridad o de equivalencia
invalida la ejecución. No guardar PCM, vectores ni secuencias de puntajes.
Las realizaciones reescaladas están correlacionadas. Ni la presencia ni la
ausencia de cruces estima falsos positivos por hora en una casa. La prueba
no evalúa VAD, ASR, admisión ni acciones y no cambia permisos ni producción.

## Ejecución y lectura

Desde un checkout limpio, con la raíz absoluta del laboratorio fuera de
Git y los cuatro modelos de `wake_signal.runtime` ya verificados, ejecutar

```sh
python -B tests-v2/voice_lab/quiet_floor.py --assets "$L/assets" --output "$L/rc37qf1.json"
```

El archivo de salida debe ser nuevo y quedar fuera de los modelos. Se
publica completo con modo 0600. Las pruebas puras se ejecutan desde la
misma raíz sin cargar modelos.

```sh
python -B -m pytest -p no:cacheprovider -q tests-v2/voice_lab/test_quiet_floor.py
```

- `criterion.nonzero` aplica el criterio principal. `difference` es la
  cantidad de fondos exclusivos del primario menos la de P12. Un empate
  puede incluir cruces. Consultar `paired_scenes` para distinguirlo.
- `overall`, `by_family` y `by_level` incluyen la fase completa `full`,
  el calentamiento `warmup` y la fase `steady`. `paired_frames` incluye
  solo cuadros en que ambas cabezas tenían ventana suficiente. En cada
  cabeza `pending_frames` indica cuántos cuadros quedaron sin puntaje.
  El campo `carry_in` cuenta escenas con rachas iniciadas en la fase previa.
- `scenes` conserva las métricas por combinación, el primer índice de
  cada máximo y la verificación del prefijo. Las huellas de los puntajes
  cubren los float32 little-endian en orden desde la primera ventana
  completa de cada cabeza. `measurements_sha256` cubre el arreglo de
  escenas en JSON compacto con claves ordenadas, sin los tiempos.
- En `timings`, `continuous_s` mide el recorrido de los minutos.
  `check_s` incluye la comprobación independiente, con `replay_s` como
  subconjunto. La primera llamada a `WakeReplay` incluye su carga diferida
  y se indica también en `first_replay_s`. No sumar estos subconjuntos.
