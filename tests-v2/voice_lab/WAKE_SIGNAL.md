# Sensibilidad del detector al nivel y al filtro de la misma señal

## Protocolo previo del 15 de diciembre de 2026

Estado `proposed`. Una variación de nivel puede cambiar las palabras en
Turbo. Antes de agregar otro cálculo al servicio privado, medir si también
cambia la evidencia acústica de nombre. El ensayo es local y exclusivamente
sintético. No incorpora audio de la casa, entrenamiento ni acciones.
No mide hardware estéreo, aceptación, recorrido continuo o tiempo en vivo.

- Fijar los bancos completos `tune`, `guard` y `holdout` por manifiesto y
  huellas WAV del laboratorio. Ya se usaron en pruebas anteriores. No
  elegir parámetros con estos resultados. Usar `named` y `request` de cada
  entrada para distinguir pedido, control con nombre inicial y control sin
  nombre inicial. Una mención posterior al inicio puede ser intencional
  en un control. Un cruce de umbral no es una acción.
- Tomar los primeros 87 cuadros completos de 80 ms del WAV a 16 kHz.
  Es el máximo intervalo emparejable en la revisión privada. No elegir el
  origen con el detector ni usar el final de voz anotado para cortar. Registrar
  las frases que aún no terminan en esa ventana y su desglose por grupo.
  El recorte de una negación deja de ser seguro para puntuar una acción.
- Comparar por entrada `neutral`, `peak` y `hp100`, las tres preparaciones
  de [SIGNAL_VIEWS.md](SIGNAL_VIEWS.md). Todas parten del mismo PCM16. Los
  dos ajustes necesitan el máximo de todo el intervalo. No son causales
  para decidir en qué instante empezar a escuchar.
- Ejecutar en CPU la receta privada `oww-p12-v1` sin compartir historia
  entre llamadas. Fijar máximos y posiciones de la cabeza primaria y P12.
  Comparar en precisión binaria de 32 bits con 0,40 y 0,90 respectivamente,
  sin calibrar. Mantener los máximos de la cola de contexto del comparador
  identificados aparte. No confundir la posición del máximo con el primer
  cruce. Rotar el orden de las tres vistas por entrada.
- Publicar recuentos por banco, perfil y grupo, ganancias y pérdidas pareadas
  frente a neutral, cambios de posición del máximo, p50, p95, p99 de cómputo
  y huellas del código, modelos, señal y resultados. Medir una primera
  llamada en frío aparte. Verificar que los casos de entrada y las fuentes
  no cambien bajo la ejecución. Un error invalida el resultado completo.
- Solo merece un nuevo ensayo como mejora de detección una preparación
  con al menos una ganancia en pedidos de ajuste y otra en primera reserva,
  sin pérdidas de pedidos y sin nuevos cruces en controles sin nombre en
  ninguno de los tres bancos, para la misma cabeza. Advertir los casos
  nuevos de controles con nombre por separado. No se permite promover una
  preparación ni autorizar acciones a partir de esta prueba.

## Ejecución

Desde el checkout limpio en Linux, usar el entorno de Python de
`replay_parity.py` con NumPy y ONNX Runtime. `ASSETS` contiene
`models/wakeword` y `review-models`, con los cuatro archivos verificados
por el trabajador de revisión. El directorio de salida debe ser nuevo,
fuera de Git y de los bancos. No usar grabaciones personales.

```sh
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 13 python -B tests-v2/voice_lab/wake_signal.py "$OUT" \
  --tune "$LAB/tune" --guard "$LAB/guard" --holdout "$LAB/holdout" \
  --assets "$ASSETS" --jobs 3
sha256sum "$OUT/run.json"
```

Con tres procesos cada banco utiliza un trabajador y una sesión propia
por modelo. Con `--jobs 1` los bancos se ejecutan en serie. El primer
cálculo sobre silencio mide la carga de cada banco y queda fuera de los
percentiles. Cada preparación se mide desde la entrada en `evaluate` hasta
el retorno de los dos máximos, sin incluir la preparación ni el disco.
Se informa por separado si el máximo está en alguno de los diez cuadros
de margen del detector después del intervalo.

Leer `banks.<banco>.groups.<grupo>.views.<vista>.<cabeza>` y `criterion`.
Los archivos JSONL por banco conservan huellas, posiciones, grupo y
puntuaciones. La ausencia de `run.json` indica que no hay evidencia válida.
Una prueba fallida puede dejar una reserva vacía. No sustituir el directorio.

## Primera ejecución en CPU

El protocolo designa a `tune` como ajuste y a `holdout` como primera
reserva. `guard` aporta solo controles. Con el programa de `70330638` y
tres procesos se midieron 1204 entradas. No hubo picos sobre umbral en
el margen posterior de ningún pedido. En los controles sin destinatario
de `guard` hubo tres de esos picos del primario en cada preparación.
El máximo posterior no informa dónde fue el primer cruce. El margen se
incluye en el criterio original. La columna de recortes cuyo fin de voz
queda fuera del intervalo de entrada cuenta 96 de 288 controles dirigidos
y 92 de 288 sin invocación de `guard`. En los otros dos bancos son cero.

| Cabeza | Señal | Ajuste sobre 102 | Primera reserva sobre 120 | Ganados / perdidos | Nuevos sin nombre / dirigidos |
| --- | --- | ---: | ---: | ---: | ---: |
| Primaria | Original | 34 | 63 | 0 / 0 | 0 / 0 |
| Primaria | Pico | 30 | 62 | 1 / 6 | 2 / 5 |
| Primaria | Pasaaltos y pico | 31 | 61 | 0 / 5 | 1 / 4 |
| P12 | Original | 98 | 90 | 0 / 0 | 0 / 0 |
| P12 | Pico | 99 | 90 | 1 / 0 | 4 / 3 |
| P12 | Pasaaltos y pico | 99 | 90 | 1 / 0 | 5 / 2 |

Los dos últimos pares de columnas comparan contra la señal original en
los tres bancos. No hubo ninguna combinación elegible. Puntuar un prefijo
con un reinicio de historia en cada entrada no reproduce la escucha continua
ni el arbitraje entre salas. El informe `run.json` tiene SHA-256
`f17e4fbf7d64dcdb67744705af8dd2389e6175569c6763227efa8d5ee18bcccb`.
