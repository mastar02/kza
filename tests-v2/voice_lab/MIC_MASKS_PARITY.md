# Control nativo de la comparación de máscaras

## MM1-P antes de la ejecución, 16 de diciembre de 2026 UTC

**Estado** `proposed`. Control de implementación posterior a
[MM1](MIC_MASKS.md) sobre base `d05fb250bd4f999b8aa6ad3743a304d18db8c3a4`.
Ya se conocen los resultados del ensayo. La revisión independiente
señaló dos riesgos. Un cambio de probabilidad puede mover una etiqueta
de Silero y una diferencia de redondeo puede decidir el corte de 3 dB.
La hipótesis previa es paridad exacta en ambos casos.

Usar exclusivamente las tres series sintéticas de MM1 ya medidas.
Fijar el índice y los bytes de cada serie antes de generar o evaluar
vistas. La comprobación original sobre 33 756 bloques frente a GP1 ya
coincidió bit a bit. No abrir la reserva ciega ni datos de la casa.

| Archivo | SHA-256 |
| --- | --- |
| run.json | `35d13cade6c4785c20cee43190e52a296db5acb259c295fef83903a510b3925d` |
| tune.jsonl | `9620e22655128582c3e0ee125ea446e60b2d0f15c6848a2f28586f3acc34cce2` |
| guard.jsonl | `b5918b350edd9b8e579c3c72a38079ff87a43e614a7c47bab5cdd6d153432dda` |
| holdout.jsonl | `87870e1a7e8dfd9c5a30d8a2aacdf1c97a1e89d2fe4732df16b884d75203f77b` |

1. Incluir las 388 ondas `near` en el orden original y en cada una las
   cuatro vistas A, B, C y A160. Son 1552 ventanas, 135 024 bloques y
   336 784 trozos completos de Silero. Verificar todas las fuentes y
   pesos e intercambiar las mezclas F32LE por entrada estándar entre
   dos procesos locales. Ningún WAV ni PCM adicional en disco.
2. Aplicar la conversión a S16 en Rust antes de inferir y exigir la huella
   de cada vector de enteros. Reiniciar el Silero real de `nexa-audiod`
   en cada ventana con el modelo fijado por MM1 y biblioteca CPU de GP1.
   Comparar todos los bits F32 y las tres clases. Contar aparte bloques
   hasta 0,00001 de 0,2 o 0,5 en F32. Construir también la máscara de
   ventana a partir de los bordes sintéticos. Las clases en Rust usan
   los límites de `Frame::classify` sin eco.
3. Derivar en Rust las sumas S16, conteos y agrupaciones comunes a
   ambos lados. Verificar el par de canales y obtener los cocientes
   de `Paired::card` del propio archivo de revisión de Brain. Comparar
   388 × 4 pares × 3 máscaras, 4656 comparaciones y 9312 cocientes.
   Verificar conteos, nulos, décimas, diferencias, disponibilidad y
   categoría con los mismos límites inclusivos de MM1. Contar cuántos
   módulos de diferencia llegan a 29, 30 o 31 décimas.
4. Controlar aparte el ejemplo de doce bloques y los límites con
   amplitudes S16 de 14 044, 14 045, 14 206 y 14 207 respecto de 10 000.
   Con tres bloques de cada clase se esperan 29, 30, 30 y 31 décimas.
   Invertir las potencias debe producir los valores opuestos.
5. Aceptar paridad solo con coincidencia completa de cada serie.
   Contrastar por separado las huellas de PCM, probabilidades, clases,
   cocientes y preferencias. Un desacuerdo deja la prueba sin validar.
   Conservar únicamente huellas y cifras del banco simulado.
   La paridad valida las implementaciones para estas entradas. Los
   generadores de mezclas siguen siendo compartidos. No permite inferir
   cuál es el micrófono adecuado de una sala ni autoriza cambios de
   captura, permisos o acciones.

## Reproducción

### Alcance de los puntos 2, 3 y 5

El proceso de prueba invoca `Silero::speech_probability` de audiod y
`Paired::validated`, `matches_other`, `add` y `card` de Brain. La aritmética
de los cocientes y su redondeo provienen de ese módulo de Brain. El test
reproduce por separado las condiciones de `Frame::classify` sin eco,
la acumulación de energías, la cobertura mínima y el criterio que ordena
los canales. Las huellas contrastan estas fórmulas con los resultados
de MM1. No se invoca el clasificador de bloques de captura ni el código
del panel que ordena las fichas. Esta prueba por sí sola no detectaría
un cambio de comportamiento en esos componentes. La comprobación de
fuentes puede advertir cambios en los archivos incluidos en el inventario.

### Ejecución y lectura del informe

Registro previo `a3cca02a6137fd28521d076494c13082ca18f31a`. Ejecutar desde
la raíz limpia del checkout de desarrollo Linux, con Cargo offline y la
misma versión de NumPy que en MM1. `L` contiene los bancos, los activos y
la salida de MM1 fijada arriba. Usar un directorio nuevo `PARITY` fuera
de esos insumos y de Git.

```bash
set -euo pipefail
umask 077
cargo test --locked --offline -j1 -p nexa-audiod --features hardware,voice-lab --test mic_masks
RUNNER=tests-v2/voice_lab/mic_masks_parity.py
ARGS=("$PARITY" --lab "$L" --mm1 "$L/rc33masks1" --ort "$L/assets/lib/libonnxruntime.so")
CUDA_VISIBLE_DEVICES='' python -B "$RUNNER" "${ARGS[@]}"
```

Conservar en `PIN` la huella `sha256` del único archivo publicado,
`run.json`. Para leer el resultado y comprobar de nuevo los insumos,
las mezclas, los enteros S16 y las huellas esperadas sin recompilar ni
ejecutar inferencia, usar el mismo checkout.

```bash
python -B "$RUNNER" "${ARGS[@]}" --verify "$PIN"
```

`--verify` coteja la huella externa del informe y los datos de la
corrida con las fuentes actuales y los archivos fijados. Reconstruye
las mezclas en Python y calcula las huellas esperadas a partir de los
valores ya registrados por MM1. No vuelve a ejecutar Rust ni vuelve
a comprobar el binario de prueba. La huella del binario identifica el
ejecutable usado durante la medición original y queda ligada al informe.
Para comprobar una ejecución nativa nueva se debe correr el primer
comando de medición en otro destino.

El driver identifica en la salida JSON de `cargo test --no-run` el
ejecutable de este test con ambas funciones opcionales, verifica su
procedencia y comprueba que su huella siga igual al terminar. El proceso
Rust verifica las huellas originales de MM1 y cada vector S16 antes
de inferir. Reutiliza el módulo `review/archive/channels.rs` sin modificarlo
y copia las constantes de capacidad de su módulo padre.

La compilación tiene un límite independiente de una hora. La fase
nativa tiene 300 segundos en total desde el lanzamiento, incluidos
el envío por la tubería en memoria y la espera final. Cada escritura
parcial y cada espera consultan el mismo vencimiento monotónico. Si el
lector se detiene, se cierra la entrada sin esperar a vaciar un búfer,
se termina el proceso y se recoge su estado.

El inventario compara `Cargo.lock` con MM1 y registra en MM1-P las
huellas de los manifiestos de compilación, las constantes de DSP, las
interfaces de audio y las fuentes de nexa-proto que definen los mensajes
usados. Estas últimas huellas se comprueban al inicio, al terminar y
al verificar el informe. Las dependencias adicionales de MM1-P carecen
de huellas individuales en el registro original de MM1.

En cada banco la serie respeta el orden de filas de MM1. Las vistas
siguen A, B, C y A160. Los pares siguen A/B, A/C, B/C y A160/B. Para
cada par se usa la máscara del primer lado, luego la del segundo y
finalmente la ventana. Se informan cinco huellas SHA-256 sobre los
siguientes bytes consecutivos, con todos los números en little endian.

- `pcm` incluye el SHA-256 hexadecimal ASCII de los enteros S16 por
  vista y el conteo u32 de muestras que exigieron saturación.
- `probabilities` incluye los 87 valores F32 por vista y `classes`
  las etiquetas ASCII V, B y U por vista y de la ventana tras cada fila.
- `ratios` incluye cuatro i32 por comparación, dos conteos de bloques
  y dos razones en décimas. `ranks` contiene dos i32 por comparación,
  la diferencia en décimas y el resultado (1 primero, −1 segundo,
  0 empate, −2 ausente). Una razón o diferencia ausente usa el mínimo
  i32.
- Los conteos `near_vad`, `near_cut` y `available` contabilizan bloques
  cerca de un límite de probabilidad, comparaciones cerca de 3 dB y
  comparaciones con cobertura respectivamente.
