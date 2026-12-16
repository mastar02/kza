# Medición privada del mismo recorte antes de transcribir

**Estado** `proposed` · 16 de diciembre de 2026 UTC. El objetivo es detectar
problemas digitales que una transcripción por sí sola no puede distinguir.
La medición es descriptiva y no modifica ganancias, sala, activación, permisos
ni decisiones. No es una prueba de audibilidad ni de intención.

## Protocolo del recorte

Medir el PCM real que se envía al ensayo privado de señal, después de
preparar cada una de las vistas ya autorizadas. Se incluyen original,
pico, pasaaltos de 100 Hz con ajuste de pico y, cuando ya estaba disponible,
canal alternativo sin ajustes. No abrir otras entradas de audio. El trabajo
se ejecuta fuera del cerrojo de consentimiento y sin esperas de la captura.
Conservar solo agregados escalares del recorte y solo en su ventana privada.
No conservar audio adicional, secuencias, espectros, firmas, voz individual,
fechas ni perfiles. Vencimiento, pausa para visitas, interrupción y purga
siguen el contrato de la ficha. No emitir resultados por registro, métricas
públicas ni historial de comandos.

## Contrato

Cada lectura de `signal_trials` puede incluir `levels` únicamente junto a
un `replay` válido. Se admite su omisión por compatibilidad. Rechazar nulos
explícitos, arreglos, campos extra, valores negativos, fraccionarios y
coerciones. Las once claves obligatorias son enteros sin signo.
Cada entrada es mono de 16 kHz y cada valor es S16 representado exactamente
como F32 dividido entre 32768.

| Campo | Cálculo |
| --- | --- |
| `samples` | Duración de la ficha en milisegundos por 16, entre 1 y 112000 |
| `peak_abs` | Máximo del valor absoluto, de 0 a 32768 |
| `rms_floor` | Parte entera de la raíz de la media de cuadrados |
| `bias_abs` | Parte entera del valor absoluto de la media |
| `zeros` | Cantidad de muestras digitales en cero |
| `zero_run` | Mayor serie de ceros consecutivos en muestras, aun cruzando bloques |
| `repeat_frames` | Bloques completos de 1280 muestras idénticos al anterior y distintos de silencio digital |
| `near_full` | Muestras de magnitud al menos 32441, equivalentes al 99 % de escala o más |
| `rails` | Muestras en los extremos S16 exactos −32768 y +32767 |
| `x2_limit` | Muestras de magnitud al menos 16384 |
| `x4_limit` | Muestras de magnitud al menos 8192 |

Los dos últimos recuentos estiman exposición al límite digital de magnitud
32768 al multiplicar por dos o cuatro, sin AGC ni limitador. No predicen el
comportamiento del firmware. Tocar un extremo no prueba recorte analógico.
Para las vistas procesadas la proyección multiplicaría la señal ya
ajustada. Usar los dos canales neutros para estudiar la entrada.
El límite de siete segundos corresponde al ensayo de señal. La ventana
ambiental más larga no incluye estas vistas.
Una repetición puede provenir de un tono periódico o una señal constante.
Para la secuencia de bloques A, A, A se cuentan dos repeticiones si A tiene
alguna muestra distinta de cero. Se descarta el último bloque parcial solo
para este indicador.

Además de los rangos exigir que se cumplan todas estas relaciones.

- `bias_abs <= rms_floor <= peak_abs`.
- `zero_run <= zeros <= samples`. Ambos contadores son cero a la vez.
  `zeros == samples` exige `zero_run == samples` y equivale a `peak_abs == 0`.
- `rails <= near_full <= x2_limit <= x4_limit <= samples - zeros`.
  Cada contador por umbral absoluto es positivo si y solo si el pico
  alcanza su umbral. Si `rails > 0`, el pico es al menos 32767. Si el pico
  es 32768, hay al menos una muestra en un extremo.
- `repeat_frames <= max(0, floor(samples / 1280) - 1)`. Si hay repeticiones
  debe haber al menos `repeat_frames + 1` muestras no nulas.

## Evaluación

Usar señales S16 conocidas con cero digital, impulsos, extremos asimétricos,
desplazamiento de continua, cuadros idénticos, fragmento parcial y cambios
en las fronteras. Contrastar con un cálculo independiente en el laboratorio.
Verificar las cuatro vistas, fallo de lectura con señal válida, vencimiento
y exposición exclusivamente en la ficha privada. Comparar tiempos y memoria.
Los ensayos de acción deben mantener los mismos recibos simulados.

Para medir el coste de un recorte de siete segundos con optimización
del paquete de Brain, desde la cuenta de desarrollo en Linux, ejecutar
el ensayo local sin hardware. Incluye diez calentamientos y 201 mediciones
por señal. Usar el rango entero superior para los percentiles 50, 95 y 99.

```sh
cargo test --offline --locked --config profile.test.package.nexa-brain.opt-level=3 -p nexa-brain --lib digital_levels_cost -- --ignored --nocapture --test-threads 1
```

Se mide únicamente el recorrido de muestras. El tamaño de cada opción de
niveles ya está incluido en la reserva de la serie de cuatro vistas y
no depende de la duración del audio. La duración reportada excluye el
filtro, la transcripción, el cifrado, la red y la interacción con el panel.
