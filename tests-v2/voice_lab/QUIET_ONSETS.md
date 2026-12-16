# QD6 · Aparición de un tono con el detector ya activo

## Prerregistro experimental del 16 de diciembre de 2026

Experimento exclusivamente sintético a partir de `f1ca052dcdc89dc1e9fb7d14b5ef6e7355820bf1`.
La primera ejecución QD5 queda fijada por SHA256
`674717ecf7ff4678811a6d40f96467c3603af36a7df882f4350f7dd1f351b01e`.
Sus 22 ondas con un alto primario A lo tuvieron por primera vez en los
cuadros 16 a 18, antes de poder registrar un inicio en PC2. Hay altos
posteriores en algunas ondas. No sabemos si la causa es el arranque de
la representación, una transición posterior o el propio tono mantenido.
Probamos la ruta A actual con toda la historia en una única pasada por
onda. B y C en QD5 también generaron cruces exclusivos. No se selecciona
otra conversión ni se estima el efecto de cambiarla.

**Precisión sobre QA de QD5.** En `test_quiet_tones.py`, el nombre abreviado
`test_witness_requires_distinct_frequencies_both_profiles_and_no_controls`
sólo significa que los controles no pueden aportar un testigo. La prueba
incluye un control alto y dos tonos admisibles y conserva ambos testigos.
Los controles sí intervienen en el veto separado por altas nuevas en B o C.
No se cambia QD5 ni se reinterpretan esos datos como un aval del detector.

## Matriz fija

Regenerar y verificar las señales, trazas y cuentas QD5 antes de usar el
informe. Conservar los 22 tonos altos de A en su orden original, sin
seleccionar nivel, perfil ni fase. Usar tres variantes de cada uno.

- `seen`, la misma señal. No es validación independiente.
- `neighbor`, el vecino inferior de frecuencia en QD5, con el mismo nivel,
  perfil y fase. Para 1000, 3000 y 7050 Hz usar 733, 2700 y 6000 Hz
  respectivamente. Exigir que esos controles no hayan cruzado en A.
- `shift`, sumar exactamente 37 Hz a la frecuencia de origen, sin búsqueda
  de óptimo ni cambio de ningún otro parámetro. Estos tonos no están en QD5.

Cada onda tendrá 64 cuadros de historia (5,12 s) y 72 de observación
(5,76 s), siempre en bloques de 1.280 muestras a 16 kHz. Para cada variante
usar tres fondos QF1 con semilla original, silencio digital, blanco de nivel 12
y red de 50/100 Hz con ruido de nivel 12. Conservar los primeros 64 cuadros.
Probar dos transiciones en cada combinación.

- `step` sustituye los 72 cuadros restantes por los primeros 72 del tono.
- `fade` usa la misma geometría y mezcla los primeros 8 cuadros de ese
  reemplazo con la continuación del fondo. Para i desde cero y N = 8 × 1280,
  ponderar el tono por `sin²(π i / (2 (N − 1)))` y el fondo por el complemento.
  Usar las muestras S16 ya canónicas, f64 y un solo redondeo al par.
  A partir del cuadro local 9 el tono coincide muestra a muestra con `step`.

Añadir tres fondos continuados sin intervención como controles comunes y
22 tonos prolongados sin transición. En éstos repetir cíclicamente la onda
completa QD5 de 88 cuadros hasta 136, sin corte en la fase ni en la envolvente
(16 períodos de modulación y un número entero de ciclos en las tres frecuencias).
Los 64 primeros cuadros siguen formando parte del historial. Estas series son
diagnósticas. Desde 75 cuadros idénticos, `signal_watchdog.rs` podría consultar
un fallo físico, circunstancia no reproducida en este banco. Registrar el primer
cuadro de una racha de 75 idénticos si existe. La pausa digital también es un
control artificial. Ninguna trayectoria equivale a un registro de la casa.

Total de 396 transiciones, 3 controles comunes y 22 prolongados. Son 57.256
cuadros y 361.218 llamadas ONNX, incluyendo por onda 136 de mel, 136 de
representación, 121 de primaria, 125 de P12 y 340 de Silero. ORT 1.24.3
en CPU, un hilo, pesos y umbrales idénticos a QD5. Reiniciar los estados al
cambiar de onda. Nunca reiniciarlos al pasar del cuadro 64 al 65.

## Comprobaciones y decisión

Conservar las series f32 exactas sobre las mismas muestras, el máximo de
Silero por cuadro y sus bloques pendientes, RMS, `low15` y `low26` de QD5.
Verificar contra QD5 las primeras 88 posiciones de fondos y prolongados.
Comprobar que las tres trazas de cada tratamiento coincidan durante los 64
cuadros previos con su control común. Desde el cuadro local 26 en primaria
y 22 en P12, sumando 8 para `fade`, exigir igualdad binaria con la cabeza
fría de referencia en esos índices. Para `shift` sin referencia previa,
usar el mismo desplazamiento con escalón sobre ceros. Exigir muestras S16
idénticas en el tramo de tono puro. No exigir convergencia a Silero.
Una discrepancia de estas identidades invalida el ensayo.

El cuadro local +1 es el absoluto 65. Conservar altos, posiciones de flancos
reales con su contexto anterior, primer alto absoluto, arrastre en +1, niveles
y VAD, cruces antes y después del límite de memoria. En prolongados distinguir
un flanco de un alto mantenido, y contar por separado flancos tras al menos
32 cuadros consecutivos por debajo del umbral. Sin flujo de captura nativo
no equivalen a varias aperturas.

Un evento nuevo exige que el **primer** alto primario absoluto sea posterior
al cuadro 64 y que su control común no tenga ningún alto primario. Un testigo
exige además `low15` en ese primer instante (RMS ≤ 0,004 y VAD < 0,20 en
f32 durante los últimos 15 cuadros, incluido el actual), sin P12 alto en la
onda tratada ni racha de 75 idénticos hasta ese instante. Un segundo alto
nunca corrige el primero. Registrar también `low26` y los eventos descartados.

Para considerar reproducido el patrón sintético con detector caliente exigir
testigos en `seen` en al menos dos frecuencias de origen y representación
de ambos fondos no digitales. Evaluar por separado el mismo criterio para
`shift` y `neighbor`. Si también aparece en vecinos, no atribuirlo a las
frecuencias seleccionadas. Si sólo hay altos prolongados o primeros cruces en
frío, descartar la explicación por nuevos inicios en esta matriz. Identificar
por separado los primeros cruces ya en el tramo convergido. No contar cada
combinación como evidencia independiente ni ajustar filtros, modelos o plazos.
Repetir la pasada con huellas idénticas antes de investigar aperturas nativas.
Ninguna medición concede autoridad ni acredita una apertura o una acción.

## Ejecución y lectura

En Bash usar el mismo entorno de QD5, en un árbol limpio. `L` apunta al
laboratorio externo y `PY` al Python de laboratorio. Se comprueban pesos,
módulo ORT, versión de NumPy y fuentes comunes. Se exige el archivo completo
QD5 con la huella prerregistrada, aunque exista un resumen de resultados.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$L/rc38-ort124/site"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=tests-v2/voice_lab/quiet_onsets.py
for trial in 1 2; do
    output="$L/rc38qd6r$trial.json"
    args=(--assets "$L/assets" --qd5 "$L/rc38qd5r1.json" --report "$output")
    nice -n 10 "$PY" -B "$runner" "${args[@]}"
    pin=$(sha256sum "$output" | cut -d' ' -f1)
    nice -n 10 "$PY" -B "$runner" "${args[@]}" --verify "$pin"
done
cmp "$L/rc38qd6r1.json" "$L/rc38qd6r2.json"
```

La salida usa creación exclusiva. Cotejar los sellos impresos con los
externos y conservarlos para una auditoría posterior. `--verify` regenera
la señal y repite todo el análisis sobre las trazas selladas sin ONNX.
Los pesos y el informe original siguen siendo necesarios. No se guarda PCM.

- En `rows[].events`, `first` y `freeze_at` son posiciones absolutas desde 1.
  Las listas de altos y flancos usan posiciones locales +1 a +72.
  `rises_after32` exige los 32 cuadros anteriores por debajo del umbral,
  independientemente del VAD. `rms_f32le` y las series de `trace` son
  f32 hexadecimales LE. Se omiten 15 y 11 posiciones iniciales sin puntaje
  en las series de primaria y P12 respectivamente. `first_level` describe
  el primer alto absoluto de la primaria y la longitud de la racha baja.
- `groups` distingue `background`, `long` y las 132 transiciones de cada tipo.
  En `long` y `background`, el corte 64/65 sólo fija una referencia temporal.
  Un contador de posiciones con sufijo `_waves` cuenta ondas con alguna
  posición. `settled` restringe los testigos al primer alto posterior o
  igual al límite de convergencia de la primaria desde el tono puro.
- En `criteria`, `witnesses` conserva los testigos incluso sobre silencio.
  Para decidir `warm_pattern` se excluye ese fondo **antes** de contar
  frecuencias distintas. Una coincidencia en `shift` apoya la extensión a
  esas frecuencias nuevas. Cada variante de un origen se repite en seis
  condiciones con la misma fase. Los fondos comunes se reutilizan.
