# HF18 · Actividad de voz en los dos canales del XVF3800

**Estado propuesto** el 17 de diciembre de 2026 UTC. En HF10 y
[HF16](PEER_EDGE.md) el resultado del VAD del canal alternativo no
decía si el detector activo ya había observado voz durante esos dos
segundos. Se necesita distinguir los dos casos antes de evaluar
otra configuración de micrófonos.

## Misma ventana y mismo permiso

Conservar los cuatro horarios de [HF16](PEER_EDGE.md). Cada resultado
del canal alternativo que sigue vigente al tomar el bloqueo del medidor
recibe una sola categoría del activo. La vigencia, alcance, identidad,
generación y plazo de 500 ms se verifican en el mismo trabajador. El
lector ocupado no acepta otra tarea. Un hueco o cambio de generación
impide usar la historia anterior. El cierre de bloque es inmutable.

En el medidor privado usar la salida de Silero que ya calculó el proceso
de sala. Por cuadro se registra si hay un pico mayor o igual a 0,50 y si
la observación es válida. Un dato ausente, fuera de rango o con eco nunca
se convierte en pico bajo. Conservar dos registros rotativos de 26 bits.
En ventanas homogéneas tomar los 25 más recientes. En las mixtas omitir
el último, que justificó el cierre y sólo entra en la siguiente serie.
Fijar la categoría al lanzar el trabajo, antes de liberar el bloqueo.
Los picos no viajan a la grabación o al panel.

El activo mantiene su contexto continuo y puede tener 256 muestras
pendientes del cuadro anterior de 1.280. En el otro canal Silero empieza
desde cero y quedan las últimas 256 muestras sin puntuar. Comparten los
mismos cuadros de referencia. El estado y la fase de evaluación pueden
diferir incluso con dos señales idénticas.

## Lectura local

Solicitar explícitamente `voice_pairs=True` sólo desde el diagnóstico
privado autorizado de `watch_audio.py`. No combinar modos. El encabezado
`hf18` exige el bloque de HF16 completo y el campo 14 de
`PrivateChannelFloor` con cuatro mensajes. Las vistas anteriores
eliminan esta extensión, incluso si faltan campos o son inconsistentes.
El diagnóstico normal, los eventos web y el panel quedan sin estos datos.

Los prefijos son `pair_early_`, `pair_sustained_`, `pair_soft_` y
`pair_mixed_`. Sea A el valor de `assessed` de la banda, P el de
`speech_like`, K el de `known`, Q el de `quiet`, S el de `sustained`,
R el de `peer_known`, T el de `peer_quiet` y B el de `both`.

| VAD del activo | Todas las evaluadas | Alternativo con voz |
| --- | ---: | ---: |
| Ningún pico | Q | T |
| Tres o más picos consecutivos | S | B |
| Otros picos | K − Q − S | R − T − B |
| Faltan datos | A − K | P − R |

Exigir en cada fila que ambas columnas sean no negativas y que la
segunda no supere la primera. Informar aparte las oportunidades sin
evaluar. La columna de voz indica tres o más picos consecutivos en el
segundo canal. Ninguna celda indica una palabra, un falso negativo o
una solicitud autorizada. Estos datos por sí solos no habilitan conmutar
el canal, reiniciar un equipo o ejecutar una acción.

## Contraste reproducible

En el checkout Linux de desarrollo y sin conexión a servicios se pueden
ejecutar los tres ensayos. Cada uno comprueba las huellas del lector,
el esquema y la implementación evaluada antes de medir.

```sh
python -B tests-v2/voice_lab/raw_pairs_cross.py
python -B tests-v2/voice_lab/mixed_voice_cross.py
python -B tests-v2/voice_lab/voice_pairs_cross.py
cargo test --locked --offline -p nexa-audiod --lib paired::
cargo test --locked --offline -p nexa-audiod --lib grpc::tests::hf18
cargo test --locked --offline -p nexa-web --lib private_wake_totals_never_reach_the_web_projection
```

HF18-D enumera las ocho posibilidades de una ventana y las 36 parejas
sin orden. Busca todos los vectores pequeños de una y dos evaluaciones
por banda, además de ceros, mutaciones de HF16 y extremos de entero.
El oráculo se obtiene de las secuencias posibles. Comparar las decisiones
de Rust, Python y el oráculo. Rechazar la candidata ante cualquier
diferencia. Comprobar por separado el caso de eco, la lectura vencida,
el lector ocupado, la revocación del permiso y la ausencia de datos
en la vista pública con los ensayos por socket.
