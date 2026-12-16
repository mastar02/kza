# HF5-C · Voz en el otro canal

Prerregistro de laboratorio sobre `c9b9d852`. Se pregunta si la regla fija de
HF5 reconoce voz sintética de distintos niveles y qué confunde con voz. El
experimento empieza con una ventana ya seleccionada. No reproduce la espera
de 75 cuadros de HF4, ni prueba que una sala esté desatendida, que haya una
invitación a actuar o que convenga cambiar de canal. No modifica permisos.

## Banco cerrado antes de inferir

184 ventanas de 32 000 muestras mono S16LE a 16 kHz, sin cabecera, sin escribir
PCM. El orden siguiente también define el sello de la serie. Se requiere
SHA-256 de PCM único por ventana. Un fallo de integridad invalida el ensayo.

1. Sólo `tune` de `corpus.py`, manifiesto SHA-256
   `c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da`.
   Validar el WAV por su huella antes de usarlo. Producto anidado de voces
   0, 1, 2, ítems 1 (pedido local), 18 (sin invocación), 43 (conversación),
   55 (mención), perfiles 0 y 1 (cerca y lejos), niveles 0,004 y 0,012,
   y tres recortes en este orden. `main` comienza 1 600 muestras antes de
   onset, `first_160` comienza 29 440 antes de onset y `last_160` comienza
   2 560 antes de end. En los dos últimos sólo caben los primeros o últimos
   160 ms del tramo directo marcado. Conservan el fondo y posibles reflejos.
   La marca de síntesis no garantiza actividad vocal en cada muestra.
   Hay 48 principales y 48 por extremo. Todas contienen fuente hablada,
   incluso la conversación y la mención. Se evalúan por separado.
2. Controles sin habla. En orden `white`, `filtered` (media móvil), `mains`
   (50 y 100 Hz con ruido), `pulsed`, `tone`, `knocks`. Para cada familia
   se usan tres realizaciones y en cada una los dos niveles anteriores.
   Las primeras cuatro toman de `quiet_floor.waveform(family, 512)` los
   cuadros 0, 250 y 500 como inicios. Los tonos son senos de fase cero a
   250, 440 y 1 000 Hz. Los golpes usan las tres ventanas de `white` y una
   envolvente cero salvo en tres ráfagas iniciadas en los cuadros 3, 12
   y 20. Cada una dura 640 muestras y decrece linealmente de 640 a 1.
3. Cuatro controles fijos sin ajustar nivel. Silencio, continua en +32767,
   los primeros dos segundos de `mains` multiplicados por 128 y saturados,
   y silencio salvo las últimas 256 muestras en +32767. Este último caso
   debe dar los mismos 25 picos que el silencio.

Para los 36 fondos escalables y las 48 voces principales, aplicar una ganancia
positiva única al recorte para el RMS nominal elegido (fracción de 32768),
redondear al entero más próximo con empates al par y limitar a S16.
Cada recorte parcial usa **la misma ganancia** que su principal. Así se evita
amplificar artificialmente el ruido al retirar casi toda la frase. Informar
el RMS obtenido y cuántos cuadros cruzan los niveles de HF4 por energía entera,
incluido el empate, sin filtrar ni condicionar el VAD por esos cruces.

## Testigo CPU y medidas

Silero SHA-256 `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`,
CPU de un hilo. En cada ventana reiniciar a cero el estado (2, 1, 128) y
el contexto de 64. Convertir S16 a f32 dividiendo por 32768. Pasar los 62
bloques completos de 512 muestras en orden, cada uno precedido por el contexto.
Quedan 256 muestras sin evaluar. Sin relleno ni transferencia a otra ventana.
El pico de cada cuadro de 80 ms es el máximo de las inferencias **completadas**
en él, alternando 2 y 3 llamadas desde el primero. Una ventana da positivo
si al menos tres cuadros consecutivos alcanzan 0,50. No se calibran umbrales.

Medir aciertos en principales, activaciones en cada extremo parcial y
falsas detecciones en controles, con sus denominadores. Desglosar por nivel,
perfil, voz sintética, contenido y familia según corresponda. Contar cambios
pareados al subir el nivel de la misma fuente. No sumar las réplicas como
observaciones independientes ni extrapolar a falsas alarmas por hora en casa.

Al contrastar Rust exigir una correspondencia uno a uno por SHA-256 de S16LE.
Comparar los 25 picos bit a bit, errores máximos y cruces de 0,50. Distinguir
las tres comparaciones entre la decisión Python, la regla recalculada sobre
picos Rust y el booleano del observador nativo. Cualquier discrepancia se
informa, incluso si no cambia el booleano. El informe nunca autoriza uso real.

## Reproducción fuera de Git

Con `L` absoluto, desde la raíz limpia y con los activos sintéticos ya fijados,
se puede obtener primero el sello sin cargar ONNX. El sello es el SHA-256 de
los 184 hashes de PCM en hexadecimal minúsculo, cada uno seguido de LF.

```sh
P=tests-v2/voice_lab/peer_voice.py
python -B "$P" "$L" --seal
python -B "$P" "$L"
python -B "$P" "$L" --rust-sha "$SHA_RUST" < "$L/hf5-native.jsonl"
```

`peer_voice.windows(root)` recibe un `Path` y produce por orden tuplas
`(pcm_sha256, pcm, meta)` en memoria. `pcm` es un vector NumPy S16LE de
sólo lectura, `meta` contiene categorías cerradas. Entregar el PCM al
testigo nativo sólo en memoria y descartar tras evaluar. La entrada opcional
es JSONL sellado (SHA-256 de los bytes completos), sin exigir orden, una fila
por ventana con sólo `pcm_sha256`, `peaks` (25 enteros u32 de f32.to_bits()
en orden temporal) y `detected` (booleano nativo).
