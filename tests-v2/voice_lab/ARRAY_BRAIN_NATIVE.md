# Admisión de luces en cuatro salas simuladas

Protocolo nativo v1, 15 de diciembre de 2026. Ensayo propuesto sobre
`63dde40a`. La [matriz de salas](ARRAY.md) indica dónde y con qué
incertidumbre se publicó una captura. El ensayo de
[sesiones](SESSION_BRAIN.md) mide las decisiones para un solo escritorio.
Este adaptador separa ambos factores. Mantiene fija la lectura y entrega a
Brain el micrófono, el tipo de captura, la competencia y la incertidumbre
que indique el ensayo. Permite distinguir una aclaración justificada de un
control mal dirigido cuando el verbo y el objeto se oyeron enteros.

## Entrada y ejecución

Usar exclusivamente entradas sintéticas en un directorio de laboratorio
fuera del repositorio, sin grabaciones, conversaciones, identificadores de
personas o datos de servidores. Los nombres de sala son los cuatro nombres
del ejemplo versionado. Cada fila crea servicios ficticios locales, un
directorio efímero y una casa nueva, sin conexiones a la instalación.
El transcriptor recibe ceros de la longitud declarada y devuelve las
lecturas indicadas en orden. El modelo conversacional local simulado
responde HTTP 503 y está deshabilitado el acceso a la nube.

```sh
NEXA_ARRAY_INPUT="$L/array-in.jsonl" NEXA_ARRAY_OUTPUT="$L/array-out.jsonl" \
  cargo test --locked --offline -p nexa-brain --test array_brain -- \
  --ignored --exact synthetic_array_brain
```

Usar rutas absolutas, entrada regular de 1 a 65 536 filas UTF-8, como
máximo 64 MiB en total y salida nueva. Hasta cuatro sesiones concurrentes,
orden de salida idéntico a la entrada. Si el proceso falla, descartar
cualquier informe parcial. Una línea por publicación, con claves exactas
y todas obligatorias salvo `initial_on`.

```json
{"schema":"nexa-array-brain-v1","id":"array-001","room":"escritorio","kind":1,"solo":true,"ambiguous":false,"score":0.85,"rms":0.04,"samples":32000,"shadow":"","leading_speech_cut":false,"command_tail":"quiet","initial_on":true,"reads":[{"text":"Nexa, apagá la luz","avg_logprob":-0.2,"no_speech_prob":0.01,"compression_ratio":1.0}]}
```

| Clave | Contrato |
| --- | --- |
| `id` | Único, prefijo `array-` seguido de 1 a 90 caracteres ASCII alfanuméricos, punto, guion o guion bajo. |
| `room` | Micrófono elegido entre `escritorio`, `living`, `cocina` y `hall`. La verdad de referencia queda en el evaluador externo. |
| `kind` | 1 para principal y 4 para recuperación. |
| `solo`, `ambiguous` | Booleanos separados. `solo=true` excluye recuperación y ambigüedad. Una elección con competidores puede seguir siendo clara. |
| `score`, `rms` | Números finitos representables en precisión simple entre 0 y 1. |
| `samples` | De 1 a 112 000 muestras de 16 kHz. Se aproxima el instante de activación a los 2 s desde el inicio o al fin si dura menos. |
| `shadow`, `leading_speech_cut` | Texto de contraste, vacío si falta, e indicador booleano de inicio cortado. |
| `command_tail` | `quiet`, `continued` o `unknown`. Solo `quiet` puede acreditar una acción. |
| `initial_on` | Booleano, por defecto verdadero. Fija el estado inicial de los cuatro grupos y Cosmos. Usar el mismo valor en las dos condiciones de cada contraste. |
| `reads` | Una o dos lecturas con texto y las tres medidas finitas del ejemplo. Hasta 4096 bytes UTF-8 por texto, incluido el contraste. No se fuerza a Brain a consumir la segunda. |

## Comprobaciones

Cada grupo `light.grupo_<sala>` contiene una hoja `light.fixture_<sala>`.
Solo el conjunto `nexa_room.escritorio` añade
`switch.escritorio_cosmos`. Encender el conjunto requiere luz seguida de
Cosmos y apagarlo requiere el orden inverso. El contraste principal es de
encendido y apagado. Las luces también admiten brillo y color RGB para
detectar efectos que no correspondían. Cada sesión evalúa una primera
entrega y una reentrega del mismo paquete binario en el mismo Brain.

La salida usa `schema=nexa-array-brain-result-v1`. Cada fila incluye
`id`, `input_sha256` del archivo completo y `wire_sha256` del paquete
protobuf reproducido, en hexadecimal minúsculo. Comprobar los tres y la
cobertura de filas antes de reutilizar un informe.

- `admitted`, `reason`, `path` y `failure` describen el primer veredicto.
  El primero es booleano y los tres siguientes son cadenas o nulos.
  `decision_ms` mide hasta ese veredicto, sin preparación, reconocimiento
  acústico ni espera real de los cuadros posteriores.
- `reads_requested` cuenta solicitudes de lectura de orden. `missing_read`
  indica si se agotó el guion. `tail_checked` confirma una única consulta
  de continuidad para la misma sala, captura y generación.
- `playback` vale `completed`, `silent`, `cancelled`, `unconfirmed` o
  `timeout`. `clarification` exige admisión, la frase exacta que pide la
  habitación y reproducción completa en el simulador. Se distingue
  `ask_explicit_room` de una orden principal de `recovered_room` de una
  recuperada. Esta última razón también aparece al ejecutar un pedido con
  destino explícito. `llm_calls` cuenta consultas al modelo simulado.
- `posts` registra los envíos en orden, por ejemplo
  `[{"path":"light/turn_off","body":{"entity_id":"light.fixture_escritorio"}}]`.
  `receipts` conserva `entity_id`, `operation`, `status` y `effects`
  de cada recibo. Cada efecto conserva esos tres primeros campos.
  `final` informa el estado booleano de cada sala y de `cosmos`.
- `confirmed` exige admisión, consulta de silencio con resultado
  `quiet`, envíos efectivos, confirmación de todos los recibos y hojas,
  concordancia de hojas y operaciones y estado final coherente.
  El evaluador externo debe comprobar además el destino esperado,
  la cantidad y orden exactos y los argumentos de los envíos.
  Un efecto confirmado en la sala equivocada es un error.
- `duplicate_skips` debe ser 1. Si la segunda entrega llega a transcribir,
  responder, consultar continuidad o enviar acciones, el ensayo falla.
  Esta prueba no acredita deduplicación con dos identificadores distintos,
  después de reiniciar ni entre procesos diferentes.

Antes de interpretar porcentajes, contrastar la luz local con la luz
explícita, las cuatro salas, el inicio recortado, la frase que continúa,
los empates, la recuperación y los controles sin orden. Mantener como
fallos los efectos de control, las acciones adicionales y los cambios de
sala no pedidos. No acreditar una acción por una respuesta verbal ni
inferir autorización o capacidad real desde la casa ficticia.
