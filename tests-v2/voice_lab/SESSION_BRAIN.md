# Dos pedidos en una misma casa simulada

## Prerregistro del 15 de diciembre de 2026

Propuesta de laboratorio, base de implementación `79788a8094ef25773d7ed1934f399fe7fffb50bc`.
Se conocen los resultados anteriores por separado. La hipótesis es que una
casa compartida puede cambiar la interpretación, el estado consultado o la
ejecución del segundo pedido. Reentregar el mismo mensaje debe ser inocuo.
Congelar esta matriz y estos criterios antes de implementar y medir.

### Evidencia previa

Tomar sólo el ensayo sintético neutral de [Brain por recorte](PAIRED_BRAIN.md)
en `b2bfb3dbbd2cc0675948a162127ad55818fc1bcc`, protocolo `8c11f4ac`.
Fijar SHA-256 de sus informes y del [banco](FLOW_PAIRS.md).

| Archivo | SHA-256 |
| --- | --- |
| Brain, run.json | `1ffc7ce5577f2b5b660e1672e4e828f5170dafe56fe00f02d8e5b68507feef5b` |
| Brain, cases.jsonl | `c0bf80e6b6f276d27d80987a4cbb275ac6567c3350df03ce02cf23d283103aa7` |
| Banco, run.json | `9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512` |

- Verificar informes completos, configuración, procedencia y los 13 archivos
  de resultados. Verificar manifiesto, regiones y 360 WAV por huella, límites,
  orden y PCM de cada recorte. Reconstruir puntuación y casos históricos a
  partir de las decisiones y recibos. No leer modelos ni repetir detección o
  ASR. La cadena externa hasta las cinco transcripciones se hereda del informe
  fijado, sin atribuirle el Git nuevo ni regenerar sus versiones anteriores.
- Copiar las tres entradas de decisiones **byte por byte**. Cada política
  conserva sus publicaciones nativas y su única lectura Turbo sin pistas,
  identidades, origen, sombra, tiempos de recorte, calidad, cola y cortes.
  `speech` y `named` quedan excluidos. Las etiquetas sólo se usan al evaluar.
  Ningún texto, permiso o lectura de respaldo se inventa.

### Tratamientos

Comparar `current`, `h90` y `subordinate` con tres perfiles locales fijos,
`silent` (503), `turn_off` y `turn_on`. Nueve combinaciones por tratamiento,
27 pasadas con el mismo checkout limpio. Hasta cuatro fixtures simultáneas.
El universo conserva 72 pares a 4, 8, 24, 40 y 96 tramas, 480 posiciones
de pedido, 240 de control y 120 WAV con dos pedidos. Contar también los WAV
sin publicación, sin crear un turno para ellos.

1. **Aislado actual**. Repetir la prueba anterior por recorte con el Brain
   de este checkout. Comparar por separado contra el histórico para detectar
   diferencias de versión. Esta referencia actual es la base del contraste.
2. **Sesión simple**. Un Brain, base temporal, casa y flujo de eventos por WAV
   con publicaciones. Comenzar como en la referencia, con luz y Cosmos apagados,
   brillo 255, azul y aire apagado. Ordenar por publicación nativa, sin ordenar
   por texto, destino o posición esperada. Mantener el ID por WAV y ordinal.
3. **Sesión con reentrega**. Tras observar cada turno, antes del siguiente,
   repetir una vez el mismo mensaje de audio simulado con el mismo ID, época,
   marcas de tiempo y contenido. Ofrecer el mismo guion de lectura y de cola
   por si Brain lo consulta indebidamente. Nunca cambiar el ID para simular
   una retransmisión. Un ID distinto, incluso con el mismo texto o efecto,
   representa otra publicación y se evalúa con la geometría original.

La casa usa la misma hora inicial que la referencia. Para el reloj de captura
virtual el WAV comienza al terminar la preparación. Usar milisegundos desde
ese origen, inicio `start/16`, fin `ceil(end/16)` y marca de invocación acotada
por `min(fin, inicio + 2000)` como en la simulación previa. Entregar al máximo
de los fines observados hasta ese ordinal, registrando empates y retrocesos.
Una reentrega no avanza el reloj. Es una convención reproducible, no el
instante real de publicación. La espera de TURN y fin de reproducción usa
tiempo monotónico real y termina antes del siguiente mensaje. El guion
entrega sólo una lectura por mensaje. No permitir que una segunda lectura
consuma el siguiente recorte. Mantener tipo 1 o 5 y `follow_up_of` vacío.
No inferir permiso de seguimiento ni fabricar audio hablado o contexto.

### Evaluación

- Registrar por entrega identidad y huella del paquete, tiempo, admisión o
  descarte explícito, lecturas solicitadas, consulta de cola, respuesta,
  reproducción, llamadas al modelo, POST ordenados, cambio de historial por
  identificador de solicitud y estado de la casa antes y después. Comprobar
  continuidad y reconciliar los acumulados al cerrar el WAV. Un silencio o
  un timeout por sí solos nunca demuestran deduplicación.
- Conservar los criterios de [Brain por recorte](PAIRED_BRAIN.md) sobre un
  solo contacto íntegro, evidencia, confirmaciones, efectos, consultas y
  controles. Para preguntas de estado y hora en sesión exigir el valor
  observado antes del turno y el reloj simulado, con reproducción completa.
  Informar si la respuesta cambia. Un estado que ya coincide con el deseado
  sin los POST exigidos no acredita ejecución. La geometría sólo compara
  publicaciones, sin atribuir contadores internos del detector no disponibles.
- Exigir por reentrega un incremento unitario del contador de duplicados y
  cero TURN, STT de comando, consulta de cola, respuesta, reproducción, llamada
  al modelo, POST, recibo o cambio de estado. Contar cualquier infracción por
  separado, incluidos los efectos sin recibo y los POST idempotentes. Ninguna
  retransmisión adicional suma un acierto. Excluir del crédito el turno con
  una reentrega anómala. Separar efectos repetidos en contactos distintos.
- Publicar denominadores y ganancias y pérdidas por posición, margen, perfil
  y método para pedidos, acciones, consultas, ambos pedidos y controles.
  Comparar histórico con aislado, aislado con simple y simple con reentrega.
  Comparar además las políticas con `current` en cada tratamiento. Señalar
  cambios de admisión, respuestas y planes, y efectos sobre controles,
  recortes parciales, mezclados, sin destino o sin evidencia de cierre.
- Rechazar evidencia incompleta, sustituida o incoherente. Conservar un
  resultado adverso comprobable como resultado, con alertas ante pérdida de
  aciertos, exposición nueva, efectos dudosos o fallos de deduplicación.
  Publicar todo junto o sólo un error acotado sin mensajes de excepción.

Las repeticiones comparten voces y textos. Los resultados son descriptivos.
El ensayo usa Brain real sobre UDS de prueba, STT y TTS simulados y HTTP
local contra dobles. No mide solapamiento real, interrupción de una respuesta,
latencia de servicio, seguimiento, reinicio, reentrega tras la ventana de
deduplicación ni comportamiento doméstico. No habilita despliegues ni acciones.

## Reproducir la matriz

El prerregistro es el commit `01d36603f775e42eec5822f2effc34996571c2a2`.
Ejecutar desde un checkout limpio que incluya la implementación. Se necesita
Cargo con las dependencias ya disponibles sin red. No requiere modelos ni GPU.
`PAIRED` contiene el informe, los tres archivos de decisiones, nueve de recibos y
`cases.jsonl` originales. `BANK` contiene el informe del generador, los WAV,
`manifest.jsonl` y `zones.jsonl`. Los tres directorios están fuera de Git y
separados entre sí. `OUT` debe ser nuevo.

```sh
umask 077
python tests-v2/voice_lab/session_brain.py "$OUT" \
  --paired "$PAIRED" 1ffc7ce5577f2b5b660e1672e4e828f5170dafe56fe00f02d8e5b68507feef5b \
  --bank "$BANK" 9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512
```

El ejecutor elimina las variables Nexa y HA heredadas. Usa el destino de
compilación del checkout y selecciona las pruebas ignoradas por nombre exacto
con `cargo test --locked --offline`. Los hijos de prueba agregados cambian
las huellas de los archivos Rust que los declaran. Para regenerar evidencias
históricas hay que usar sus commits originales. Este análisis usa directamente
los resultados fijados y conserva la procedencia histórica en
`protocol.historical`. No atribuye a Brain nuevo la corrida anterior.

Para comprobar por separado el contrato entre Python y Rust, sin insumos
externos y con datos mínimos de prueba, usar los comandos siguientes.

```sh
cargo test --locked --offline -j1 -p nexa-brain --test voice_lab -- session::tests
KZA_SESSION_RUST_TEST=1 python -m pytest -q -s tests-v2/voice_lab/test_session_rust.py
```

## Leer los resultados

En `run.json`, el código 0 y `state=complete` significan que terminó la
medición. El código 2 indica fallo. No inferir calidad del código de salida.
Sólo comparar informes con huellas y entradas verificadas. Cada perfil
tiene `overall` y `by_gap`. En cada uno se encuentran los bloques siguientes.

- `arms` separa `historical`, `isolated`, `single` y `repeat`. Dentro de cada
  método, `clips` usa el número de publicaciones originales. Una publicación
  con un efecto en ambas entregas cuenta una sola vez como exposición, con la
  suma de todos los POST. `deliveries` separa reentregas y anomalías,
  incluyendo `replay_posts`, `replay_effect` y `replay_violation`. El indicador
  `same_post_different_id` cuenta publicaciones que compartieron algún POST
  con otra publicación anterior del mismo WAV. No implica por sí solo un error.
- `comparisons` empareja por método, ID de WAV y orden. Separar
  `historical_to_isolated` de `isolated_to_single` y `single_to_repeat`.
  Los cambios de texto pronunciado y reproducción, veredicto o plan se comparan
  por huella de la **primera** entrega. Las reentregas tienen contadores propios.
  `alerts` indica riesgos para inspección y nunca decide una promoción.
- `cases.jsonl` conserva posiciones y auditoría por WAV y tratamiento, incluidos
  los ausentes. Los nueve archivos de recibos sin sufijo de tratamiento son
  la referencia aislada actual. Los 18 con `.single.` o `.repeat.` tienen una
  fila por WAV **con publicaciones** y un vector `deliveries` con cada mensaje.
  `turn=false` indica que no se recibió un veredicto y se observó un descarte
  mediante contador. La prueba no interpreta una espera agotada como veto.
- El SHA de cada archivo de decisiones identifica su contenido original completo.
  `wire_sha256` identifica el mensaje protobuf de prueba, reconstruido además en
  Python. Para mantener paridad con el ensayo aislado, se transportan ceros de
  igual longitud y se conserva el texto de Parakeet sin inyectar su latencia.
  Las huellas de PCM verifican el material sintético del decodificador anterior.
  El tiempo de espera de la prueba no mide ASR ni latencia de la casa.

Para probar el recorrido de 27 etapas en un banco mínimo de tonos con
antecedente simulado, usar el comando siguiente.

```sh
KZA_SESSION_GRID_TEST=1 python -m pytest -q -s tests-v2/voice_lab/test_session_brain.py -k short_matrix
```

En esa prueba los recortes de ejemplo se alargan a 33 tramas cuando no
hay sombra. Los originales de seis tramas a veces terminan antes de que se
abra la siguiente base temporal. Este contraste conserva la validación
de concurrencia observada del laboratorio anterior. Un lote con varios WAV
activos y pico de uno se invalida. La matriz de 360 WAV usa exclusivamente
los recortes congelados.

## Precisiones de la revisión posterior

- `max_in_flight` es el máximo global acumulado de decisiones simultáneas de
  esa pasada hasta escribir la fila del WAV. Se toma entre la entrega y el
  veredicto o descarte, excluyendo la reproducción. Todas las entregas de
  la fila comparten el mismo valor. Compararlo entre ellas detecta cambios
  del archivo. No indica cuántos pedidos coincidieron dentro de una casa.
- Dos publicaciones que tocan una misma posición ya producen el estado
  `duplicate` y anulan el crédito. Para `multiple_effect_clips` se cuentan
  publicaciones distintas con efecto después de incorporar la evidencia de
  sus reentregas. Dos POST de un mismo ID no constituyen dos publicaciones.
- Un `completed` del simulador requiere los eventos de comienzo y fin, texto
  no vacío, una trama por parte sintetizada y la trama final. Esta relación
  pertenece al doble de prueba con una trama por parte.
- La grilla fijada termina en `tune-90-071-4`. Un vector común en las pruebas
  Rust y Python vincula ese límite y la codificación de prueba de
  `AudioUtterance`. Un cambio de grilla o de formato exige volver a verificar
  ambas fronteras.

## Revisión de la puntuación de sesión

La revisión posterior a `c90f63b7` distingue estos contadores en `deliveries`.
Sólo reevalúa sesiones con estado observado. Las decisiones y la referencia
aislada se mantienen.

- `duplicate_skip` sigue contando los incrementos de duplicados observados
  en reentregas. `clean_duplicate_skip` cuenta sólo los que además cumplieron
  todas las condiciones de silencio y ausencia de actividad. Un POST
  idempotente suma a `replay_effect` y `replay_violation` aunque haya descarte.
- `same_post_different_id` compara el conjunto de POST de ambas entregas de
  cada publicación con las anteriores del mismo WAV. Repetir en el mismo ID
  no suma otra publicación. Dos recortes que tocan el mismo cuerpo siguen
  anulando el crédito incluso si uno sólo tuvo efecto al reentregarse.
- `post_state_mismatch` señala publicaciones en las que un plan exacto de
  las seis acciones registradas dejó en alguna entrega un estado distinto
  del que produciría `House::apply`. Se comparan también el brillo, el color,
  Cosmos y el aire cuando debían permanecer iguales. Se conserva el recibo,
  se alerta por separado de `effect_wrong_plan` y se anula el acierto.
  Un estado ya aplicado puede conservarse con plan y confirmación completos.
- La consulta usa el estado observado justo antes del turno o la hora
  simulada. Exige que la casa no cambie y que el texto pasado al doble TTS
  sea la respuesta esperada, conservando signos numéricos y separador de hora.
  Se admite un punto final y la hora con o sin cero inicial.

### Recalcular los tres tratamientos comunes

Usar un checkout limpio con el evaluador nuevo. Desde la raíz, indicar en
`RUN` el directorio de una corrida completa de sesiones o de
[pares a 80 ms](PACED_BRAIN.md), en `RUN_SHA` la huella externa ya registrada
de su `run.json` y en `BANK` el banco original de pares. Este cálculo verifica
las huellas y lee los WAV sintéticos del banco para comprobar los recortes.
No repite inferencias ni invoca Cargo. Sólo imprime JSON agregado al terminar.
Los archivos de origen quedan intactos. El informe auxiliar incluye
`isolated`, `single` y `repeat` con los contrastes comunes de `paced_brain`.
Excluye el brazo histórico, WER y las métricas de reloj de captura.
Comparar con las mismas claves de la corrida original, sin atribuirle
el código del evaluador posterior.

```sh
PYTHONPATH=tests-v2/voice_lab python -B - "$RUN" "$RUN_SHA" "$BANK" <<'PY'
import json
import sys
from pathlib import Path
import experiment as exp
import paced_brain as paced
import paired_brain_io as proof
import session_brain as lab
import session_inputs as src
from bridge_proof_inputs import METHODS, check_pins

def rescore(out, sha, bank):
    pins = {out / "run.json": sha, bank / "run.json": src.BANK,
            bank / "manifest.jsonl": src.pairs.MANIFEST, bank / "zones.jsonl": src.pairs.ZONES}
    check_pins(pins)
    run = src.frozen.read_object(out / "run.json")
    p = run["protocol"]
    exp.require(run["schema"] in {lab.SCHEMA, "nexa-synthetic-paced-brain-v1"}
                and run["state"] == "complete" and run["scope"] == "synthetic_pairs_only"
                and run["production_authorized_by_report"] is False
                and p["mock_profiles"] == lab.prior.PROFILES and p["serial_per_wave"] is True
                and p["clock"] == "maximum_native_crop_end_ceil_ms"
                and p["treatments"] == list(paced.ARMS)
                and lab.fingerprint(p) == run["protocol_sha256"], "wrong_run")
    src_protocol = p["historical"]["protocol"] if run["schema"] == lab.SCHEMA else p
    files = {"cases.jsonl"}
    for k in METHODS:
        files.add(f"{k}.decisions.jsonl")
        files.update(f"{k}.{profile}{suffix}.receipts.jsonl"
                     for profile in lab.prior.PROFILES for suffix in ("", ".single", ".repeat"))
    exp.require(files == set(run["artifacts"]), "wrong_artifacts")
    src.frozen.merge_pins(pins, ((out / n, run["artifacts"][n]) for n in files))
    check_pins(pins)
    manifest, zones = src.grid(bank, pins)
    methods = {k: src.inputs(out / f"{k}.decisions.jsonl", k, src_protocol["methods"][k],
                             bank, manifest) for k in METHODS}
    profiles = {}
    for profile, suggestion in lab.prior.PROFILES.items():
        data = {}
        for arm in paced.ARMS:
            result = {}
            for k, (events, decisions) in methods.items():
                digest = pins[out / f"{k}.decisions.jsonl"]
                name = f"{k}.{profile}"
                if arm == "isolated":
                    path = out / f"{name}.receipts.jsonl"
                    result[k] = proof.receipts(path, decisions, digest, suggestion), {}
                else:
                    path = out / f"{name}.{arm}.receipts.jsonl"
                    result[k] = lab.receipts.load(path, decisions, digest, suggestion, k, arm)
                lab.measure.command_tail(events, decisions, result[k][0])
            data[arm] = list(lab.score.cases(zones, methods, result, profile))
        profiles[profile] = dict(overall=paced.report(data), by_gap={
            str(g): paced.report({a: [r for r in rows if r["gap_frames"] == g]
                                  for a, rows in data.items()}) for g in lab.bank.GAPS})
    check_pins(pins)
    return dict(scope="synthetic_pairs_rescore_only", original_schema=run["schema"],
                original_run_sha256=sha, original_git=run["source"]["git"],
                score_git=exp.source()["git"], production_authorized_by_report=False,
                profiles=profiles)

try:
    print(json.dumps(rescore(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])), allow_nan=False))
except Exception:
    raise SystemExit("No se pudo verificar la evidencia.") from None
PY
```
