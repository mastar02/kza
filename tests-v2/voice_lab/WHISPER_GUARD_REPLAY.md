# WLA7 · Verificación del banco histórico desde un checkout posterior

## Qué verifica

El índice original se generó desde `008e847f140d966395e6c57721fe997807d05b61`.
Su sello es `ccbbd9aa2a6d43be3674615a8a3671659e26c2a6adf1f740d7e372ea97c05987`.
El modo `--compare` reabre ambos paneles sintéticos y exige igualdad de las
entradas reconstruidas, el número de rutas, la huella de todas las decisiones
tipadas y cada byte del informe. Incluye la segunda lectura de los materiales
y el recorrido en orden inverso. Conserva las identidades de ambos checkouts.

La única variación admisible en el plan es el commit, los dos archivos de
lectura `whisper_guard_run.py` y `whisper_guard_audio.py`, y las combinaciones
registradas del soporte de pruebas de Brain y el ejecutable de laboratorio
de audiod. El banco histórico conserva el par de fuentes WIRE y FROZEN.
La adaptación de VD54-E queda limitada al hilo que lee cada panel. Ambos
lectores entran por separado. El panel BA1 se lee fuera de ese contexto.
El enrutador sigue sujeto a la huella original.

## Ejecución local

Usar un árbol limpio de desarrollo, el laboratorio privado fuera de Git
y las dependencias locales del banco original. Trabajar sin red y con
`CUDA_VISIBLE_DEVICES` vacío. La prueba no abre servicios de voz ni HA.
Las entradas originales deben seguir íntegras bajo `$LAB`, incluida la
carpeta `wla7-guard1`. No moverla para permitir otra escritura.

Si se purgó el ejecutable, compilarlo como `yo` desde las fuentes históricas
en un directorio temporal privado fuera del checkout. El siguiente ejemplo
usa la misma herramienta de compilación que WT79 y las dependencias locales.
Una compilación distinta debe fallar antes de cargar el banco.

```sh
set -eu
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
export PYTHONDONTWRITEBYTECODE=1
source_sha=008e847f140d966395e6c57721fe997807d05b61
pin=a30aef4744ff36175dd55dfb29cc9e9a7864e5d4d5fefab83aa1d62208c71453
build="$(mktemp -d "$LAB/wla7-build.XXXXXXXX")"
git archive --format=tar "$source_sha" -- crates config Cargo.lock Cargo.toml \
    rust-toolchain.toml clippy.toml >"$build/archive.tar"
tar -xf "$build/archive.tar" -C "$build"
(
    cd "$build"
    export CARGO_TARGET_DIR="$build/target"
    cargo test --release --locked --offline -p nexa-brain --test transfer_router
    cargo test --release --locked --offline -p nexa-brain --test transfer_router \
        --no-run --message-format=json >build.jsonl
)
compiled="$(python -I -B - "$build/build.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    artifacts = [json.loads(line) for line in stream]
[path] = [r["executable"] for r in artifacts
          if r.get("executable") and r["target"]["kind"] == ["test"]
          and r["target"]["name"] == "transfer_router"]
print(path)
PY
)"
printf '%s  %s\n' "$pin" "$compiled" | sha256sum --check -
binary="$(pwd -P)/target/release/deps/transfer_router-a30aef4744ff3617"
mkdir -p "$(dirname "$binary")"
if [ ! -e "$binary" ] && [ ! -L "$binary" ]; then
    (set -C && cat "$compiled" >"$binary")
    chmod 700 "$binary"
fi
printf '%s  %s\n' "$pin" "$binary" | sha256sum --check -
```

La ruta a Python debe resolver las dependencias exactas de VD54 y WLA6.
En la sesión de diciembre se usó el entorno del laboratorio con el paquete
local del tokenizador al final de la ruta de módulos. Las versiones de
Python y NumPy forman parte de la receta. No cambiar el orden de resolución
de las dependencias después de comprobar los datos de origen.

```sh
cd tests-v2/voice_lab
seal="$(python -B whisper_guard_run.py "$LAB" "$binary" "$pin" --compare)"
test "$seal" = "$(python -B whisper_guard_run.py "$LAB" "$binary" "$pin" \
    --compare --verify "$seal")"
```

El primer comando crea exclusivamente `wla7-guard1-<commit>`. Si ya existe,
usar `--compare --verify` con el sello registrado. Se vuelve a verificar
el índice original antes de publicar la copia. La ejecución sin
`--compare` conserva el protocolo original.

Una comparación satisfactoria acredita la reproducción histórica sobre
material sintético conocido. Un binario nuevo exige un ensayo distinto.
Este banco no autoriza una release ni permite inferir tasas de acierto en
las salas reales.
