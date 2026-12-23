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
El plan enumera las huellas de un subconjunto de módulos. El commit identifica
el resto del árbol, incluidas las dependencias transitivas de los lectores.
El enrutador sigue sujeto a la huella original.

Solo se adaptan las recetas VD54-E reconocidas en el hilo lector. En
`audio.load` el panel BA1 se lee fuera del contexto. En `_load` el contexto
abarca la llamada completa a `inputs.load` de WLA6, que también consulta BA1.
Se sale de ese contexto antes de iniciar la lectura de audio.

## Ejecución local

Usar un árbol limpio de desarrollo, el laboratorio privado fuera de Git
y las dependencias locales del banco original. Trabajar sin red y con
`CUDA_VISIBLE_DEVICES` vacío. La prueba no abre servicios de voz ni HA.
Las entradas originales deben seguir íntegras bajo `$LAB`, incluida la
carpeta `wla7-guard1`. No moverla para permitir otra escritura.

Si se purgó el ejecutable, compilarlo como `yo` desde las fuentes históricas
en un directorio temporal privado fuera del checkout. Ejecutar los bloques
en Bash desde la raíz del checkout. Definir `LAB` con la ruta absoluta del
laboratorio local. En la reconstrucción que produjo el binario original
se usó `rustc 1.100.0` para `x86_64-unknown-linux-gnu`, commit
`0ef1bc386059596dada8fb65b50425aab2ea637a` con LLVM 23.1.5. Registrar
`rustc -vV` dentro del directorio de compilación, ya que el canal histórico
`stable` puede cambiar. La comprobación por huella sigue siendo obligatoria.

```sh
set -euo pipefail
umask 077
test "$(id -un)" = yo
test -n "${LAB:-}"
test "$(realpath -e "$LAB")" = "$LAB"
test "$(stat -c '%U %a' "$LAB")" = 'yo 700'
test -z "$(git status --porcelain -uall)"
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
    rustc -vV
    export CARGO_TARGET_DIR="$build/target"
    cargo test --release --locked --offline -p nexa-brain --test transfer_router
    cargo test --release --locked --offline -p nexa-brain --test transfer_router \
        --no-run --message-format=json >build.jsonl
)
compiled="$("$LAB/lab/bin/python" -I -B - "$build/build.jsonl" <<'PY'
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
test "$(realpath -e "$(dirname "$binary")")" = "$(dirname "$binary")"
if [ ! -e "$binary" ] && [ ! -L "$binary" ]; then
    (set -C && cat "$compiled" >"$binary")
    chmod 700 "$binary"
fi
test -f "$binary"
test ! -L "$binary"
printf '%s  %s\n' "$pin" "$binary" | sha256sum --check -
```

La ejecución de referencia usó CPython 3.13.18, NumPy 2.5.5, tokenizers
0.23.3 y transformers 5.24.1. El paquete de tokenización local se busca
al final de la ruta de módulos, después del entorno del laboratorio.
Mantener este orden para que las dependencias de VD54 y WLA6 se resuelvan
igual en las dos lecturas.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NUMEXPR_NUM_THREADS=1
head="$(git rev-parse HEAD)"
wla7() {
    "$LAB/lab/bin/python" -BsP - "$LAB" "$binary" "$pin" "$@" <<'PY'
import os
import sys
from pathlib import Path

sys.path[:0] = [str(Path.cwd() / name)
                for name in ("tests-v2/voice_lab", "workers/nexa-ml/src")]
vendor = Path(sys.argv[1]) / "ks1-cpu/lib/python3.13/site-packages"
assert vendor.is_dir() and vendor.resolve() == vendor
assert vendor.stat().st_uid == os.getuid()
sys.path.append(str(vendor))
import whisper_guard_run
sys.exit(whisper_guard_run.main(sys.argv[1:]))
PY
}
seal="$(wla7 --compare)"
[[ "$seal" =~ ^[a-f0-9]{64}$ ]]
printf 'commit=%s seal=%s\n' "$head" "$seal"
test "$(git rev-parse HEAD)" = "$head"
verified="$(wla7 --compare --verify "$seal")"
test "$verified" = "$seal"
test "$(git rev-parse HEAD)" = "$head"
printf 'verified=%s\n' "$verified"
```

Anotar el commit, el sello recibido en la primera ejecución y la salida de
verificación en el registro de trabajo fuera de Git. El primer comando
crea exclusivamente `wla7-guard1-<commit>`. Si ya existe, usar el sello del
registro independiente para la segunda ejecución. No derivarlo del archivo
que se quiere validar. El índice original se comprueba otra vez antes de
publicar la copia. Sin `--compare` se conserva el protocolo original.

Si se usó el directorio temporal del primer bloque, una vez verificados
ambos sellos y conservado el ejecutable, liberar la caché de compilación
desde esa carpeta con `cargo clean --offline --target-dir "$build/target"`.
Comprobar que sigue siendo el directorio privado creado para esta prueba.

Una comparación satisfactoria acredita la reproducción histórica sobre
material sintético conocido. Un binario nuevo exige un ensayo distinto.
Este banco no autoriza una release ni permite inferir tasas de acierto en
las salas reales.
