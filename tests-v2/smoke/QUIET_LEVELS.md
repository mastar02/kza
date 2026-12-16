# QD1 · Niveles de entrada y aperturas sin habla

Propuesto el 16 de diciembre de 2026. Sonda pasiva de diez minutos para
contrastar por sala la distribución de RMS con el incremento de aperturas
de bajo nivel que terminaron sin habla en [PC2](../voice_lab/PRIVATE_STARTS.md).
Solo procede dentro de KZA con la revisión privada vigente y sin visitas.
Respeta la pausa. No habilita permisos, grabación, reproducción ni acciones.

## Ejecución aislada

La prueba de desarrollo usa únicamente un doble del canal UDS y un reloj
sintético. Ejecutarla desde la raíz de KZA en el entorno local de desarrollo.

```sh
python -IB -m pytest -q -p no:cacheprovider tests-v2/smoke/test_quiet_levels.py
ruff check deploy/nexa/quiet_levels.py tests-v2/smoke/test_quiet_levels.py
```

La sonda queda fuera del paquete de release. En la cuenta de ejecución
`nexa`, si ambas fuentes validadas se encuentran juntas en un directorio
aislado, el comando es `/opt/nexa/ml-venv/bin/python -IB quiet_levels.py --pc2-10min`.
También se puede enviar solo el código por la entrada estándar del alias
operativo de KZA. Esta variante comprueba las dos huellas localmente y
ejecuta la misma sonda sin instalar archivos. Usar una terminal privada
sin redirigir la salida a disco ni incorporar el resultado a registros.

```bash
set -o pipefail
python3 -IB - <<'PY' | ssh -T -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=30 nexa '/opt/nexa/ml-venv/bin/python -IB - --pc2-10min 2>/dev/null'
from hashlib import sha256
from pathlib import Path

def source(file, expected):
    data = (Path("deploy/nexa") / file).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise SystemExit(1)
    return data

watch = source("watch_audio.py", "82a15c6c5bc6c4ecd5714623b77b1294b06ef702da61854bd5a43af8aca96cd5")
probe = source("quiet_levels.py", "a857cbe851f81de4ebdd1e2003a14ed5901d837a504d144f4c497feeaac8992f")
print("import sys, types")
print("helper = types.ModuleType('watch_audio')")
print(f"exec(compile({watch!r}, 'watch_audio.py', 'exec'), helper.__dict__)")
print("sys.modules['watch_audio'] = helper")
print(f"exec(compile({probe!r}, '<stdin>', 'exec'))")
PY
```

El único RPC es `AudioService/GetMicrophones` con la cabecera
`x-nexa-probe-coverage: pc2` por `/run/user/<uid>/nexa/audio.sock`.
La sonda no abre conexiones de red. En caso de éxito devuelve código 0
y una sola línea JSON al final. El código 2 indica argumentos inválidos.
El código 1 descarta la corrida sin imprimir resultados ni detalles de
errores. Una salida vacía o un fallo de transporte invalida la medición.

## Ventana y privacidad

- Una respuesta inicial fija los contadores. Siguen 600 lecturas a un
  segundo de cadencia monotónica. El RMS y la cobertura PC2 de las cuatro
  salas deben venir en el mismo mensaje en las 601 consultas. Sin repetir
  solicitudes, completar huecos ni combinar corridas.
- Rechazar ante pérdida del permiso observable, caída o cambio del número
  de suscriptores, error de transporte, sala ausente o repetida, estado
  distinto de recepción, envejecimiento, reloj incoherente, recuperación,
  cuenta regresiva, saturación o bloque inválido. Se exige un cuadro nuevo
  por sala y hasta 32 de avance por paso. Cada llamada tiene 750 ms de
  plazo. Un retraso de inicio de 500 ms o completar fuera del segundo
  asignado también invalida la ventana.
- El servidor comprueba usuario del socket, permiso, época y generación.
  Al perder continuidad, la nueva medición requiere 32 cuadros de
  precalentamiento y 750 válidos antes del primer bloque. El medidor vence
  a las seis horas en reloj monotónico o de pared. Se rechaza incluso el
  límite teórico de 270 000 cuadros de 80 ms y toda corrida sin progreso.
  La ganancia de bloques respecto de la captura admite un bloque parcial
  inicial y hasta un paso adicional por la lectura bajo cerrojos separados.
- PC2 no expone un identificador de sesión. Los controles detectan cortes
  y reinicios visibles. Un cambio completamente invisible entre muestras
  con contadores y tiempos indistinguibles no se puede excluir. Tampoco
  hay atomicidad entre la comprobación del permiso y la entrega del
  agregado. Una garantía más amplia requeriría validación en el servidor.
- Se conservan en memoria histogramas acotados, referencias de inicio y
  las cuentas y el reloj necesarios para comprobar continuidad. No se
  retienen series, horas por muestra, identificadores de equipos, texto,
  audio ni historiales. El resultado se agrupa solo por escritorio, cocina,
  living y hall.

## Interpretación

Cada sala devuelve `n` igual a 600. Se mide el último cuadro de 80 ms
que comunica el micrófono. Las amplitudes se expresan en unidades S16
como RMS × 32768. `zeros` cuenta ceros digitales exactos, incluidos los
que proto3 omite. `ge_131` y `ge_512` se evalúan antes del redondeo.
`p10`, `p50`, `p90`, `p95` y `p99` usan rango superior, con el nivel más
próximo y empate hacia arriba entre 0 y 32768.

`delta_quiet_no_speech` es la diferencia entre contadores publicados.
`delta_measured_frames` da el denominador de cuadros observados por PC2
en bloques de 750. Los bloques pueden atravesar ambos extremos del
intervalo. Una apertura anterior puede cerrar dentro de la ventana. El
muestreo escaso de RMS cubre también cuadros con voz o reproducción. El
criterio PC2 exige quince cuadros seguidos con RMS ≤ 0,004, equivalente a
131,072 unidades, VAD bajo y condiciones de disponibilidad adicionales.
La comparación es descriptiva por sala. No permite atribuir un RMS a una
apertura individual, diagnosticar el micrófono ni autorizar ajustes.
