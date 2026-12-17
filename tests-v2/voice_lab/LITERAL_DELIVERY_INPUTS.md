# WN13-I · Publicaciones sintéticas de BA15 para lectura literal

Protocolo propuesto el 17 de diciembre de 2026. Reutiliza las publicaciones
de [GR5](GRANITE_CTC.md) en [BA15](ADDRESSED_READS.md) mediante el catálogo
de [WLA3](WHISPER_LATERAL.md). No infiere texto ni intención. Este banco
ya se estudió y carece de valor como reserva independiente. El índice
no autoriza acciones ni acepta grabaciones de la casa.

## Condiciones de entrada

El productor histórico reconstruye su banco con `granite_inputs.inventory`
y autentica el catálogo con las operaciones `catalog` y `catalog-check`
de WLA3. El lector de WN13 consume el catálogo resultante y las dos
réplicas originales, sin abrir el entorno de inferencia de ese productor,
sus lecturas, sus modelos ni los bancos de entrenamiento de WLA3.

- `wla3-ba15.json` debe coincidir exactamente con el SHA-256
  `9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb`.
  El catálogo fija la onda, los dos límites absolutos y el digest de
  las muestras en la primera aparición del intervalo en GR5.
- `ba15-bank-a` y `ba15-bank-b` contienen el mismo manifiesto
  `44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf`.
  Se verifican las 1.152 ondas y los 143.349 cuadros de cada réplica,
  incluso donde no se publicó nada. El lector conserva sólo los 521
  intervalos únicos publicados, 22.158 cuadros contando cada intervalo
  completo, incluso si dos comparten muestras.
- Cada muestra procede de S16LE mono a 16 kHz dividido por 32.768.
  No se aplica relleno, recorte adicional, VAD, normalización ni filtro.
  Dos intervalos que se solapan reutilizan en memoria los mismos bytes
  inmutables. Se conserva el orden original de GR5 aunque no coincida
  con el orden temporal de los inicios.

## Ejecución

Desde `tests-v2/voice_lab` del checkout de WN13, sin anteponer módulos
de otro checkout en `PYTHONPATH`, usar la ruta absoluta privada 0700
de laboratorio fuera de Git. El único archivo creado es
`$L/wn13-inputs.json`, privado 0600 y sin sobrescritura.

```bash
export PYTHONDONTWRITEBYTECODE=1
python -m literal_delivery_inputs "$L"
python -m literal_delivery_inputs "$L" --verify "$INDEX_SHA"
```

El primer comando imprime el SHA-256 del índice. Guardarlo por separado
como `INDEX_SHA` antes de la segunda llamada. La verificación reconstruye
el índice completo y exige igualdad byte a byte. Las fuentes se vinculan
por huella de módulo y protocolo. Puede cambiar el commit del ejecutor
si esos archivos son idénticos. Queda a cargo del productor comprobar
los recibos BA15 originales en su checkout de adquisición.

## Comparación entre procesos

`verified(root, pin)` devuelve únicamente dos listas en el mismo orden,
con las claves SHA-256 del PCM F32LE y las vistas NumPy unidimensionales
de sólo lectura. El índice guarda en `manifest.rows` los pares ordenados
de clave y cantidad de muestras, y en `manifest.keys_sha256` y
`manifest.rows_sha256` las huellas de ambas proyecciones en la codificación
canónica de `hybrid_run.encode`. Sólo el proceso que reconstruye los
casos consulta los manifiestos de etiquetas. El consumidor recibe por
esta API las claves y las señales, sin referencias textuales.

Contrastar por separado con el productor original y, cuando corresponda,
con WLA3. En el proceso que ya autenticó `bank = gr.inventory(root)`,
el contrato de paridad de la proyección es el siguiente.

```python
from hybrid_run import encode, sha

rows = [[k, len(x)] for k, x in zip(bank.keys, bank.pcm, strict=True)]
assert all(sha(x) == k for k, x in zip(bank.keys, bank.pcm, strict=True))
assert len(rows) == len(set(bank.keys)) == 521
assert sum(n for _, n in rows) == 22158 * 1280
assert encode(rows) == encode(index["manifest"]["rows"])
assert sha(encode(rows)) == index["manifest"]["rows_sha256"]
assert sha(encode(bank.keys)) == index["manifest"]["keys_sha256"]
```

La comprobación requiere que `index` venga del archivo validado con
su sello externo. La igualdad de las entregas no mide detección,
acciones, aciertos de transcripción ni cobertura de las ondas omitidas.
