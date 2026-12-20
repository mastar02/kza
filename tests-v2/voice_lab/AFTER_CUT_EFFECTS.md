# HF31-G · Segundo turno con el doble de Brain

Comparación condicional de BA15 después del primer veto por recorte. A y B
son las capturas de [HF31-D](AFTER_CUT.md). Usar el mismo binario de Brain
con HF31-E2 en las cuatro ejecuciones. Registrar por separado su revisión y
el orden A1, B1, B2, A2. El JSONL no acredita la identidad del ejecutable ni
el orden temporal. El contrato de referencia está en `223652ef`.

## Ejecución

Usar el SHA-256 de `index.json` registrado al verificar HF31-F, en hexadecimal
minúsculo. Directorios absolutos privados 0700 y archivos 0600 fuera de Git.
La carpeta de entrada contiene sólo el índice, `a.jsonl` y `b.jsonl`. La de
salida de Brain debe contener `a1.jsonl`, `b1.jsonl`, `b2.jsonl` y `a2.jsonl`.
Cada fila requiere `nexa-hf31e-v2`. Ejecutar por separado para `cut-pilot`
y `cut`, con los directorios y el pin correspondientes.

```sh
python3 -B tests-v2/voice_lab/after_cut_effects.py "$L" \
  --inputs "$L/hf31f-full1" --pin "$PIN" --outputs "$L/rc54hf31e2"
```

El comparador verifica el banco `ba15-bank-a`, la caché de `rc51ba15n1`, los
pines de las entradas y cada recorte. El índice sellado de HF31-F acredita la
asociación con las dos lecturas congeladas. No se vuelve a ejecutar ASR. Cada
par de réplicas debe coincidir byte por byte y conservar las filas en orden.
Se emite un JSON por stdout. Los errores de integridad terminan con código 2
sin informe. `results_sha256` cubre el objeto con `groups`, `trials` y
`unresolved` en la codificación canónica de `hybrid_run.encode`.

## Interpretación

- El piloto selecciona 24 de las 1.152 ondas. `not_run` cuenta las demás.
  Entre las observadas, `tested` exige una primera publicación con lecturas
  vinculadas. `untested` incluye las primeras publicaciones sin vínculo.
  `unresolved` identifica los recortes sin resolver, incluso los posteriores
  de la misma onda. HF31-F sólo da totales por brazo para `not_a_wake` y
  `no_publication`. Un turno ausente, un `skip` o un fallo sin veredicto
  quedan fuera de los rechazos.
- `trials` conserva índice desde cero, identificador y ordinal. `parent_only`
  indica que sólo cambió el vínculo de la orden con el primer turno.
  `changed_fields` excluye la identidad de entrada. `regressions` sólo compara
  dos ensayos. `only_b` señala exposición nueva. `new_independent` indica un
  primer recorte ensayado sin padre en B y sin equivalente ensayado sin padre
  en A. Un caso sin ensayo en A carece de resultado contrafactual.
- `off_literal` comprende el guion 0 y `local_off` los guiones 0–3. Para la luz
  local se espera el recibo del grupo y el POST a `light.fixture`. Para la sala
  se exige el recibo de `nexa_room.escritorio` y el orden lámpara y Cosmos al
  encender, inverso al apagar. `exact_posts` comprueba también los parámetros.
  `correct_action` exige recibo, efectos ordenados y estado final concordantes.
  El doble empieza con luz encendida y Cosmos apagado. Sólo confirma estados
  binarios. `wrong_action` incluye planes parciales, envíos ajenos y cambios
  inesperados. Los controles, la hora y las consultas de estado no piden acciones.
- Las llamadas de modelo, las lecturas faltantes, las respuestas de voz y la
  reproducción se cuentan por separado. Los códigos desconocidos se agrupan
  como `other`. Este ensayo sintético no acredita respuestas correctas a
  consultas, acciones físicas, permisos ni autorización para producción.
