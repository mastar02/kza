# WN15-Q · Comparación de las dos pasadas sintéticas

Análisis de [WN15](LITERAL_COMPLEMENT.md) según la propuesta congelada en
`9e20afe72c5c1b66d1df73ef7ea44fab807341a5`. Sólo contrasta primeras
publicaciones ya medidas. Conserva la regla principal `anchored` y sus
vetos. No ejecuta modelos, no mide actuaciones y no concede permisos.

## Reproducción local

Usar dos procesos, el mismo Git limpio de WN15-Q y la raíz absoluta
privada `L` de las evidencias, fuera de Git y con modo 0700. Cada variable
de ruta de Python apunta a un directorio `tests-v2/voice_lab`. Conservar
las dependencias locales del experimento correspondiente.

Para BA15 mantener en `HIST` el entorno de [WN13-A](LITERAL_DELIVERY_COMPARE.md)
en el orden original, con el productor BA15 `a70ef0db`, WLA3 `851ce79a` y
WN13-A `80e82b51`. Añadir el laboratorio actual al final. WN15-A vuelve
a verificar el informe WN13-A y sus dos lecturas contra los sellos
congelados y coteja los recuentos de Turbo y WN10.

```bash
S_BA=$(PYTHONPATH="$HIST:$LAB" python -BsuP -m literal_complement_compare "$L" --ba15)
PYTHONPATH="$HIST:$LAB" python -BsuP -m literal_complement_compare "$L" --ba15 --verify "$S_BA"
```

Para FJ1 usar únicamente el laboratorio actual. Repetir `--block nombre=pin`
con la agenda original de LP5 en orden. `BLOCKS` es el array de argumentos
completo, con dos lotes de variantes, luego uno de referencias y finalmente
trece de controles. `P1` y `P2` son los sellos de las réplicas del lector
WN15-R, en ese orden. WN15-F autentica los cuatro recorridos de cada lote
antes y después del cálculo. La comparación usa sólo `af` y `ar`.

```bash
S_FJ=$(PYTHONPATH="$LAB" python -BsuP -m literal_complement_compare "$L" "${BLOCKS[@]}" --reviews "$P1" "$P2")
PYTHONPATH="$LAB" python -BsuP -m literal_complement_compare "$L" "${BLOCKS[@]}" --reviews "$P1" "$P2" --verify "$S_FJ"
```

Comprobar el código de salida de cada proceso. El primer comando publica
una sola vez `wn15-ba15.json` o `wn15-fj1-N.json` en modo 0600 e imprime
el SHA-256 de sus bytes canónicos. Con `--verify` se exige el archivo ya
sellado y se reconstruyen todos sus bytes sin reemplazarlo. Para FJ1,
dos, tres o dieciséis lotes dan N de 142, 222 o 1204. Los dos paquetes
parciales siempre llevan el veto `partial_inventory`.

## Lectura y descartes

`passes` conserva cada sentido y cada brazo por separado. BA15 tiene
`current`, `observe` y `veto`. FJ1 tiene `solo`. El índice de cada onda
es su posición original, incluso si faltan cohortes. Las huellas reúnen,
en ese orden, la observación (estado, aviso, duración, huella del recorte
y primera lectura), el voto asociado por posición del catálogo y las
decisiones de todas las reglas. Incluyen las ausencias. El informe guarda
sólo los resúmenes y las huellas de las series, sin texto ni PCM.

`comparisons[brazo].same` indica igualdad de `observations`, `votes`,
`decisions` y `score`. Una diferencia añade el veto correspondiente con
sufijo `_order`, incluso si los recuentos coinciden. Una huella distinta
no localiza ni cuantifica por sí sola las ondas que cambiaron. En FJ1,
`changed_slots` cuenta diferencias en todo el catálogo compartido de
recortes y activa `slot_order` si hubo alguna. Cada sentido mantiene en
`timings` los costes verificados del lector, incluida preparación en el
primer voto, distribución en caliente, presupuestos y proceso. Esos costes
excluyen extracción y verificación y no se comparan como decisiones.

Cada informe conserva la unión de vetos de ambos sentidos y todos sus
brazos en `blockers` y la expresa en `discard`. No se promedian ganancias
ni riesgos. Para el balance global se pasan ambos diccionarios ya
verificados a `literal_complement_compare.discard(ba15, fj1)`. La función
devuelve verdadero ante un veto, un banco ausente, un paquete parcial o
revisiones diferentes. Un sello sólo acredita reproducibilidad. Ni una
comparación aislada ni la conjunta habilitan uso doméstico.
