# PR6 · ¿Qué descarta la exigencia de potencia absoluta?

Estado propuesto. Ensayo sintético de laboratorio sobre la base
`32a493e7a2ad3f880cbf3d87c9b0ef98687a3fe8`. Protocolo anterior a escribir y
medir los dos brazos. Sin promoción, permisos, ASR ni ejecución de acciones.

## Pregunta y única variación

En PR5-B ya observamos que PR4 impide 56 asignaciones claras erróneas de
`all_pr3`, conserva 108 aciertos dirigidos con perfil `clear` y pierde los 108
de `gain`. Con ganancias desiguales el RMS absoluto favorece a una fuente
lejana aunque la señal próxima sea más fuerte respecto de su fondo. Se
cuantificará cuánto explica el requisito absoluto. Los datos son exploratorios
y las 4 presentaciones de una escena son dependientes.

* R aplica el veto PR4 ordinario. El mismo triple local de voz debe superar
  tanto el máximo rival de RMS sostenido como el de RMS relativo al piso.
* D omite exclusivamente la comparación de RMS absoluto en ese veto. Se
  mantienen tres cuadros consecutivos, VAD ≥ 0,5 por cuadro, nivel relativo
  RMS/(1,8 × piso) ≥ 1 y, si hay voz rival, ventaja relativa ≥ √2 según
  `Group::clear_lead`. Se conservan la selección temporal de PR4, los máximos,
  los límites para datos desconocidos y las comprobaciones de cuatro salas.
  Sin voz propia nunca se acepta. Con evidencia incompleta se veta en ambos.
* La elección previa permanece igual. Un origen ya ambiguo no adquiere sala
  por esta comparación. Una secundaria que supera el veto aún debe pasar
  la elección PR3. La alternativa requiere construcción explícita en
  `voice-lab` y prueba ignorada. PR4 normal y el servicio quedan fuera.

## Evidencia fijada y ejecución pareada

Bajo una raíz externa, se exige la caché nativa PR5-A `rc40pr5a2` con
`run.json` SHA-256
`63c79ced790cf5bc413aad53b0b1c811294c142a737d153f64e6d600c0adc0cc` y la
referencia histórica PR5-B `rc40pr5b1` con
`6476805583bfdf99c0744cf138db1028117c2a977813f70cf47066313ff4bb36`.
Se verifican el inventario y las huellas del productor, enlaces, trazas,
lecturas históricas y sus parejas. La procedencia del consumidor histórico
se toma de su informe sellado. La nueva ejecución fija su propia revisión.

Cada una de las 288 escenas se rota 0 y 3 salas y se entrega en ambos
órdenes de PR5-B. Cuatro `RoomPipeline`, tempo en las cuatro salas, mismo
PCM, VAD y puntuaciones medidas por PR5-A. Dos recorridos por transformación,
R luego D en orden directo y D luego R en inverso. Son 1152 pares y 2304
cronologías. El verificador sintético de PR5-B acepta toda consulta para
observar la exposición potencial. Se mantienen las barreras, el orden de
publicación y la contabilidad de aperturas, vetos y pendientes de PR5-B.

En las consultas efectivas al veto se calculan R y D juntos sobre los mismos
datos, con disponibilidad, sala, vía primaria o secundaria y huella de los
triples propios y los dos máximos rivales. Sólo el brazo seleccionado responde.
Se distinguen oportunidades (R veta y D deja seguir), diferencias de consulta
y publicaciones observadas. Ningún booleano se extrapola a una publicación.
Para atribuir una recuperación se exige evidencia idéntica del cambio de veto
en la vía y sala correctas, sin divergencia de aperturas o verificación,
resultado de R reproducible respecto de PR5-B y publicación comprobada en D.
Una secundaria recuperada exige además descarte previo y mismo intervalo
verificado. Las trayectorias incompatibles quedan identificadas.

## Criterios antes de observar PR6

Se aplica la definición de acierto de PR5-B. Sólo un pedido dirigido, íntegro,
sin corte, sin pendientes y publicado una única vez con sala correcta y clara
es acierto. Se cuentan pérdidas y ganancias por pareja, exposición de controles,
cambios de sala y orden, publicaciones, cortes, pendientes y duplicados. Se
desglosa por perfil, rol de control, rotación y sala. Se distinguen los aciertos
históricos de PR3 perdidos en PR4 que se recuperan en D y los errores claros
suprimidos por PR4 que reaparecen. Un empate carece de destino correcto.

Errores de integridad invalidan el ensayo. Bloquean la hipótesis como posible
mejora las diferencias con la referencia reproducida, cambios sin atribución,
pérdidas incluso de origen único, pendientes, duplicación, sala clara equivocada
o nueva en empate, publicación nueva parcial, exposición adicional en controles,
alteración de los intervalos primarios, nuevos cambios de sala clara al invertir
el orden o ausencia de recuperaciones demostradas. Aun una recuperación íntegra
se señala como ampliación de exposición si eleva claridad, unicidad o alcance
de una secundaria. Se mantienen separados esos riesgos y el efecto acústico.
Este ensayo no acredita seguridad ni habilita el uso de D fuera de laboratorio.

## Reproducción local sin inferencia

Ejecutar en un checkout limpio como cuenta de desarrollo. Se requiere el
mismo banco sintético de ajuste y los activos sellados de PR5-A. No se
inicializan los modelos. El directorio de salida debe ser nuevo, directo
bajo la raíz externa y de nombre `rc<dígitos>pr6<etiqueta>`.

```bash
set -eu
OUT="$L/rc40pr6r1"
SHA=$(python -B tests-v2/voice_lab/array_contrast.py "$L" "$OUT")
printf '%s\n' "$SHA"
python -B tests-v2/voice_lab/array_contrast.py "$L" "$OUT" --verify "$SHA"
```

Se comprueban otra vez ambas entradas antes de sellar el resultado por
huella. `--verify` reproduce el análisis y valida el inventario completo
sin ejecutar Rust. `observed.jsonl` conserva los dos brazos con los testigos
de veto. Una entrada vacía en `input` significa evidencia no disponible y
veto doble. En las demás, la huella cubre los pares RMS absoluto y relativo
de los triples locales en orden y finalmente los dos máximos rivales, en
f32 little-endian. Sólo estas ejecuciones registran las consultas.
`paired.jsonl` enlaza los resultados con cada ID, perfil, orden y rotación.

En `run.json`, leer `summary.groups.gain_directed.delta` y comparar con
`clear_directed`. `pr4_lost` cuenta aciertos históricos perdidos,
`pr4_recovered` los que pasan en D y `pr4_explained` exige además el
testigo causal conservador. `pr3_restored_exact` exige asimismo que la
publicación completa de PR3 coincida. Se compara el multiconjunto de
consultas al verificador constante y al veto de sala. Las publicaciones sí
se comparan en orden. En una secundaria se exige un único canal de origen
del intervalo y un descarte observado en la etapa de publicación. Un cambio
sin ganancia acreditada se reporta en `unattributed_change` aunque sea una
regresión. `summary.blockers` identifica límites de la hipótesis,
`summary.widened` la ampliación de alcance y `summary.rollout_blockers`
impide interpretar cualquiera de los resultados como apto para producción.
