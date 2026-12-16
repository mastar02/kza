# EA2-PG · Proyección de decisiones sobre G

## Alcance

El banco sintético de [EA2-B](BOUNDARY_BANK.md) contiene 1296 ondas con un
pulso simulado por caso. G tiene capturas nativas. En este cálculo se proyecta
sobre cada una el desenlace aislado de Brain que ya se observó para la misma
captura en B o F. A aporta la referencia de la misma onda y el mismo perfil
de sugerencia. Se conservan los casos sin entrega.

La proyección no ejecuta reconocimiento, Brain ni servicios de casa. Tampoco
mide latencias, concurrencia o efectos de orden de una corrida de G. No estima
la probabilidad de detección en una sala, no demuestra causalidad y no
autoriza acciones ni cambios en producción.

## Procedencia y regla de selección

1. Los dos sellos y commits de R2 se obtienen del registro externo confiable
   de la ejecución. El sello de lecturas identifica los bytes de
   `ea2-reads-rc38ea2r2/report.json` y el de la casa identifica
   `rc38ea2n2/output.pins`. El segundo lote debe apuntar al primero.
2. `boundary_proof.checked_inputs` comprueba la auditoría original, los dos
   bancos y las capturas A–F, el recorte, el PCM, el RMS y las dos lecturas
   por entrega. Se exigen exactamente los seis brazos. `boundary_audit`
   coteja además G con A, B y F, incluidas las dos copias y el commit de G.
3. En orden del manifiesto, comparar la fila nativa completa de G con B y F
   en la misma posición. La codificación JSON canónica distingue números y
   booleanos. Coincidir sólo en PCM, destino, intervalos o identificador es
   insuficiente. También cuentan el VAD, el pulso, la cola y el corte.
   Ante doble coincidencia se elige B. Si falta una coincidencia se rechaza
   el conjunto completo. La elección se cierra antes de leer los recibos y
   se comparte entre los tres perfiles de sugerencia.
4. `receipt_files`, `bind_receipts` y `boundary_decisions._bind` verifican los
   18 lotes originales, incluso los brazos sin filas seleccionadas. Cada
   lote conserva su sello de entrada, orden, sugerencia e historial de
   concurrencia. Sólo se seleccionan objetos ya puntuados por `_wave` para
   esa onda. No se confeccionan recibos de G ni se combinan trazas de carga.

## Reproducción

Usar el mismo checkout limpio del evaluador y una raíz absoluta fuera de Git.
Las variables `READS_SHA` y `HOUSE_SHA` contienen 64 dígitos hexadecimales en
minúscula. `READS_COMMIT` y `HOUSE_COMMIT` corresponden a los dos productores,
con 40 dígitos cada uno. El primer comando crea un archivo privado nuevo y
devuelve su SHA-256. El segundo vuelve a validar los insumos y compara el
informe íntegro sin escribir.

```sh
proyectar_ea2() {
    python -B tests-v2/voice_lab/boundary_project.py \
        "$L" "$L/ea2-projection-r2.json" \
        --reads rc38ea2r2 "$READS_SHA" "$READS_COMMIT" \
        --house rc38ea2n2 "$HOUSE_SHA" "$HOUSE_COMMIT" \
        --arm g rc38ea2g1 3dba34edc6fe0ccb6130a0c04df460c797dcac65 \
        93bcc21b7268ab23cc99188d525bd10ae3b316b1f50c08858e07a9720811f06a "$@"
}
PG_SHA=$(proyectar_ea2) && proyectar_ea2 --verify "$PG_SHA"
```

## Lectura del informe

- `selection` desglosa B exclusivo, F exclusivo, ambos y total elegido por
  brazo. `sources_sha256` es la huella de la lista de 1296 letras minúsculas
  en orden de banco, codificada con `hybrid_run.encode`.
- `decisions` separa `silent`, `turn_on` y `turn_off`. Dentro de cada modo,
  `overall` aplica [EA2-D](BOUNDARY_DECISIONS.md) a las ondas proyectadas,
  incluidos 648 pedidos y 648 controles. `off_here` corresponde a los 108
  pedidos de apagado local del ítem 0. `by_profile` repite el análisis para
  los perfiles acústicos `natural`, `soft_return` y `far_echo`.
- `vs_a` cuenta ausencia en ambos, aparición en G, pérdida en G y presencia
  en ambos. Por ejemplo, `vs_a.off_here.success_complete_local.gained` mide
  éxitos locales completos nuevos y `vs_a.controls.effect.gained` indica
  nuevas exposiciones. En `vs_a.risks` cada indicador usa todas las ondas de
  su grupo. Los riesgos pueden superponerse y un intento fallido también
  cuenta como exposición. Una ganancia en un riesgo es un empeoramiento.
- `different_outcomes_on_ties` cuenta las coincidencias dobles con
  indicadores de desenlace distintos entre B y F. No compara texto libre
  ni tiempos, y nunca modifica la selección. Un desacuerdo limita la
  interpretación de la proyección como réplica exacta de una ejecución.
