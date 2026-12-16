# BA9-R · Aportes de una secundaria en KS2 y LQ1

## Protocolo previo al cálculo, 16 de diciembre de 2026

Estado `proposed`. Contraste retrospectivo de BA7-P ya fijado. Se reutilizan
dos reservas sintéticas ya medidas. Sus entradas, voces y perfiles de casa
son dependientes. No constituyen una validación nueva o ciega. No ejecutar
motores, Brain ni servicios, modificar permisos, entrenar ni reajustar el
filtro. Ningún resultado permite promoción o atribución causal.

### Población y cadena de evidencia

- KS2 usa `transition_report._ks2()`, manifiesto KS1, 108 pedidos y 108
  controles. LQ1 usa `modal_report.FIXTURE`, 144 pedidos y 144 controles.
  Revalidar las dos grillas en orden y las columnas originales de cur
  y H90 con `transition_report._frozen`. Verificar también ondas, intervalos,
  caché, trazas de ambos detectores y las dos lecturas compartidas cuando
  coinciden onda, intervalo y PCM. No usar otras reservas.
- Usar solamente la referencia Parakeet de `aux_states.BASE`, Brain
  `d9cd24f4a49edae3c9ec6e76228f47981b106922`. Exigir `output.pins` de
  `rc40trks3` con SHA-256
  `8c32a1fa6f023c9cfe3b3fadce50ef2fd3fea56e74204af8a0296be2b628253a`
  y de `rc40lqtr2` con
  `b0854486b35b81beaada1aff489706a15a36cb5ad9ab2019a32d8a185fc350e0`.
  Conservar las 24 columnas por reserva, su asociación al lector y el
  enlace de cada recibo a la lectura correcta y a su estado inicial.
  Fallar antes de publicar si faltan pruebas, cambia un sello, hay una
  mezcla de insumos o la recomputación no reproduce los mismos bytes.
- El contrato de captura exige Parakeet en vivo y verifica que H90 fusionó
  el banco con P12 sólo a partir de 0,90 en f32. Sólo un incremento estricto
  frente al banco en el mismo cuadro es testigo observable de esa contribución.
  Un empate no identifica a P12. Un texto secundario o la ausencia de una
  publicación ordinaria tampoco. Los sellos no certifican por separado
  los pesos de Parakeet.

### Contraste cerrado

1. Antes de leer la casa, fijar sobre cada sombra secundaria de H90
   exclusivamente `bridge_courtesy.literal(shadow)` del commit `267db34c`
   (SHA-256 `4e46a7267694da9784a252c2e41178a9541019762a8cb8e9d0de4e3c9f4ba359`
   y dependencias ya fijadas en BA8-C). No elegir por ID, banco, voz,
   referencia, Turbo, estado, perfil, admisión ni resultado.
2. Comparar por onda todas las publicaciones en orden con firma de
   `bridge_proof.signature`. Sólo varía `shadow_ms`. Registrar detecciones,
   selecciones, descartes y diferencias de contadores, ondas sin entrega,
   recortes incompletos, secundarios incluso sin testigo y publicaciones
   múltiples. Distinguir entregas idénticas, sustituciones, ausencias en
   H90, coexistencia de ordinarios y nuevos, alineaciones ambiguas y
   nuevos recortes no identificables. No suponer H90 aditivo.
3. Sólo considerar aporte aislable una onda sin publicación en cur y
   con exactamente una secundaria H90 que satisface `name_cover.choose`
   sin cambios. Exige cur inactivo incluso sin cruce habitual posterior,
   traza compatible, anclaje del primer incremento y su máximo, espera
   de 3 a 10 cuadros, sin disputa ni corte señalado y cola quieta. Exigir
   también fin sobre cuadro completo, como máximo 5 s desde el cuadro
   posterior al disparo y al menos 24 cuadros completos después del fin.
   Es una definición retrospectiva que usa el futuro del WAV para
   delimitar evidencia. La referencia anotada no interviene.
4. Con las entregas idénticas exigir también la misma lectura salvo
   tiempo de Parakeet y el mismo recibo semántico a igual ordinal en las
   doce condiciones. Excluir de esa comparación sólo SHA de columna,
   concurrencia máxima observada y los dos tiempos de `semantic`. Contar
   deriva de ruta o de resultado y abstenerse en toda la onda si aparece
   en cualquier celda. Conservar las diferencias originales. No inventar
   un recibo de cambio de estado ni mover una publicación de ordinal.
5. Proyección BA7 de tres posibilidades. Para ondas estables conservar
   cur. Para un aporte aislable conservar H90 cuando tiene categoría BA7
   y cur vacío en caso contrario. Para todo lo demás abstenerse. Nunca
   fusionar o reordenar recibos. No acreditar como éxito una abstención
   ni contabilizarla como control seguro.

### Lectura y alertas

La unidad es la onda, por separado para cada reserva, estado inicial de
luz y Cosmos y propuesta `silent`, `turn_on` o `turn_off`. Recalcular TR1
y LQ1 originales. La medida principal es `first_full_hit` de la entrega
ordinal cero con su recibo y sin intento ni cambio posterior. Separar
transición, idempotencia y respuesta correcta. El estado final no sustituye
el plan ordenado, su confirmación y sus argumentos. Conservar las ausencias.

Separar pedidos, controles, acciones, consultas, apagado local de lámpara
(`off_here`, KS2 pares 0, 1, 2 y LQ1 pares 0, 3, 4, 6), apagado literal
(pares 0 y 6 respectivamente), sus controles, todas las órdenes de apagar
una lámpara y las de apagar el grupo. Comparar cur y H90 sobre toda la
grilla. Descomponer las ganancias y pérdidas de aciertos en aportes
identificados, estables y abstenciones. Contrastar también la proyección
con ambas ramas sobre exactamente la población comparable. Informar el
número de aciertos demostrables sobre el total y el número de huecos,
sin extrapolar desde la subpoblación. Medir por separado exposiciones
por onda y por recorte, en especial las de controles y las descartadas
por el filtro aunque carezcan de efecto.

Conservar todo veto de exposición a controles, cambio de ruta, mezcla,
recorte no atribuible, categoría discrepante, pérdida de acierto, riesgo
TR1 y efecto adicional. La publicación de un control se cuenta incluso
si después se deniega. Los totales no compensan una pérdida de otro ID.
La salida será exclusivamente agregada, sin texto, PCM ni identificadores
de casos. No simula una cola nativa ni prueba comportamiento doméstico.

## Reproducción del protocolo 8095ecf6

Usar desde el mismo checkout limpio la raíz absoluta `L` del laboratorio,
fuera de Git. Se requieren ambos bancos sintéticos ya cerrados, las dos
capturas, los dos lectores y las dos casas originales. El destino debe ser
nuevo, directamente bajo `L`. El comando devuelve sólo la huella del informe.

```bash
cmd=(python -B tests-v2/voice_lab/bridge_reserves.py "$L" "$L/ba9r-rc45ba9r1.json")
pin=$("${cmd[@]}") && "${cmd[@]}" --verify "$pin"
```

Cada modo reconstruye dos veces todos los agregados. La verificación exige
también que la huella indicada y cada byte del archivo coincidan. La clave de
la caché se reconstruye con la misma terna ordenada de adaptadores de
`61e9d9ab` y `2c8f452f`. Ambos inventarios originales la confirman. El código
actual de captura cambió después. El lector autentica esa clave histórica,
ambos archivos laterales, el archivo de inferencia completo y su vínculo
cuadro a cuadro con el PCM sintético y las trazas. El texto de la sombra
nunca sustituye la evidencia acústica.

### Lectura del informe

- En `banks.ks2` y `banks.lq1`, `evidence` identifica los originales.
  `coverage` muestra la selección por grupo, independiente de estado y perfil.
  `status` particiona la grilla antes de contrastar rutas. `abstentions`
  incluye además toda deriva de recibos, aun en una sola celda.
  `diagnostics.with_witness` cuenta ondas con algún incremento estricto.
  `h90_secondaries_without_witness` cuenta recortes secundarios sin tal
  incremento en la onda. Un incremento por sí solo tampoco basta para
  identificar un aporte. Las consultas internas sin publicación carecen de
  recibo y no se deducen de la diferencia entre selección y publicación.
- `states.on_off.silent.off_here`, por ejemplo, mide el apagado local con
  luz encendida, Cosmos apagado y sin propuesta. `off_literal` acota a la
  formulación literal. Los grupos se superponen. No sumar estados, perfiles
  ni grupos. Los contadores son dispersos y una métrica ausente vale cero
  dentro del denominador indicado por `n`.
- `cur` y `h90` son los resultados medidos completos. En `h90_vs_cur` leer
  `gained.first_full_hit` y `lost.first_full_hit` por separado y contrastar
  `first_full_hit_by_status`. `paired_cur`, `paired_h90` y `ba7` comparten
  sólo las ondas comparables. `ba7_vs_cur` y `ba7_vs_h90` usan ese mismo
  denominador. El recuento acreditable de la proyección en toda la grilla
  es `ba7.waves.first_full_hit`, con `abstained` huecos expresos. Consultar
  `unresolved_cur` y `unresolved_h90` para sus resultados observados.
- `isolated_kept` e `isolated_rejected` conservan los recibos H90 antes
  del cribado. En controles distinguir `waves.published` de `waves.attempted`,
  `waves.changed` y `totals.effects`. Los totales suman contactos de cada
  publicación, incluidas acciones individuales dentro de un mismo plan.
  `blocked_by` conserva alertas de todas las ramas, incluso ante un control
  finalmente rechazado. Una lista vacía tampoco autoriza despliegue.
