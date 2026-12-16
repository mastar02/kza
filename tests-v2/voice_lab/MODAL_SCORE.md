# LQ1-B · Evaluación de la reserva de pedidos modales

`modal_score.summarize(manifest, capture, reads, receipts, *, initial, profile)`
evalúa una corrida sintética completa de [LQ1](MODAL_RESERVE.md) en memoria.
Las dos primeras tablas son diccionarios en orden de generación por ID y las
dos últimas por `(id, ordinal)` de cada entrega, sin huecos ni sobrantes.
Los 288 casos abarcan 4 voces, 12 pares de pedido y control y 3 perfiles
acústicos. Las omisiones conservan su lugar en el denominador.

Cada llamada fija un estado inicial de luz y Cosmos entre `off_off`,
`off_on`, `on_off` y `on_on`. El perfil de la casa simulada es la tupla
`(4, sugerencia)`, con `None`, `"turn_on"` o `"turn_off"`. Un estado o
sugerencia diferente exige otra llamada. Las repeticiones de las mismas
ondas son dependientes. La función nunca combina sus denominadores.

## Evidencia exigida

1. `modal_reserve.grid()` vincula el protocolo y su receta. El evaluador
   comparte con el generador la comprobación de cada fila, incluidas
   etiquetas, sala, voz, tipos, huellas, posición de los dos fragmentos,
   pausa de 0 o 600 ms y extensión final hasta un cuadro completo. Verifica
   además orden y cantidad exactos, SHA-256 distintos para las ondas y una
   sola duración por fragmento de texto y voz, tal como se reutilizan al
   sintetizar. Ninguna fila puede cambiar de rol.
2. [TR1](TRANSITION_SCORE.md) valida la observación inicial y final de cada
   entrega. Retira únicamente `transition` en una proyección temporal para
   aplicar las verificaciones compartidas de [KS2](SPEAKER_SCORE.md).
   Se comprueban captura, lecturas, recibos, confirmación, sugerencia y
   concurrencia con el mismo código que en las pruebas anteriores.
   KS2 y TR1 siguen exigiendo su propia grilla de 216 casos.
3. El informe tiene el contenido de TR1 con `schema="lq1-score-v1"` y
   `production_authorized_by_report=false`. Registra por separado
   `first_full_hit`, `first_full_transition` y `first_full_idempotent`.
   La primera entrega debe cubrir el pedido completo para obtener esos
   aciertos. Una confirmación con estado final incorrecto o un cambio tras
   un veto de la lectura secundaria conserva su riesgo. En esta reserva
   se esperan 144 acciones y 144 controles, sin consultas. Los controles
   se agrupan con la etiqueta del pedido emparejado en `by_expected`.
   La salida sólo identifica casos sintéticos y omite el texto libre.

## Alcance

Evidencia malformada produce `ValueError("invalid_lq1_evidence")`.
El proceso de carga debe autenticar las versiones, los archivos completos,
los WAV y su correspondencia con capturas, lecturas y recibos. Debe limitar
tamaños y rechazar claves JSON o filas repetidas antes de crear diccionarios.
La consistencia interna de las huellas de lectura entre recibos exige además
contrastar su valor con los bytes originales. Los tiempos calculados desde
el manifiesto no prueban por sí solos el contenido de la señal.

La evaluación sólo consulta las definiciones estáticas del banco. No carga
audio, invoca modelos, solicita servicios ni autoriza acciones. Este informe
es independiente del comparador `transition_diff`, ligado a la grilla KS2.
