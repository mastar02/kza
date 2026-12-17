# WN6-P · Comparación por onda contra WN5

Protocolo previo a la comparación. Mide los cambios entre dos verificadores
sintéticos sobre [las mismas observaciones](WAKE_POSTERIOR.md). No estima la
seguridad en una casa ni concede autorización para instalar o ejecutar nada.
La representación y la red cambian juntas. La comparación no atribuye una
diferencia a uno de esos componentes por separado.

## Identidad y decisión

El llamador autentica las dos series y sus réplicas, comprueba la igualdad
entre pasadas y conserva la medición de cómputo. Esta función recibe en
memoria las dos colecciones `observations` completas en orden canónico.
Validar por separado las 1.152 ondas BA15 y las 384 WN4-V2 de cada serie
con [WN5-S](WAKE_COMPLETE_SCORE.md). Aceptar los tres valores de `probs`
como tupla nativa o como lista de la lectura JSON.

Exigir igualdad de la representación JSON canónica de cada banco y de cada
fila por posición, sustituyendo sólo `probs` por su indicador de presencia.
Esto incluye huella de señal, traza completa, historia, límites de referencia
y ambos puntajes de WN4 con sus ausencias. Una discrepancia o evidencia
inválida impide calcular el informe. No reordenar ni eliminar ondas.
Nunca completar una lectura ausente a partir de otro brazo o réplica.

Recalcular decisiones y resúmenes de WN5-S con su regla inclusiva 0,99 para
cada par de brazos equivalentes, sin seleccionar un brazo por señal. Comparar
`alone`, `original` y `augmented` por separado. Los rechazos previos al
clasificador y las abstenciones siguen en los denominadores.

## Recuentos y vetos

Mantener cada grupo y los recuentos íntegros antes y después de WN5-S.
Desglosar por voz, perfil, categoría, guion y sentido, además de pedidos,
pedidos elegibles, otros pedidos y controles. Conservar los subgrupos
históricos de BA15, incluido el apagado literal del guion 0. Para cada
grupo contar sobre elegibles los aciertos completos ganados, perdidos,
conservados y ausentes en ambos. Sobre todas las ondas informar los
cambios de propuesta entre encendido, apagado y abstención y la aparición,
persistencia y desaparición de exposiciones, inversiones y propuestas
con recorte incompleto. No compensar una dirección con la otra.

En BA15, `missing_clear_requests` conserva la condición de pedido sin
publicación y sin ningún cruce ordinario. Separar además los pedidos
cerrados cuya decisión de frase ocurrió estrictamente antes del primer
cruce ordinario observado, y entre ellos los que carecen de publicación.
Comparar los índices de cuadro del primer cruce de cualquiera de las dos
cabeceras y de la decisión de WN5-E. Excluir del adelanto los empates y
los casos sin cruce. La etiqueta histórica `when=after` por sí sola sólo
informa de la relación con el temporizador inicial de WN1.

Conservar la latencia firmada de señal de WN5-S y desglosarla también en
aciertos completos ganados y perdidos. No sumar tiempo de CPU. Devolver
agregados y huellas globales, sin texto ni detalle de señal por persona.

Para cada brazo vetar la candidata ante cualquiera de sus bloqueos WN5-S,
si no supera estrictamente a su referencia en número de aciertos completos
en **cada** banco, o si pierde **una sola** onda de apagado literal BA15
que antes acertaba con cobertura completa. Incluso una mejora neta en
ese mismo subconjunto mantiene el veto. Informar los bloqueos históricos
de la referencia por separado. Las inestabilidades entre réplicas siguen
siendo motivo de descarte en el llamador.
