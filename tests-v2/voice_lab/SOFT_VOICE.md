# HF10 · Voz en el otro canal durante señal tenue

**Estado** `proposed`, 17 de diciembre de 2026 UTC. Base `bb5b19bf`.
Una energía alta en el canal vecino durante una señal tenue podría
corresponder a ruido de fondo o a habla que la salida principal atenúa.
HF9 sólo distingue niveles. HF6 estima actividad en el otro canal cuando
el activo permanece en el piso digital. No extrapolarlo a niveles tenues.

## Contraste previo

Medir por separado ventanas de dos segundos de cada banda. Conservar
intactas las definiciones, las ventanas y las salidas anteriores. Para
la banda nueva usar exactamente los pares tenues de HF9. En las 1.280
muestras S16 del canal activo, alguna supera uno en magnitud y el RMS
es como máximo 0,004 de la escala completa. No condicionar el muestreo
a la energía del otro canal. Contar una oportunidad en el cuadro 25, 50,
75 y cada múltiplo de 25 de esa racha. Evaluar siempre los últimos 25.
No solapar ventanas, no arrastrar restos entre bandas ni entre rachas.

Se conservan las condiciones privadas de [HF4](PRIVATE_FLOOR.md), el
calentamiento y las exclusiones de PC2, la autenticación de los dos
canales, el permiso, el origen y los límites del lector de HF6. Cortar
la racha y el tramo ante cualquier discontinuidad, par no válido,
cambio de permiso o cambio de banda. El intervalo debe proceder de la
misma concesión, fuente y época. El único lector por sala sigue sin
cola, con límite de 500 ms, revocable, y sin retener audio adicional.
El mismo Silero decide si hay al menos tres cuadros consecutivos de
80 ms con puntuación de 0,50 o más. Una falta de evaluación no es una
respuesta negativa. Conservar en el denominador las oportunidades en
las que el lector no consiga señal autenticada a tiempo.

## Salida y límites

Sólo en la proyección privada `hf10` por socket local y con permiso
vigente, añadir a la vista HF9 los contadores `soft_opportunities`,
`soft_assessed` y `soft_speech_like`. Exigir los campos anteriores y
un testigo explícito de soporte, incluso para tres ceros. Mantener la
última proyección cerrada de 750 cuadros y la misma caducidad. Ante
una medición incompleta de la banda, invalidar HF10 para el período
afectado. Un trabajo que termina después del cierre sólo cuenta en
un futuro bloque completo. No publicar momentos ni puntuaciones, ni
devolver datos en otras versiones, el estado público o el panel.

No transcribir, entrenar, buscar el nombre, abrir otra orden, modificar
el volumen, cambiar de canal ni actuar con estos resultados. Medir
por sala la fracción de oportunidades con evaluación y la fracción
evaluada con actividad. Distinguir piso temprano, sostenido y banda
tenue, con denominadores independientes. Comparar con un control de
cuatro salas, cancelación y trabajo ocupado. Bloquear la promoción ante
cambios de cobertura previa, una publicación, filtración, cola adicional,
pérdida de audio o log de señal individual atribuibles a la medida.
Actividad no equivale a nombre, intención o identidad de hablante.
Un resultado negativo sólo cubre las ventanas que llegaron a medirse.
