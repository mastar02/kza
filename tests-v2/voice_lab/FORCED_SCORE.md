# FA1 · ¿Distingue Turbo el prefijo de apagado de sus rivales?

Prerregistro de evaluación sintética sobre `de4aa9da`. Se congela antes
de medir los prefijos. Sólo se comparan indicios de sonido y texto. El
ensayo no habilita aceptación, ejecución ni despliegue. Los perfiles y
voces ya se usaron en otros experimentos. La validación no es ciega.

## Entradas y unidad de comparación

Usar la grilla completa de [OFF_CONTRAST](OFF_CONTRAST.md) en su orden
original. Cada par conserva voz, perfil, complemento y condiciones de mezcla.
En `fit` son 288 pares de tres voces y en `validation` son 192 de dos voces
diferentes. Los cuatro perfiles de una voz están correlacionados.

- El conjunto principal conserva los 204 y 136 pares de `Case.primary`.
- Separar los infinitivos (72 y 48), incluidos interrogación y homófonos.
  Separar también los gemelos con cita perdida (12 y 8). En estos últimos
  el WAV es idéntico. Exigir coincidencia de puntajes y decisiones. Informar
  cada cruce del control aunque también se detecte su gemelo. Nunca acreditar
  ese objetivo como ganancia ni usar su pérdida como costo de sensibilidad.
- Separar `paga_voseo`, único complemento compartido por ambos conjuntos,
  de los 23 pares por perfil cuyo complemento varía entre conjuntos.
  Conservar también la intersección de cada estrato con el principal.

El ejecutor externo debe sellar los activos, las 20 continuaciones y su orden,
el lector, el manifiesto, la comparación neutral y los resultados. Procesar
el mismo WAV completo en cada condición. La referencia es exclusivamente
`turbo.starts_off` de la lectura neutral de `comparison.jsonl`. Mide un
prefijo de nombre y verbo, incluso si después hay una corrección.

`score(waves, baseline, rows)` opera en memoria con las huellas verificadas
de `off_contrast_bank.load`, las 960 filas de referencia (`id,wave,ipa,turbo`)
y las 960 filas de contraste (`id,wave,logp`). Rechazar orden, multiplicidad,
claves, huellas o valores inválidos. Cada `logp` contiene 20 flotantes
finitos en [−10000, 0] en logaritmos naturales. Cada uno representa el
producto de probabilidades de los tokens de una continuación fija en escala
logarítmica. Sin normalización por longitud. No usar texto esperado, ID,
voz, grupo, IPA, complemento ni etiqueta para inferir.

## Reglas congeladas

Calcular el margen como el máximo de los índices 0–2 menos el máximo de
3–19. Los primeros tres son los únicos prefijos afirmativos de apagado.
Exigir máximo global único. Abstenerse ante empate o evidencia insuficiente.
Para la masa de clase sumar los exponenciales de los tres primeros y dividir
por la suma de los veinte, restando antes el máximo global bajo ambos signos
de suma. Es una proporción entre alternativas acotadas, sin calibración
como probabilidad de intención. El largo y el inventario de tokens la afectan.

1. `margin` requiere margen ≥ ln(10).
2. `veto` requiere además masa de clase ≥ 0,9 y `turbo.starts_off` verdadero.
   Sólo puede retirar indicios de la lectura neutral.
3. `fit_margin` repite la primera regla con un solo umbral elegido entre
   ln(2), ln(10), ln(100) y ln(1000). Evaluar exclusivamente en `fit`.
   Exigir mejora relativa definida abajo y al menos un objetivo principal
   ganado. Maximizar en orden los pares principales con sólo objetivo,
   los objetivos principales ganados, los controles retirados en toda la
   grilla de ajuste y por último el umbral. Si ninguno cumple, no seleccionar
   ni puntuar esta rama en validación. Conservar los cuatro ensayos de ajuste.

## Criterios y bloqueos

Comparar por par contra la referencia, con cuatro resultados posibles
(sólo objetivo, sólo control, ambos, ninguno). Contar objetivos ganados y
perdidos y controles añadidos y retirados individualmente. Distinguir
controles cruzados con y sin objetivo detectado. Conservar las transiciones
por par y desglosar por conjunto, voz, perfil, forma, contraste y complemento,
incluyendo negaciones, encendidos, nombre alternativo, citas y correcciones.

Llamar mejora relativa sólo a un aumento estricto de pares principales con
sólo objetivo, sin perder ningún objetivo fuera de gemelos ni añadir un
solo cruce de control en todo el conjunto. Exigirlo en ambos conjuntos.
Separar ganancia de sensibilidad de la mera eliminación de controles.
Cualquier cruce residual, incluso heredado o sobre contexto perdido, bloquea
una conclusión favorable de seguridad. Para considerar otro ensayo exigir
también mejora estricta en el subconjunto principal de complemento variable
en ambos conjuntos. Una validación fallida no habilita recalibrar.

No extrapolar estas diferencias a palabras completas, negaciones posteriores,
certeza sobre el destinatario, recuperación en captura real ni tasas de
acciones. Las voces, preguntas y composiciones sintéticas tampoco estiman
falsos positivos por hora.
