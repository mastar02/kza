# P12 subordinado con decisión por prefijo

## Prerregistro del 15 de diciembre de 2026

Hipótesis de laboratorio tras [la cota retrospectiva](NAME_COVER.md).
Estimar aportes de una segunda captura con prioridad de la ruta habitual
hasta el último cuadro de la cola. Usar los mismos dos enlaces y recibos por
banco sintético, ajuste `tune` y regresión `guard` y `holdout`, sin reentrenar,
retocar umbrales, ejecutar el cerebro ni dar permisos.

1. Validar originales, modelos, ondas, referencias y recibos como en
   `name_cover.py`. Validar los insumos completos es un paso de integridad
   independiente. Al selector llegan **sólo** cuadros ordenados y cierres de
   recortes ocurridos hasta el cuadro actual. Se desconocen la longitud del
   WAV, picos y contadores finales, estado terminal de cola, tiempos, palabras,
   etiquetas, aciertos y eventos futuros.
2. Reservar una única oportunidad en el primer cruce P12 de 0,90. Atribuirlo
   a la diferencia entre H90 y banco habitual como en la cota retrospectiva.
   Cualquier cruce primario de 0,40 o del banco de 0,55, desde el cuadro cero
   hasta la resolución inclusive, da prioridad irrevocable a la vía habitual.
   Incluye cruces simultáneos, durante la captura o en el último cuadro de cola.
   No reintentar ni modificar la puntuación aunque aparezca otro pico.
3. Exigir un primer cierre H90 secundario, prefijo íntegro de 24 cuadros
   alejado del borde izquierdo, sin comienzo cortado, espera de 3 a 10 cuadros
   desde el primer cruce y puntuación máxima correspondiente. Exigir cuadros
   completos y como máximo los 5 segundos de captura. Un segundo cierre antes
   de resolver invalida la reserva. Abandonar sin cierre al agotar el máximo
   y sin 24 cuadros completos posteriores al cierre al terminar la señal.
4. La medición principal con caché de inferencia H90 autenticada verifica
   además la espera por VAD de `SecondaryWake::update` y reconstruye la cola
   de `command_tail.rs` con VAD y RMS del mismo WAV. Dos cuadros de voz
   consecutivos, ceros digitales o voz en el último impiden considerarla
   quieta. Sin la caché informar sólo un escenario condicionado al certificado
   terminal. El selector jamás consulta ese certificado.
5. Tras congelar las resoluciones, exigir `quiet` y verificación sin
   competencia para puntuar el primer recorte, incluso en consultas. Conservar
   aparte todo desacuerdo, cola desconocida y posible choque posterior, con o
   sin publicación habitual. No usar esos choques para revocar una reserva.
   Informar aciertos adicionales únicos contra la vía habitual, admisiones de
   controles, efectos indebidos, duplicados y riesgo de concurrencia. No sumar
   dos veces el mismo pedido ni sustituir resultados habituales.
6. Un aumento de cobertura en ajuste y reserva sin nuevas admisiones de
   controles, efectos indebidos, duplicados o choques justificaría instrumentar
   el ensayo causal en el capturador. Los riesgos posteriores sólo pueden
   diagnosticarse al mirar el resto del WAV. Descontarlos retrospectivamente
   no ofrece una política aplicable en vivo.

Se suponen dos capturadores independientes de una misma sala, con cuadros
alineados, sin reproducción, huecos, interferencia entre verificadores o
cambios de época. Los cierres se reconstruyen desde recortes publicados.
Faltan los recortes descartados y los sellos de disparo, cierre y publicación.
El cierre acústico se expresa en cuadros de 80 ms desde cero. No prueba cuándo
estaba disponible la verificación. La consulta de cola ocurrió al final del WAV
y puede haber expirado. No se simulan las colas reales de trabajo, el arbitraje
entre salas ni las acciones físicas.
