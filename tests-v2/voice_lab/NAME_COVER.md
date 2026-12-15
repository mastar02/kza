# Cobertura adicional de P12 sin sustituir disparos

## Prerregistro del 15 de diciembre de 2026

**Hipótesis propuesta, sólo para síntesis.** Medir cuánto aportaría P12
si se le concede exclusivamente un WAV en el que ni la primaria ni el
banco habitual llegaron al umbral. Es una recombinación retrospectiva por
entrada de dos corridas de una sala simulada. Usa el futuro completo del
WAV para descartar competencia. No implementa una espera de 640 ms ni
estima el rendimiento de esa espera, la latencia o la seguridad en la casa.

Fijar estas reglas antes de consultar resultados nuevos. Usar `tune` para
explorar la hipótesis y `guard` y `holdout` para regresión. Mantener todos
los casos y los dos informes de origen por separado.

1. Validar las dos referencias y las lecturas enlazadas según
   [REBIND_READS.md](REBIND_READS.md), con las mismas ondas, modelos comunes
   y configuración. Cotejar los recibos de la misma casa simulada con
   concurrencia 1, sin sugerencias. No volver a ejecutar modelos ni generar
   nuevos recibos. Los SHA-256 externos de los enlaces y de los recibos son
   entradas obligatorias.
2. Comprobar las trazas cuadro por cuadro. La primaria debe coincidir.
   La secundaria H90 inmediata conserva el valor del banco o lo supera con
   un valor de al menos 0,90. En un WAV con banco siempre inferior a 0,55,
   cada cruce H90 de 0,90 identifica inequívocamente P12. Usar los umbrales
   binarios de 32 bits de la captura. Las horas de cómputo no intervienen.
3. Conservar íntegramente la entrada habitual si **cualquier** cuadro
   alcanza el umbral primario 0,40 o del banco 0,55. Esto incluye cruces
   simultáneos y posteriores, aun después del recorte y aun sin publicación.
   Conservarla también ante cualquier detección, selección, veto, descarte,
   señal de ausencia de voz, captura incompleta o publicación habitual.
4. Incorporar la entrada H90 sólo si tuvo exactamente una detección,
   selección y publicación, sin guardias ni fallos, de tipo secundario 5,
   sin competencia ni comienzo cortado y con cola `quiet` incluso para
   consultas. Verificar que el primer cruce P12 pertenece al intervalo de
   espera de 3 a 10 cuadros anterior al disparo, tras los 24 de prefijo.
   Exigir la puntuación máxima correspondiente dentro de esa espera. Ante
   evidencia insuficiente conservar la entrada habitual. Nunca modificar
   un recorte, su puntuación, las palabras, la ruta o el recibo.
5. Seleccionar exclusivamente mediante trazas, contadores y metadatos de
   captura. Sólo después de fijar todas las elecciones consultar etiquetas,
   aciertos, textos y desenlaces para puntuar. Informar por entrada y por
   banco las omisiones, exclusiones, publicaciones adicionales, aciertos en
   acciones y consultas, admisiones negativas, efectos indebidos y duplicados
   de cada fuente y del derivado. Conservar errores de ambas fuentes aunque
   la política los excluya.

Una ganancia de aciertos en ajuste y reserva sin regresiones respecto de
la ruta habitual, sin nuevas admisiones negativas ni efectos indebidos o
duplicados justificaría probar una política causal en laboratorio. La ausencia
de pérdidas en el derivado es una propiedad de su selección. No demuestra
que una cola o un verificador compartidos puedan preservarla en tiempo real.
