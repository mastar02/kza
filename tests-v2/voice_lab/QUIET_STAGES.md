# QD11-E · Dónde cambia el primer intento de QD10

## Protocolo retrospectivo del 16 de diciembre de 2026

Estado `proposed`. En QD10 ya se observó una pérdida de exactitud y de
aciertos con tono. Este diagnóstico busca localizarla en los mismos casos.
No ajusta parámetros, no decide si aceptar una orden y no permite promoción.
Las 612 ondas sintéticas son tres familias de 204 celdas compartidas
(`tone`, `shift`, `floor`). Cada familia incluye 100 pedidos, 100 controles
y cuatro casos sin sufijo. Cada una de las cinco clases de pedido, incluido
`off_here`, y de las cinco de control repite un mismo origen en cuatro
estratos y cinco separaciones. Los conteos no son hablantes independientes.

Fijar exclusivamente las dos ramas originales a y b, en orden, con los
sellos de captura, auxiliar de B, lecturas, casa e informes QD10 enumerados
en el lector. Revalidar mediante `quiet_reads.verified`, volver a calcular
QD10-S, enlazar los seis archivos de recibos y reproducir por separado los
tres perfiles de `quiet_decisions`. Rechazar deriva de una sola columna,
orden, intervalo, fila o resultado. No ejecutar motores, servicios ni
solicitudes. No exportar texto, identificadores de ondas ni audio.

## Qué medir

1. Emparejar por identificador completo y comparar exclusivamente la
   primera entrega, ordinal cero, aunque sólo contenga fondo. Conservar las
   ausencias y la marca de entregas múltiples. Nunca elegir un intento
   posterior más favorable. Mantener `first_full`, `first_ready` y
   `first_full_hit` de QD10. Contar por separado el corte señalado, la
   contienda y la cola. Una pregunta puede acertar sin cola silenciosa.
2. Intervalos semiabiertos. Medir en cuadros de 1.280 muestras (80 ms)
   la duración, el margen previo (inicio objetivo menos inicio del clip)
   y posterior (fin del clip menos fin objetivo). Márgenes negativos indican
   déficit. Separar ausencia de intersección de un recorte parcial. Conservar
   fracciones, sin rellenar. El caso sin sufijo carece de márgenes.
   Contrastar B menos A sólo con ambos clips, incluida la franja de casos
   íntegros en las dos ramas. Comprobar duración, límites y SHA-256 del PCM
   f32le por separado. La misma onda e intervalo comparten ambas lecturas.
3. Comparar la neutral de Turbo y la relectura del mismo Turbo con **320 ms
   de ceros antepuestos**. Mantener ambas, aunque el recibo sólo haya usado
   una. Registrar cambios de exactitud entre lecturas sin elegir la mejor.
   Igualdad y presencia se miden por palabras normalizadas con
   `word_context_score.words`, sin corregir ASR ni admitir alias. Distinguir
   Nexa inicial de Nexa en cualquier posición, negación, dirección única
   de encendido o apagado con los verbos de QD9, dirección opuesta, múltiples
   verbos, cuerpo exacto y sustantivos de destino literales. Una hora no
   tiene polaridad. En controles, los verbos y sustantivos de referencia son
   léxicos, jamás intenciones ni autorizaciones.
4. Declarar la primera condición ausente de cada lectura de un pedido, en
   orden fijo de entrega, intersección, cobertura completa, palabras,
   nombre inicial, ausencia de negación, polaridad correcta si aplica,
   sustantivo de destino y exactitud total. Contar también todas las marcas
   sin esa jerarquía. Entre los exactos de A perdidos en B, aislar los que
   siguen íntegros en ambas ramas y medir sus cambios de contexto.
5. Para cada perfil de la casa simulada conservar el resultado original.
   En las pérdidas de acierto íntegro, registrar sólo la primera condición
   que **A sí cumplía y B perdió**. Anteponer entrega, cobertura, fuente sin
   corte ni disputa y uso efectivo de al menos una lectura. Continuar con
   los indicios léxicos de la primera, luego admisión, ausencia de llamada al
   modelo y resultado. No atribuir a la relectura una denegación si se
   desconoce su intervención. Informar aparte utilización de la relectura,
   exposición de controles, efectos, riesgos y duplicados en cualquier clip.

Las etapas son una descomposición descriptiva, no el orden interno de
ejecución ni causas demostradas. Una transcripción exacta puede no ser
admisible y una inexacta puede haber dado el resultado esperado. Un margen
distinto cambia el recorte, sin aislar la causa acústica del error.
