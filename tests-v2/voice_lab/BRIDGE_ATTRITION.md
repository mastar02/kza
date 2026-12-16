# BA6-D · Dónde se pierden aciertos entre P12 y BA5-P

**Protocolo diagnóstico del 16 de diciembre de 2026**, registrado antes de
programar o desglosar los resultados. BA5-P ya dio 48/102 y 24/120 frente
a 48/102 y 32/120 de P12 en los dos bancos de pedidos. La primera reserva
ya fue estudiada. No se abre la reserva ciega. Solo se usan datos sintéticos
previos, sin nuevas lecturas, publicaciones de voz ni ejecución de acciones.

## Pregunta y población cerrada

¿Cuántos aciertos de P12 descarta la fórmula literal aun cuando el turno
simulado ya pasó la puerta de Brain? ¿Qué diferencia hay entre la lectura
de Turbo, la de Parakeet, la referencia escrita y lo efectivamente admitido?
Interesa distinguir una restricción de forma de un desacuerdo sobre la
acción, y medir qué exposición ocurre antes de la decisión.

Reproducir [BA5-P](BRIDGE_FORMULAS.md) sin cambios desde sus insumos de
[BA3-R](P12_INCREMENT.md). Comparar cada byte del resultado canónico,
salvo la procedencia de la nueva revisión, con `ba5p-rc43ba5p1.json` del
commit `53b7cedfdf592a444ff1ec13a9a1c7c92c0221c8` (SHA-256
`946fb40e0e9d66fb68b7038091fdf158ed5c19e17e0d891480861fe3a78a8885`).
Mantener [BA1](BRIDGE_ADMISSION.md), las dos campañas de recibos de Brain
`79ec300a`, los modelos, lecturas y pruebas acústicas sellados. Comprobar
orden, contenido, firmas, población y procedencia. Ante deriva, insumos
incompletos o mezcla de revisiones, rechazar todo el informe.

Cubrir 1.204 WAV de ajuste, controles y primera reserva. Conservar las 312
publicaciones habituales. Desglosar exclusivamente los 117 aportes nuevos
de P12 (35 acciones, 22 consultas y 60 controles). Separar siempre los tres
perfiles simulados `silent`, `turn_on` y `turn_off`. Conservar los controles
de `guard` aunque allí no se puedan calcular tasas de acierto.

## Registro de cada aporte

1. Congelar primero las decisiones BA4 y BA5 exclusivamente con `shadow`
   mediante `bridge_formulas.screen`. Nada de lo observado a continuación
   modifica la selección. Separar el inventario, los indicios textuales,
   la referencia sintética y los recibos.
2. Describir por separado Parakeet, la primera lectura Turbo y la relectura
   disponible. Registrar presencia del prefijo literal de BA5, nombre como
   primera palabra, fórmula BA5, dirección léxica, multiplicidad de verbos y
   marcas negativas. Usar `measure.words` y el vocabulario ya existente de
   `rate_views`. Comparar cada Turbo con Parakeet en texto exacto, palabras,
   dirección opuesta y discrepancia de negación. No deducir una puerta real
   por igualdad textual. La cantidad de lecturas usada figura en cada recibo.
3. Solo para evaluar, comparar con el texto de referencia de cada WAV en
   palabras, dirección y fórmula. Registrar si la propia referencia cumple
   BA5 en la clase esperada. Describir por banco, voz sintética, índice de
   frase y condición acústica del manifiesto. Evitar confundir la propuesta
   del modelo simulado con la condición acústica.
4. Partición descriptiva de Parakeet, en este orden. Separar retenidos,
   lectura sin palabras, nombre literal ausente, negación, verbos múltiples,
   conflicto explícito de dirección o negación con la primera lectura y
   resto sin fórmula. En este último grupo distinguir si la primera lectura
   tiene fórmula. Mantener también los indicios superpuestos, pues la
   precedencia no establece causalidad ni reproduce las reglas de Brain.
5. Entre los **aciertos de P12 perdidos** separar la referencia que ya
   queda fuera de la fórmula, el cambio de superficie con palabras de
   referencia intactas y el cambio de palabras sobre una referencia
   cubierta. Cruzar la primera categoría con coincidencia de palabras para
   distinguir fallos simultáneos. Marcar en paralelo ausencia o inversión
   de dirección de encendido/apagado cuando corresponda.

## Contraste con las decisiones observadas

Por banco y en total, reconciliar con BA5 todos los aciertos ordinarios,
de P12 y de BA4/BA5, sus pérdidas y recuperaciones por ID. Separar
pedidos acertados y fallidos, controles, y dentro de cada clase, lo que
BA5 retiene o descarta. En cada celda contar publicaciones, lecturas,
puertas `multi_rate_gate`, rechazos con motivo y ruta, admisiones, llamadas
efectivas al modelo, respuestas, intentos, efectos, duplicados y señales de
riesgo según los recibos de BA1. Distinguir puerta coincidente de admisión
y de acierto. Un perfil con propuesta de acción tampoco prueba una llamada.
Reconciliar la exposición de todos los aportes, retenidos y descartados,
incluidos sus controles. Conservar por voz y plantilla los denominadores
de aportes y aciertos P12, y los ID de las pérdidas.

Contar aparte los aciertos perdidos que constan como admitidos con puerta
coincidente sin llamada al modelo y sin riesgos BA2. Si los hay, la fórmula
descartó turnos ya resueltos por el circuito local observado. Si además un
control interactuó o requirió el modelo, el análisis no permite presentar
el circuito como una barrera suficiente. Aun cuando todos los controles
resulten rechazados, la exposición previa a Brain sigue existiendo. No
inferir que se pueda mover la autorización a otra etapa sin medirla.
Ningún resultado habilita otra gramática, un segundo intérprete de permisos,
un cambio de umbral, una promoción ni conclusiones sobre la casa real.

## Reproducción

Desde el checkout limpio y el mismo directorio externo de BA5, con su
informe original, generar un archivo nuevo y verificar su huella.

```sh
python -B tests-v2/voice_lab/bridge_attrition.py "$ROOT" ba6d-run1
python -B tests-v2/voice_lab/bridge_attrition.py "$ROOT" ba6d-run1 --verify "$SHA"
```

Comprobar de nuevo entradas y procedencia antes de publicar sin reemplazo.
Registrar huellas, códigos cerrados y coordenadas sintéticas. Omitir textos,
audios, identificadores de personas y rutas privadas.
