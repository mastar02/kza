# WN15 · Qué se puede recuperar sin reemplazar una lectura literal

## Pregunta y alcance

Propuesta de laboratorio del 17 de diciembre de 2026 UTC. En
[WN13](LITERAL_DELIVERY_SCORE.md), al sustituir Turbo por WN10 con
masa de al menos 0,1, cambiaron ocho pérdidas por aciertos y tres
aciertos por pérdidas en la primera entrega de BA15. El acuerdo con
dos adaptadores no mejoró el apagado local. Esos resultados son conocidos.

Probar si una evidencia **complementaria**, que se abstiene de cambiar
una fórmula ya leída por Turbo, recupera un verbo o completa una lectura
conservando el nombre inicial. Más de un texto puede ser compatible con
el mismo recorte. La ausencia de una negación en el reconocimiento no
demuestra que el hablante no la haya pronunciado. Ni siquiera un resultado
perfecto de este banco justifica completar un fragmento en la casa.

Sólo ondas sintéticas y recibos autenticados de laboratorio. No abrir la
reserva ciega, controles reales, conversaciones, archivos privados ni una
conexión con la casa. No incorporar propuestas a Brain, inferir permisos,
dar respuestas o aplicar cambios en producción. Se desconocen el resultado
de ejecución de esta regla, la variación entre personas y la incidencia
real de los errores. No son observaciones independientes.

## Decisión congelada el 17 de diciembre

Se compara una fórmula de cuatro palabras sin considerar el volumen,
la voz, el banco, la duración anotada ni el resultado del guion.
El proceso de decisión recibe sólo el texto de la primera lectura
de Turbo, la existencia de una advertencia de prefijo y el voto literal
WN10 sobre la **misma primera entrega**. Conservar las abstenciones.

1. Referencia `turbo` igual a `literal_delivery_score._formula`.
   Su normalización histórica puede quitar tildes. Se conserva esa
   referencia y se señalan sus exposiciones, aun en casos que un sistema
   real deba vetar. Sólo intentar una propuesta adicional si no hubo
   fórmula inicial y sí una primera lectura válida no vacía. Nunca corregir
   una referencia a posteriori, aun si contradice al otro lector.
2. Regla principal `anchored`. Para agregar una propuesta exigir banda
   3 de WN10 (masa al menos 0,1 con dominancia estricta), ausencia de
   advertencia inicial y de todos los vetos de `_neutral` de WN13.
   Tras NFC y minúsculas, admitir sólo `nexa` seguido de un espacio,
   coma y espacio o punto y espacio. Permitir un signo ¡ al principio
   y un punto o ! al final. Sin puntuación en el cuerpo, espacios
   dobles ni palabras adicionales. Exigir que el cuerpo sea el objeto
   entero (`la luz` o `el escritorio`) propuesto por la sonda, o el
   verbo entero compatible (`apagá`, `apaga`, `prendé`, `prende`,
   `encendé`, `encende`). No deducir verbos de pagos, formas en pasado,
   menciones, preguntas ni otras habitaciones. Una fórmula completa sin
   las condiciones históricas de Turbo no se incorpora por esta vía.
3. Diagnósticos aislados. `object` sólo complementa la forma con objeto
   de la regla primaria. `neutral` retira únicamente las condiciones de
   forma del cuerpo y signo inicial, conservando la exigencia de Nexa
   como primera palabra y todos los vetos. `mass` conserva la referencia
   y en las abstenciones con texto no vacío aplica sólo la banda 3 y el
   veto de prefijo. `probe` representa el voto de la banda 3 por separado,
   sin combinarlo con Turbo. Ninguno puede rescatar a la regla primaria.
   Estos diagnósticos no son alternativas seguras para despachar.

## Bancos y repetición

En BA15 reproducir ambas pasadas, los tres brazos históricos de WN13 y
el criterio de cobertura de [la comparación](LITERAL_DELIVERY_COMPARE.md).
Recalcular sus recuentos de Turbo y WN10 a 0,1. Misma primera publicación,
texto, aviso, huella y voto. Hay 64 pedidos literales, 64 variantes,
64 pedidos distintos y 960 controles. El subconjunto de apagar la luz
tiene 16. No unir los resultados de los tres brazos.

En FJ1, sin hacer las propuestas audibles, usar ambos órdenes de la base
sin el cambio de margen de [LP5](LATE_PREFIX_POOL.md). Verificar sus cuatro
ejecuciones por lote y medir únicamente af y ar. Hay 1.204 ondas, en
orden de cohortes de LP5, con 30 pedidos literales, 80 variantes,
112 pedidos distintos y 982 controles. Hay seis apagados literales de la
luz. Los paquetes parciales de dos o tres lotes permiten comprobar el
lector y el coste. Carecen del conjunto de controles y nunca pueden
cumplir el protocolo. Conservar en todo caso las ondas sin entrega y las
ausencias de texto. No abrir un recorte por tener la misma duración que
otro. Identificar en la pista del simulador la primera publicación por sus
límites y SHA-256 f32le, asociar el RPC correcto, no usar transcripciones
del reintento ni concatenar segmentos. Verificar la cobertura de inicio
y final de forma independiente de la decisión. Volver a extraer cada
recorte en memoria. Autenticar también la agenda completa antes y después.

Comparar cada par de sentidos sin resolver diferencias por votación.
Para el lector en CPU respetar el contrato de [WN13-R](LITERAL_DELIVERY_RUN.md)
con modelo y vocabulario fijos. Registrar preparación, tiempo por voto
p50, p95, p99 y máximo, fuera de presupuesto, RSS y consumo del proceso
por separado de la extracción. No persistir PCM ni el texto de entrada.
Registrar sólo decisiones, contadores, huellas, versiones y procedencia.

## Criterios de descarte

Una única primera oportunidad por onda. Para acertar exigir el sentido y
el objeto literales y cobertura íntegra. Medir por banco, sentido y clase
los aciertos conservados, ganados y perdidos, omisiones, votos sin cobertura,
errores de sentido y objeto, cualquier propuesta en controles y en pedidos
no literales. Separar falta de publicación, de ventana localizable, de
tamaño admisible y de primera lectura. No permitir que una mejora de texto
se presente como una acción correcta.

Exigir al menos un apagado local literal completo recuperado, mejora neta
de aciertos completos y ninguna pérdida por cada banco, brazo y sentido.
Descartar ante cualquier exposición, inversión, destino equivocado, falta
de cobertura en una propuesta, deriva de orden o inventario incompleto.
Si cambia la primera publicación, la transcripción, el voto o la decisión
por onda entre recorridos, declarar esa variación. No ajustar la regla
con sus resultados. Una ganancia no prueba una tasa doméstica de acierto.
