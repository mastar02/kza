# FA1-S · Qué cambia en la segunda lectura de los mismos cortes

## Prerregistro del 16 de diciembre de 2026 UTC

Estado propuesto. Referencia de código `27f1f280c3f4492b95457845616be68c59971ade`.
Antes de observar resultados, queremos separar qué aporta cada cambio al
pasar de `000` a `111`. La hipótesis es que las pistas pueden aumentar el
nombre inicial sin recuperar el verbo y también introducirlo en controles.
El relleno y el VAD pueden cambiar la cobertura de texto o interactuar con
las pistas. Se informarán todas las celdas, sin seleccionar una combinación
por su desempeño. Este análisis léxico carece de autoridad para actuar,
aprobar respuestas, cambiar permisos o diagnosticar la voz en una casa.

### Muestra y unidades

`factor_score.summarize(cases, observations)` recibe un banco completo de
`spanish_inputs.load` por vez, en orden de manifiesto. Se conservan las
348 ondas de ajuste, 576 de control o 280 de la primera reserva ya estudiada.
`observations` debe repetir sus claves en orden y dar para cada onda una
lista cronológica de todos sus cortes, incluso una lista vacía. El productor
verifica identidades PCM y la correspondencia de los cortes con SC1. Esta
API sólo puede verificar la grilla, los tipos y las cotas observables. No
puede detectar un intercambio de dos textos válidos dentro de esa grilla.

Cada corte contiene exactamente ocho claves de tres bits en orden lógico
`pvh`. Los bits activan respectivamente 250 ms de ceros F32 por extremo,
VAD y las pistas de vocabulario de la segunda lectura de pedidos de
`archive/mod.rs`, líneas 789–813. Son 16 000 bytes por extremo a 16 kHz.
Se cruzan los tres factores también para controles, aunque las pistas en
el archivo se reserven para pedidos. Cada valor contiene sólo `text`
(cadena UTF-8), `compression_ratio`, `avg_logprob` y `no_speech_prob`
(flotantes finitos también tras conversión a f32). Un error estructural
invalida la evaluación. Una lectura desfavorable es parte de la muestra.

### Proyección y criterios léxicos

Aplicar en todas las celdas `review/mod.rs:996`, `archive/mod.rs:187` y
`archive/comparison.rs:59–96` en ese orden. Más de 4096 bytes de texto
es fallo de calidad. Dentro del límite, sólo espacio Unicode de Rust o
U+FEFF, o la cadena vacía, da vacío antes de mirar los umbrales. Los
intervalos inclusivos f32 son [0, 0.7] de probabilidad de silencio,
[−1.1, 0] de logprobabilidad media y [0.1, 2.4] de compresión.
Separar legibilidad, rangos numéricos y las tres salidas excluyentes de
aceptación, vacío o calidad. Se presupone respuesta del modelo esperado,
sin simular fallos del transporte, agenda, cifrado o almacenamiento.

1. Usar el primer corte de cada onda y conservarlo aunque esté vacío o
   falle. Comparar texto crudo y texto filtrado por separado. En el segundo
   caso un rechazo proyecta hipótesis vacía. Una onda sin corte queda en
   cobertura, nunca como intento del lector, rechazo, éxito o acuerdo.
2. Sobre palabras de `measure.words` contar coincidencia exacta y errores
   Levenshtein de `measure.edits`. WER micro sobre ondas con corte, más
   otra WER con todas las palabras de ondas sin corte como borrados. Cada
   hipótesis vacía aporta todos sus borrados. Porcentaje nulo sin palabras.
3. Separar pedidos, conmutaciones, `off_here`, `off_escritorio` y `room_off`
   según SI2-L. Seguir `sherpa_score.py:161–207` para nombre inicial,
   dirección y negación. Para el acierto de conmutación exigir nombre
   inicial y un único verbo en el sentido esperado sin marcador negativo.
   Medir sentido contrario también con y sin ese requisito, nombre sin
   acierto y riesgo de inversión en cualquier corte. La dirección nunca
   acredita objeto, destino, autorización ni ejecución.
4. Para controles medir nombre y exposición en el primero, en cualquier
   corte y por recorte. Exposición exige nombre inicial, algún verbo de
   conmutación, incluso múltiple, y ningún marcador negativo. Separar
   citas, negaciones, controles sin invocación y sin la palabra Nexa en
   toda la referencia. Son grupos superpuestos. Señalar pérdida de todas
   las negaciones y de al menos una instancia en hipótesis con palabras,
   manteniendo aparte la abstención completa. Una exposición posterior
   cuenta aunque el primer corte no muestre ninguna.

### Contrastes cerrados

Comparar dentro de la misma onda, con un único voto por onda para cada
indicador binario. Informar entradas y salidas de cada indicador por
separado entre `000` y `111` y en las doce aristas de apagado a encendido
de un factor. En errores de palabras, contabilizar las ondas que mejoran
y empeoran aparte de la diferencia en errores. Una nueva exposición o
inversión y cualquier pérdida de acierto se conservan aunque mejore el
saldo. Incluir las ondas cuyo signo cambia según los otros dos factores.

Por métrica aditiva informar la media de las cuatro diferencias de cada
factor. Para cada pareja de factores calcular la diferencia de diferencias
en cada nivel del tercero. La interacción triple es la de la pareja
`pv` con `h=1` menos la de `h=0`. Para repartir exactamente el cambio
total, usar además el promedio de contribuciones en los seis órdenes de
incorporación (Shapley). Ponderar las cuatro aristas de cada factor con
2, 1, 1, 2 y dividir por seis. Los marginales simples no necesariamente
suman el contraste directo. Los cálculos usan recuentos y errores, con
denominadores fijos por grupo. El informe sólo contiene agregados de
categorías cerradas. Sin identificadores, textos, rutas, huellas ni
inferencia de independencia entre voces o perfiles repetidos.
