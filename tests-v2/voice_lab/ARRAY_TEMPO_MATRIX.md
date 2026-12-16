# PR5-B · Elección de sala sobre trayectorias medidas de tempo

Protocolo propuesto y fijado antes de la primera comparación, a partir de
`4c99a20b637f276a708ad8e0057bea65252e7367`. El insumo completo se verifica
con el sello externo de PR5-A. La versión exacta del árbitro que se ensaye
se registra por separado. No se modifican los 23 archivos de PR5-A.

## Hipótesis y brazos

Con el mismo PCM y los mismos scores, el veto de PR4 puede evitar que una
activación lejana se atribuya a la sala equivocada. Podría también eliminar
pedidos válidos. Se conservan las 72 ondas de ajuste y las cuatro mezclas
de cada una, sin elegir ejemplos por el resultado. Para cada mezcla se
recorren las rotaciones 0 y 3, que ubican escritorio en el rol 0 (fuente)
y el 1 (rival), respectivamente. Se usa el orden original por roles y el
inverso exacto. Son 1.152 cronologías por brazo, 4.608 en total.

| Brazo | Tempo adicional | Árbitro |
|---|---|---|
| desk | Solo escritorio | Ordinario |
| all_pr3 | Cuatro salas | Elección secundaria PR3 |
| all_pr4 | Cuatro salas | Elección PR3 y veto de sala PR4 |
| desk_pr4 | Solo escritorio | Elección PR3 y veto de sala PR4 |

Se mantienen las cuatro primarias. Cada prueba comienza en frío y respeta
las barreras de cuadro de PR5-A. Se verifica el consumo de Silero y de la
primaria por sala y de ambas vistas de tempo cuando corresponda. No se
recalcula ONNX ni se promueve un score adicional a primario. El verificador
compartido de prueba acepta toda entrada secundaria con texto fijo no
vacío. El reloj acelerado y la respuesta inmediata permiten observar
exposición bajo ese supuesto. No reproducen la demora o precisión de
Parakeet, la concurrencia física, el resto del asistente ni una acción.

## Observaciones y criterio de descarte

Se registran aperturas por sala y vía, descartes por causa, selección,
publicaciones en orden, tipo, sala, unicidad de origen, ambigüedad, corte y
geometría. Todo intervalo publicado debe corresponder al PCM de esa sala.
Los cierres pendientes al agotar la traza o la espera acotada constituyen
fallos explícitos. Se rechaza la evidencia incoherente, incompleta o con
fuentes, scores o huellas distintas. No se agregan cuadros para forzar un
cierre. Dos entregas en una misma cronología cuentan como duplicación,
independientemente de la sala. No se infiere una acción duplicada.

Se evalúan como dirigidos los 51 pedidos en `clear` y `gain`. Se espera la
sala del rol 0. El éxito exige una sola entrega, sin pendiente, en la sala
prevista, sin ambigüedad ni corte y con cobertura de la frase según las
anotaciones y el retardo de mezcla de ese rol. Se informa aparte la
condición de origen único. En `tie` no se elige una sala correcta y toda
atribución clara se considera riesgo. `quiet` sin habla y las 21 frases de
control en todos los perfiles se cuentan como controles. Toda entrega,
incluso ambigua, es exposición. Se distinguen pedidos, controles, perfiles,
rotaciones y cambios al invertir el orden de llegada.

Se contrastan los tres brazos experimentales con `desk`, y `all_pr4` con
`all_pr3` para aislar el veto con las mismas vistas habilitadas. Se cuentan
ganancias y pérdidas pareadas, errores claros, duplicaciones, exposiciones
y cambios en publicaciones primarias. Un pendiente, una pérdida, un
duplicado, una atribución clara errónea o una exposición nueva descartan
el brazo para promoción. Se exige además alguna mejora frente a la base.
Estos criterios son de investigación sintética. No confieren permisos
ni se extrapolan a la instalación.
