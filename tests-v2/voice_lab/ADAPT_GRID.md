# SC2-G · Contraste pareado sobre las ondas enteras

Aplicación propuesta del protocolo [SC2](ADAPT_WINDOW.md) de
`21a153f41818d0617f7668181ffd0a8e381ac0cd`. Se conserva la primera y única
oportunidad de la ventana. El evaluador no ajusta modelos ni márgenes. Los
pesos y su selección quedan congelados fuera de esta función antes del
ensayo. Quedan fuera HF2, la reserva ciega, las grabaciones reales y las
acciones. El resultado no autoriza una promoción.

## Entradas y repetición

`evaluate(root: Path, split: str, observe, reverse: bool) -> dict` recibe la
raíz externa del laboratorio y un único banco entre tune, guard y holdout.
Se verifica el manifiesto contra `ctc_crops.BANKS`, la grilla completa con
`experiment.validate_bank`, la identidad y el formato canónico de cada WAV
y el inventario fijo de P12 con `wake_contrast.fixed_inputs`. Cada señal se
lee desde cero, mono 16 kHz, sin relleno ni recorte. Se suministra al
observador únicamente el vector unidimensional F32 de solo lectura obtenido
dividiendo S16LE por 32768. El orden inverso aplica a las ondas tanto para
P12 como para el observador. No invierte las muestras dentro de una onda.

El observador entrega únicamente `anchor`, `decision` y `margin`. El ancla
es un índice entero desde cero. La decisión consume `anchor + 15` cuadros
de 80 ms. Se exige ancla ausente y decisión ausente cuando no se halló
inicio. Un ancla sin cola suficiente conserva su índice y carece de decisión.
En ambos casos falta el margen y la omisión se queda en el denominador.
Un margen es un float finito cuando hay decisión y sólo dispara si es
estrictamente positivo. El evaluador comprueba tipos y geometría. Rehacer
la inferencia del observador o verificar sus pesos corresponde al lanzador.

P12 aplica `Stream`, `detector` y `scan` desde la primera ventana de doce
cuadros con umbral 0,90 en F32, inclusive. Se conserva su primer cruce,
aunque el máximo posterior sea mayor. `union` dispara al primero disponible.
`intersection` requiere ambos y dispara cuando se conoce el segundo, aunque
los cruces estén alejados. Esta coincidencia sobre la onda completa es un
contraste descriptivo. No prueba que ambas fuentes detecten la misma sílaba.

## Resumen y bloqueos

La salida agrupa por `groups` y repite los grupos por perfil en `profiles`.
Los brazos son `p12`, `adapted`, `union` e `intersection`. Para cada brazo se
cuenta `any` si hubo cruce. El tiempo es el de las muestras consumidas, sin
CPU. Es prematuro hasta `onset` inclusive, oportuno en
`(onset, end + 800 ms]` y tardío después. En controles interesa cualquier
cruce. Se distinguen los que no empiezan con el nombre y los que sí lo
hacen sin ser pedidos. Una cita o una negación puede aparecer en cualquiera
de los dos grupos. Se usan los índices de citas de LL1 y los marcadores
léxicos de SM1. Los apagados se agrupan como en SC1-S.

| Banco | Pedidos | Controles | Sin vocativo | Negados | Citas | off_here | off_escritorio | room_off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tune | 102 | 246 | 234 | 30 | 18 | 6 | 6 | 12 |
| guard | 0 | 576 | 288 | 84 | 108 | 0 | 0 | 0 |
| holdout | 120 | 160 | 80 | 32 | 56 | 8 | 8 | 8 |

Se comparan los mismos casos con P12 antes de agregar. Bloquean una pérdida
oportuna, un cruce nuevo prematuro o tardío en pedidos y toda nueva
exposición en controles. Una exposición con nombre puede detectar el
vocativo correcto aunque no sea un pedido. Se exige ganancia neta oportuna
de apagados en los bancos que contienen apagados. Guard sólo permite
contrastar controles. Se exige además ganancia neta de pedidos fuera de las
voces de entrenamiento en holdout. Un saldo favorable no borra pérdidas
individuales. La combinación de bancos debe acumular todos los bloqueos del
mismo brazo y exigir los tres bancos. Ningún resultado aislado basta.

La huella `results_sha256` cubre cada onda en orden del manifiesto, con
huella del WAV, cruce, máximo y serie de puntajes de P12, ancla, momento de
decisión y margen de la ventana, incluidas las omisiones. La identidad no
incluye relojes del proceso ni el sentido del recorrido. El lanzador debe
exigir igualdad del resultado completo en una segunda ejecución independiente
en orden inverso. No se devuelven textos, identificadores de casos ni
serializaciones de señales. Estos bancos sintéticos ya se usaron en ensayos
anteriores y sus voces y perfiles se repiten.

## Lectura del resultado

En `groups[nombre]` y `profiles[perfil][nombre]`, `n` es el denominador
del grupo. `window` distingue la ausencia de ancla, la cola insuficiente y
las decisiones posibles. `paired` distingue ambos cruces, ninguno y los
dos casos exclusivos. `delta_ms` mide la diferencia de tiempo de señal de
la ventana menos P12 entre los pares con ambos cruces. `both_timely` exige
que los dos hayan sido oportunos por separado. Cada brazo informa conteos,
incluidos `timely_gained`, `timely_lost`, `any_added` y `any_removed`
respecto de P12. Las latencias `timely_from_onset_ms` incluyen sólo los
cruces oportunos. Un denominador cero deja los percentiles en null.

`blockers[arm]` informa todos los motivos del banco para cada alternativa.
Un conjunto vacío en guard no prueba una mejora en pedidos. Los controles
con nombre se cuentan en `named_nonorders` y los restantes en `unnamed`.
Los subconjuntos `negated` y `quotes` pueden solaparse. La cantidad de
exposiciones cuenta ondas con algún cruce y no equivale a una tasa por hora
ni a órdenes ejecutadas.
