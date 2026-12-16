# PR7 · Selección de sala cuando el ruido y la voz tienen ganancias distintas

Estado propuesto. Protocolo anterior a la ejecución y a la implementación
en `e4e3eeff0f8bbfbddd23b65d12de1d862455d29a`. Laboratorio exclusivamente
sintético. Ningún resultado habilita dispositivos, cambios de umbral ni
la adopción de una política de sala.

## Pregunta y diseño

La mezcla `gain` de PR5-A eleva a la vez la voz y el fondo agregado de
un micrófono lejano. El requisito absoluto de PR4 puede vetar la fuente
próxima y la comparación relativa de PR6-D puede favorecerla si el piso
covaría con la ganancia. Queremos saber si ese resultado se sostiene
cuando cambia sólo el nivel de ruido agregado. Una señal más intensa o un
cruce más temprano no cambian la sala de procedencia de la orden original.

Se toman las 72 fuentes de ajuste de PR5-A, en su orden registrado, con tres
voces y 24 textos por voz. Son 51 pedidos dirigidos y 21 controles. Para cada
fuente se fija el índice original `4 × i + 1` del perfil `gain`, su mezcla,
retardos, semillas, signos por muestra y orden de llegada. El rol 0 sigue
siendo el origen de los pedidos dirigidos. Los controles carecen de destino.
No se interpretan órdenes ni se eliminan casos según detecciones previas.

El orden del cuadro es el de PR5-B, directo e inverso. La rotación es
`3 × ((i + floor(i/24)) mod 2)` para el índice de fuente `i` desde cero.
Así cada voz aporta 12 fuentes por rotación y cada texto aparece con ambos
orígenes físicos al cambiar la voz. Cada fuente conserva esa rotación en todos
sus pares. Permite cotejar el control con PR5-B. No se prueba la invariancia
de cada fuente a la rotación ni se cubren las otras dos salas como origen.
Los cuatro micrófonos participan. Se usan ambos órdenes en la misma sala,
una comprobación que se perdería al rotar e invertir a la vez.

## Intervención

Se conservan los retardos en cuadros `[0,1,2,1]`, ganancias de canal
`g = [0,55  1,95  1,10  1,00]` y atenuaciones de voz
`s = [1,00  0,47  0,27  0,15]`. Cada muestra se calcula en f32 como
`g × (x × s + signo × (amplitud / g))`. Se comprueba la amplitud efectiva
a señal nula, la ausencia de recorte y la igualdad bit a bit del control con
el mezclador original. No se quita el posible fondo propio de la fuente.

| Perfil | Magnitud agregada tras la ganancia por rol, en milésimos |
| --- | --- |
| `gain` | 1,1 · 3,9 · 2,2 · 2,0, igual a PR5-A |
| `flat` | 2,0 · 2,0 · 2,0 · 2,0 |
| `swap` | 3,9 · 1,1 · 2,2 · 2,0, permuta de los dos primeros |

Se mantienen las vistas primarias y de tempo de las cuatro salas. Se exige
Silero y WakeBank reales en CPU, reinicio entre mezclas, una inferencia por
PCM distinto y validación íntegra del control contra las trayectorias de
PR5-A. Se reutilizan los lanzadores de las salas y las guardas de PR6.
R usa PR4 y D suprime únicamente la ventaja absoluta del veto de sala.
Se ejecuta R antes de D en orden directo y D antes de R en el inverso.
El verificador sintético siempre aprueba para medir el peor alcance potencial.
Son 216 escenas, 432 pares R/D y 864 cronologías, con 102 presentaciones
de pedidos y 42 de controles por perfil y brazo. Las réplicas no son
observaciones independientes.

## Medición y falsación

Se fijan los sellos de PR5-A y PR5-B de `ARRAY_CONTRAST.md`. Las mezclas
nuevas requieren huellas independientes y trazas completas. Se cotejan las
identidades de PCM que deben permanecer iguales. Cada consulta al veto
mantiene sus dos decisiones simultáneas. Se exige contabilidad completa
de todos los casos, incluso sin activación. Un error de procedencia, de
orden, de identidad del control o de integridad invalida la comparación.

* Por fuente y rol se miden los cruces nuevos, perdidos o desplazados del
  primario, de ambas vistas de tempo, del máximo extra y del VAD en sus
  respectivos relojes. Se cuentan una vez, sin multiplicar por las políticas
  y el orden de entrega. También se comparan las aperturas efectivas.
* Sobre la misma fuente, rotación y orden se compara D con R en cada
  perfil y cada política con su propio control `gain`. Se distinguen
  aperturas, consultas al verificador, vetos, publicaciones, sala y orden.
  Se conserva el criterio de acierto íntegro de PR5-B, los cortes y las
  exposiciones de controles, incluso cambios hacia una sala más clara.
  Se registra si R en `gain` reproduce `all_pr4` de PR5-B.
* Para cada acierto de D en el control, se comprueba su conservación
  individual en `flat` y `swap`. Se desglosan las pérdidas con y sin
  cambios de apertura y los destinos claros erróneos. Una caída conjunta
  de las dos políticas y una diferencia entre ellas se informan por separado.

Bloquean una conclusión favorable las diferencias con la referencia de
control, las pérdidas de aciertos, los cambios primarios entre brazos,
pendientes, duplicados, salas claras erróneas, exposiciones adicionales,
ganancias parciales o nuevos cambios de sala clara con el orden. Una
ventaja de D exige ganancias sobre R en los tres perfiles sin regresiones.
Toda ampliación del alcance se informa por separado. El ensayo es una
prueba de sensibilidad. No mide el ruido doméstico, las características
de los dispositivos ni el funcionamiento de reconocimiento y permisos.
