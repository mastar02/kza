# FT104-X · Atribución de descartes en el banco VD54

## Qué pregunta se puede responder

En la repetición FT97-X hubo 18 diferencias entre 944 pares de ondas.
No hay una traza de descartes de esas corridas. El ensayo instrumentado
permite identificar los motivos en una repetición nueva y decidir si el
mismo patrón vuelve a aparecer. No reconstruye el motivo de una emisión
histórica. Se mantienen bloqueados los resultados de FT97-X con diferencias.

## Insumos y orden

Usar sólo las entradas sintéticas de VD54 validadas por FT97. Conservar
las 240 posiciones y las cuatro ausencias originales. La captura es el
ejecutable de prueba de `5d026945`, derivado de FT97-N. El lanzador
verifica checkout, binario, lista de modelos y línea de comandos. No se
instala en producción. Ejecutar el ensayo nativo `synthetic_capture` en un
hilo, con `--ignored --exact` y `--nocapture`. Habilitar
`FT104_DROP_RECEIPT=1` en los cuatro procesos. A deja desactivado el
cambio de FT97-N y B fija `NEXA_LAB_FT97_N=1`.

| Archivo | Rama | Dirección |
| --- | --- | --- |
| af | A | directa |
| bf | B | directa |
| br | B | inversa |
| ar | A | inversa |

Cada proceso produce 472 filas en orden de envío. El lanzador guarda el
JSONL y el log combinado por separado, verifica la copia y conserva sus
dos SHA-256 externos antes del proceso siguiente. El log puede contener
sólo stderr si el lanzador comprueba por separado que la prueba es la
correcta y terminó bien. Un log sin nombre de prueba necesita esa
comprobación. El ordinal y el total descartado por sí solos no vinculan
archivos de dos procesos que tengan los mismos recuentos.

## Reconstrucción y límites

`python -m drop_compare ROOT BASELINE ATTEMPT AF_JSON AF_LOG BF_JSON BF_LOG BR_JSON BR_LOG AR_JSON AR_LOG`
recibe la huella de FT97, el número de ejecución (1 a 4) y las ocho huellas
en orden. En la primera usa `ft104d-vd54`, en las siguientes agrega el
sufijo numérico con guion. Requiere `build` con revisión, espacio, huella
del ejecutable y LF, cuatro archivos `.jsonl` y los cuatro `.log`.
Usar directorios propios de modo 0700 y archivos regulares de modo 0600
fuera del repositorio. El informe se crea en `ft104x-vd54` con el mismo
sufijo que la captura. Repetir con `--verify SHA` fuerza la reconstrucción
antes de aceptar ese resultado.

El lector empareja por ordinal antes de invertir, sin elegir el resultado
favorable. Evalúa las dos copias de cada posición en cada pasada, ambas
direcciones para cada copia y las dos A frente a la primera copia nativa
de FT97. Compara el contenido completo salvo identidad del alias y los
tres campos de tiempo definidos en VD54. Compara también las causas en
orden, aunque no cambie el total. La referencia sin traza no recibe causas
inferidas. Ante una discrepancia preserva ambas caras, sin texto, y marca
si cambió el detector. La suma de casos discrepantes entre distintos
cruces no representa pedidos únicos. No se compara autorización, ejecución
ni precisión doméstica, y no hay promoción automática.
