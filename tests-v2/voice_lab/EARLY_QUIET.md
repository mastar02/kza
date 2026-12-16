# LP6 · Salida temprana de una escucha que nació en silencio

## Prerregistro del 16 de diciembre de 2026 UTC

**Estado propuesto.** En [LP5](ONSET_READS.md) las 12 solicitudes con dos
entregas corresponden a una pausa entre el nombre y el cuerpo. El pulso
artificial se ubicó 30 cuadros antes del comienzo anotado. El primer
recorte se cerró al terminar el cuadro 104. Un nuevo cruce en el 105 abrió
otra captura sin el nombre completo. No juntar recortes ni completar la
primera orden con una frase posterior. Comprobar si es posible liberar
el micrófono antes de la primera sílaba.

### Cambio experimental

Solo para un commit de laboratorio con `voice-lab` y fuera de la release.
Comparar la versión B de [LP4](ONSET_PRESSURE.md) con una única variante C.
La diferencia permitida es cerrar por falta de voz al llegar al vigésimo
cuadro después del cruce, 1.600 ms, si la escucha primaria sigue abierta y
el seguimiento de LP3 confirma nivel y actividad bajos, sin discontinuidad.
Este tiempo, menor que los 2.500 ms habituales, deja aproximadamente un
segundo para recuperar el prefijo antes de las pruebas con pulso 31 o 32.

- Exigir el estado de escucha de LP3. Activación inicial y los veinte
  cuadros contiguos con RMS positivo hasta 0,004 inclusive y actividad
  de voz en [0, 0,2). Sin cuadros de voz en el prefijo normal de memoria
  completa, reproducción, seguimiento, otra entrega, origen perdido ni
  veto de recorte heredado. La prueba no exige que el RMS de todo el
  prefijo anterior haya sido bajo.
- Solo se permite pasar de escucha a rechazo. Mantener el cierre por
  nivel, el tiempo máximo, los estados de disputa, la devolución al
  detector y las condiciones del siguiente cruce. Rechazar también cuenta
  como un intento ante el control de actividad. No conservar audio de
  la captura descartada ni completar una orden con otra. Un nuevo cruce
  tiene que sostenerse por sí solo.

### Contraste

Repetir desde cero los 1.204 WAV de LP4 en el orden fijado, usando las
mismas entradas crudas y el mismo ejecutor de sala. No alterar LP1 ni
el cálculo de posiciones. Registrar la revisión y árbol de la variante.
Usar la referencia B con SHA-256
`47a2268ba4d7902697801383b88dc60a84ab2f43bfa94deface4c2a41bd399af`.
La primera divergencia temporal de cada ejecución afectada debe ser el
rechazo anticipado a exactamente veinte cuadros de una apertura real del
simulador. Comprobar continuidad de los puntajes y niveles. El primer y
último recorrido sin pulso deben seguir siendo idénticos entre sí.

Medir en toda la grilla, en las ejecuciones sin pulso y en LP5, la
cobertura íntegra por una sola publicación sin marca, los cambios de
texto potencialmente expuesto, el comienzo y final perdidos, la cantidad
de órdenes fragmentadas y el tiempo hasta liberar la captura. Separar
cambios de publicación de cambios en la detección. Desglosar por banco,
consultas, encendido, apagado, otros pedidos y controles. Las posiciones
de un mismo WAV son ensayos asociados. No conceder crédito por mantener
varios fragmentos de una misma orden.

No considerar para el servicio si se pierde una solicitud completa, si
aparecen nuevos controles publicados o exposiciones antes recortadas, si
aumentan los envíos múltiples o si se altera un primer cierre sin
evidencia de silencio. Incluso un resultado enteramente favorable exige
pruebas de interpretación, recuperación, colas, salas en competencia y
validación independiente. Una ausencia de voz larga puede corresponder
a una pausa intencional. Una activación sintética no determina la tasa
de este problema en la casa. Retirar el cambio experimental de la rama de
integración y comprobar que el código activo queda idéntico al anterior.

## Instrucciones de reproducción y lectura

Desde la raíz del checkout limpio, con `L` como raíz absoluta y canónica
del laboratorio externo a Git, conservar el plan LP1 y los dos JSONL
originales. El comparador consulta los objetos Git históricos de B
(`f5483df8bf638e03884db476223111bfff40b7aa`) y C
(`cfe9cd9540adb94900b4a4fc747139339902a129`). Comprueba las dos cabeceras,
incluido el árbol de audio `49c08289442dbc9a60ec2ffa5f1e232c7bc7815b`
de C. Funciona desde una revisión posterior con el runtime restituido,
siempre que estén disponibles esos objetos y se mantengan las herramientas
selladas del análisis.

```sh
SHA_B=47a2268ba4d7902697801383b88dc60a84ab2f43bfa94deface4c2a41bd399af
SHA_C=e4b1729dfc44314d11bd64059afdbb8e55040d4223474ab7223d215afcf3c06d
python -B tests-v2/voice_lab/early_quiet.py "$L" "$L/rc33lp2/plan.json" \
  --b "$L/rc37lp4b1/B.jsonl" "$SHA_B" \
  --c "$L/rc38lp6r1/C.jsonl" "$SHA_C" --report "$L/rc38lp6s1.json"
```

El primer uso crea el informe sin sobrescribir. Guardar el valor de
`sha256` impreso en `SR` y repetir el mismo comando con `--verify "$SR"`
para contrastar todos los bytes. Los errores de evidencia interrumpen el
análisis. Un informe válido puede contener vetos y nunca autoriza producción.

* `groups` y `banks` separan el total, pedidos, acciones, hora/estado/tiempo,
  encendido, apagado, otros pedidos y controles. Los dos sentidos incluyen
  las órdenes de habitación. Color, intensidad y aclaraciones van en
  `other_requests`. No sumar grupos que se superponen.
* `grid` cuenta una vez el recorrido sin pulso (`control`) y cada pulso
  físico distinto (`pressure`). La réplica se valida aparte. `lp5`
  identifica los 37 recorridos con dos publicaciones en B sobre 30 ondas.
  Los contadores por posición incluyen los alias de ambas referencias.
  `n` cuenta recorridos y `waves` ondas, con `waves_*` para casos en que
  el indicador se cumple al menos una vez en la misma onda.
* `before_*` corresponde a B y `after_*` a C. `complete` exige una sola
  entrega íntegra sin marca. Las pérdidas de inicio y fin en muestras se
  miden sobre la primera publicación como en LP1. `fragmented` cuenta
  recorridos con más de un recorte que toca la frase. Los cambios de
  detección, publicación, PCM y PCM sin marca se informan por separado.
  La comparación del PCM sólo mide la posibilidad de un texto diferente.
* `first_release_ms` acumula tiempos de la primera captura observada desde
  su apertura, con denominador `first_closed`. `paired_saved_ms` acumula
  la diferencia de tiempos de la primera captura divergente, con denominador
  `paired_releases`. Cada cuadro equivale a 80 ms. Una captura aún abierta
  al final de la onda se cuenta aparte, sin inventar un cierre.
* `vetoes` cuenta por separado pérdidas de pedido completo, publicación de
  un control antes ausente, exposición sin marca de un intervalo que se
  superpone con una entrega marcada de B y aumento de envíos múltiples.
  `control_exposure` conserva además el indicador más amplio de LP1.
  Los contadores omitidos dentro de una celda equivalen a cero.
