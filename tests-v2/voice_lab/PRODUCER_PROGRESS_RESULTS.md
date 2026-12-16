# Resultados del cierre por avance de productores

**Experimento local, 16 de diciembre de 2026 UTC. Sin promoción.**
El [protocolo sellado](PRODUCER_PROGRESS.md) se reprodujo en Linux con el
árbol `0929dbd657eb448f176364066a6f85d7b24ca714`. El cierre por avance evitó
asignaciones claras erróneas en los guiones ensayados. También dejó sin
selección entre 3.768 y 7.288 grabaciones esperadas, según el presupuesto.
El temporizador solo conservó más grabaciones, pero eligió aun sin prueba
completa. Ninguno de los dos es el árbitro de producción.

Todos los tiempos, mensajes y niveles son sintéticos. La simulación no
leyó audio, no transcribió, no invocó servicios y no concedió permisos de
acción. Mide la decisión sobre resúmenes inventados y el costo de esperar
en los guiones. El resultado `consistent_on_simulation` solo se refiere a
ese contrato.

## Disponibilidad y costo de abstenerse

Se evaluaron 14.168 entregas por presupuesto en ambas políticas. Los
42.504 pares totales reutilizan 17 escenas. Los presupuestos y las
permutaciones no aportan voces ni observaciones domésticas adicionales.
La prueba completa exige conocer los cierres, las bajas y el avance de
cada productor vivo más allá del mayor final posible. Una entrega justo
en el límite queda fuera de plazo.

| Presupuesto | Prueba a tiempo | Prueba tardía | Sin prueba final | Canceladas | Sin primer cierre |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 3.876 | 6.984 | 1.484 | 864 | 960 |
| 160 ms | 6.172 | 4.688 | 1.484 | 864 | 960 |
| 320 ms | 8.564 | 2.296 | 1.484 | 864 | 960 |

Hay 10.288 filas por presupuesto con una grabación prevista por la escena,
incluidas fallas de transporte y cancelaciones. Algunas de las restantes
tienen todos los datos a tiempo pero exigen abstención por falta de voz,
rechazo o solapamiento incierto. Se contabilizaron ambos grupos.

| Presupuesto | Grabaciones esperadas con prueba a tiempo | Coincidencias exactas por avance | Esperadas sin selección por avance | Conservadas sobre 10.288 |
| --- | ---: | ---: | ---: | ---: |
| 80 ms | 3.000 | 3.000 | 7.288 | 29,16 % |
| 160 ms | 4.712 | 4.712 | 5.576 | 45,80 % |
| 320 ms | 6.520 | 6.520 | 3.768 | 63,37 % |

La coincidencia exacta exige puerto, claridad y condición de relevo.
Ambas políticas coincidieron en todas las oportunidades con prueba
suficiente a tiempo. El contraste decisivo ocurre cuando falta prueba.
Los porcentajes de conservación dependen de la frecuencia deliberada de
averías en este diseño. No estiman la cobertura de una casa.

## Selecciones y errores

Una selección es una referencia a una grabación simulada. Un relevo
ocurre tras la pérdida explícita de un productor y queda dudoso. Una
asignación clara errónea incluye marcar como clara una escena que no lo
permite, incluso si el puerto coincide. Una selección sin prueba puede
acertar por casualidad. Esas categorías se solapan.

| Política | ms | Selecciones | Abstenciones | Dudosas | Relevos | Claras erróneas | Sin prueba | Claras sin prueba |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Avance | 80 | 3.000 | 11.168 | 2.304 | 576 | 0 | 0 | 0 |
| Temporizador | 80 | 9.148 | 5.020 | 5.880 | 1.920 | 1.206 | 6.148 | 2.572 |
| Avance | 160 | 4.712 | 9.456 | 3.552 | 960 | 0 | 0 | 0 |
| Temporizador | 160 | 9.144 | 5.024 | 6.160 | 1.920 | 804 | 4.432 | 1.824 |
| Avance | 320 | 6.520 | 7.648 | 4.800 | 1.344 | 0 | 0 | 0 |
| Temporizador | 320 | 9.332 | 4.836 | 6.440 | 1.920 | 402 | 2.812 | 1.172 |

- A 80, 160 y 320 ms, respectivamente, el avance se abstuvo en 9.332,
  7.036 y 4.644 filas tardías, incompletas o canceladas. No seleccionó
  grabaciones equivocadas. El temporizador seleccionó 1.302, 868 y 434
  grabaciones equivocadas.
- En el control de cuatro productores con el líder fuerte retenido en cola,
  hubo 288, 192 y 96 casos en los que el temporizador dio claridad a un
  rival débil y el avance se abstuvo. En `hold96`, sin rotación y con
  80 ms, ese rival fue el puerto 1. Con 160 ms de margen el avance obtuvo
  al líder del puerto 0 a los 96 ms.
- Los dos brazos tuvieron cero diferencias entre órdenes en los 672
  grupos comparables de cada presupuesto, cero publicaciones múltiples,
  cero decisiones repetidas y cero decisiones posteriores al plazo.
  **La estabilidad frente al orden por sí sola no detectó los errores
  del temporizador.** La referencia independiente y el control de cola
  fueron necesarios.

## Espera simulada tras la primera entrega de cierre

Los valores son p50, p95 y p99 en milisegundos por rango más próximo.
En cada brazo hubo 13.112 filas con espera definida. Se excluyeron las
960 sin primer cierre y las 96 canceladas antes de esa entrega. Siguen
en los denominadores anteriores.

| Política | Presupuesto | Todas | Selección | Abstención |
| --- | ---: | ---: | ---: | ---: |
| Avance | 80 | 80 / 80 / 80 | 40 / 67 / 67 | 80 / 80 / 80 |
| Temporizador | 80 | 80 / 80 / 80 | 80 / 80 / 80 | 80 / 80 / 80 |
| Avance | 160 | 96 / 160 / 160 | 67 / 96 / 96 | 160 / 160 / 160 |
| Temporizador | 160 | 160 / 160 / 160 | 160 / 160 / 160 | 160 / 160 / 160 |
| Avance | 320 | 96 / 320 / 320 | 80 / 208 / 280 | 320 / 320 / 320 |
| Temporizador | 320 | 320 / 320 / 320 | 320 / 320 / 320 | 320 / 320 / 320 |

En `one_detection` con `hold400`, el primer cierre llega en el instante
simulado 1.399 y la prueba llega en 1.400. Contar 1 ms de espera excluye
toda la demora previa del único productor. No se midió la latencia desde
el fin de la voz ni hasta una respuesta audible.

## Consecuencias para una posible prueba en sombra

**Propuesta sin implementar.** Los resultados no justifican elegir un
presupuesto de producción ni reemplazar el árbitro actual. Antes de una
prueba en sombra habría que verificar las siguientes condiciones.

1. **Definir qué inicio se certifica.** En la base del experimento,
   [la captura](../../crates/nexa-audiod/src/runtime.rs#L68) conserva 15
   cuadros previos y puede consultar hasta 24. Son 1.200 y 1.920 ms a
   80 ms por cuadro. La hora del [alta del detector](../../crates/nexa-audiod/src/runtime.rs#L2542)
   puede ser posterior al comienzo del PCM conservado. Si el avance se
   refiere a este último, un disparo futuro puede retrotraerse más de
   320 ms. Medir ambos límites sin cortar el prefijo.
2. **Conservar el alcance de deduplicación vigente.** El
   [árbitro](../../crates/nexa-audiod/src/arbiter.rs#L899) también agrupa
   por proximidad de inicios dentro de 1.500 ms. Para intervalos breves,
   esperar solo hasta el mayor final no excluye una futura candidatura
   dentro de esa ventana. Calcular en paralelo el corte mínimo que
   protege las dos condiciones y contabilizar en cuántos casos excede
   cada presupuesto. No acortar la protección para mejorar cobertura.
3. **Separar captura, inferencia y confirmación.** Una lectura ALSA no
   certifica el procesamiento de todas las muestras previas. Se necesita
   una cota monotónica por origen y generación, limitada por la grabación
   abierta más antigua y por los prefijos aún pendientes de inferencia.
   Medir los retrasos de lectura, cola, detección y cierre por separado.
   [La cota de privacidad](../../crates/nexa-audiod/src/hw/alsa.rs#L289)
   y [la marca posterior a inferencia](../../crates/nexa-audiod/src/runtime.rs#L2170)
   conservan su propósito. Ninguna prueba la sincronía de las placas.
4. **Invalidar sin esperar a una cola bloqueada.** El modelo supone
   cancelación visible antes de decidir, continuidad de secuencia y
   una generación nueva en cada reapertura. Una implementación debería
   demostrar esa garantía ante desborde, cambio de época, reproducción,
   pausa y desconexión. También haría falta un límite de vida antes
   del primer cierre. El presupuesto ensayado empieza después.
5. **Medir exclusivamente en paralelo.** El observador debería limitarse
   a metadatos efímeros y agregados, con memoria acotada y sin bloquear
   captura, publicar grabaciones ni modificar permisos. Medir desacuerdos
   contra la ruta normal, salas sin prueba, reentregas, pérdidas, costo
   de recursos y espera desde el origen. Separar la ausencia de prueba
   de la ausencia de habla. Una sobrecarga del observador debe invalidar
   su propia evaluación.

El control de indistinguibilidad asigna al mismo resumen dos posibles
explicaciones, una fuente con reflejos o dos solicitudes superpuestas.
El resultado del modelo es idéntico por construcción. La energía, la
confianza y el progreso no resuelven esa ambigüedad semántica. Aun una
clasificación acústica clara carece de autoridad para actuar.

El control anterior repite el mismo mensaje de entrada. El
[contraejemplo de dos escenas](SUMMARY_COLLISION.md) construye trazas
distintas y verifica la igualdad del resumen que consume el modelo.
Permite distinguir esta limitación de una mera prueba de determinismo.

## Evidencia y repetición

Usar exactamente el árbol de ejecución y los comandos de
[reproducción](PRODUCER_PROGRESS.md#reproducción). En Linux se verificaron
de nuevo todas las filas y el informe, con 56 pruebas locales en Linux y
otras 56 en Mac. Las huellas SHA-256 son las siguientes.

- Plan `f3746e2cede1c2bdbe47be608406941426a5f5fde636dfbe0c10e2fa7403a5f9`.
- Observaciones `bb700a489b08bd3f4e1401028f13d8b74524203bcc81053a7cbe491ca034fd46`.
- Informe verificado `a7f5e91c43df4e04ef957c10c3646bc317c80aec7020a4beaca32370b711549c`.
- Extracto agregado revisado `00187e3db5ebe61825efd45f8363eff7f9bb7aa92bf08d854a501ac8986e4a0d`.
