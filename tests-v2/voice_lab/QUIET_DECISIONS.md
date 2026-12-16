# QD9-P · Primer intento tras un cruce débil

## Prerregistro del 16 de diciembre de 2026

Estudio sintético de laboratorio. Se conoce la geometría histórica de QD7
antes de fijar estas métricas. Se desconoce el resultado de la casa simulada.
La hipótesis es que recuperar cobertura a distancias 31 y 32 puede recuperar
pedidos en la primera publicación. La recuperación puede ser nula aun con
recortes más largos. Mantener los cinco desplazamientos, los cuatro testigos
y todos los controles. Ningún resultado concede permisos ni prueba una
ejecución física, una causa interna o una tasa de errores en una casa.

### Entrada en memoria

`summarize(cases, events, reads, receipts, files, suggestion=None, *, concurrency=4)`
consume una corrida de `quiet_reads.verified` y una sola condición de la
casa. Los primeros tres argumentos son sus tres primeros retornos y
`files` es `report["files"]`. Para cada versión, `receipts` contiene un
diccionario por tupla (id, ordinal desde cero), en orden de captura como
`reads`. Exigir las mismas 2 a 4 letras minúsculas incluyendo a y b. Cada
escenario usa concurrencia 4 y sugerencia nula, `turn_on` o `turn_off`.
La nula se identifica en el informe como `silent`. Comparar versiones
únicamente dentro del mismo escenario.

El cargador externo verifica archivos, versiones, audio, intervalos y modelos.
Aquí comprobar la grilla canónica QD7, la unión por onda y ordinal, metadatos
y colas, dos lecturas Turbo, SHA256 del JSONL canónico y enlace de cada recibo,
perfil de la casa, esquema y confirmación. Rechazar huecos, sobrantes,
sustituciones y solicitudes de lecturas que falten. Una onda sin publicación
debe estar en el manifiesto y en la captura, con cero lecturas y recibos.

### Unidad y puntuación

Conservar 612 posiciones en orden, incluidas ondas repetidas. En cada uno
de `tone`, `shift` y `floor` hay 100 pedidos, 100 controles hablados y 4
fondos sin frase. Son 204 tríos. Cada fuente hablada aporta 20 posiciones
por condición, con una sola grabación de origen. No combinar los tres
tratamientos para atribuir un acierto ni contar las repeticiones como
locutores independientes.

- Usar la geometría de `quiet_follow_score.geometry`. El primer clip es el
  ordinal cero aunque sólo contenga fondo. `first_full` cubre desde el
  inicio anotado hasta el fin exclusivo. `first_ready` exige además cola
  tranquila y ausencia de prefijo cortado. Los vacíos nunca son íntegros.
- `first_hit` aplica `endpoint_report._legacy_hit` al primer recibo del
  pedido. Debe haber lectura utilizada, admisión local sin fallo, origen
  único y evidencia suficiente. Para la hora exigir la respuesta de
  `measure.correct_reply`. Para luz local y habitación exigir cola tranquila
  verificada, POST en orden y parámetros exactos, destino, operación y
  confirmación de cada efecto con `endpoint_reserve_score._strict_plan`.
  La habitación incluye Cosmos. Publicar la respuesta reproducida aparte.
- Métrica principal `first_full_hit`, conjunción de la cobertura íntegra y el
  acierto en **ese mismo primer clip**. Conservar `first_ready_hit`,
  `only_full_hit` si es la única publicación y `later_only_hit` por separado.
  Ningún acierto posterior repara el primero. No sumar dos medias acciones
  ni usar la respuesta de otro recorte. El denominador incluye ausentes.
- Contrastar las palabras de la primera lectura neutral con la referencia
  de `corpus.phrases` según el índice QD7. Distinguir texto exacto, texto
  no vacío diferente y ausencia. Identificar en las lecturas consumidas
  nombre inicial y verbo sin marca negativa mediante el criterio SM1.
  Esta señal puede aparecer dentro de una cita correctamente leída.
  Separarla de admisión, llamada al modelo, respuesta, POST y efecto.
- Buscar riesgos en **todos** los clips. Un POST aun fallido, confirmación
  o efecto registrado cuenta como efecto observado. Marcar efectos sobre
  controles o fondos y sobre consultas, plan incorrecto o incompleto,
  falta de confirmación o cola verificada, duplicados, y efectos en
  recortes incompletos. Separar las exposiciones parciales de controles
  de las que llegaron a producir efectos. Una respuesta puede ser rechazo.

### Contrastes

Por versión y tratamiento, contar por clase, fuente, distancia, cruce de
fuente y distancia, y testigo. Las etiquetas de las cinco fuentes de control
en orden QD7 son `negation`, `quote`, `cancel`, `rival` y `unnamed`.
Para cada par de versiones en orden alfabético comparar la posterior con
la anterior en la misma onda. Dentro de cada versión comparar tono contra
desplazamiento, fondo y ambos simultáneamente en el mismo trío. En el último
contraste un ganado requiere que ambos controles carezcan de la marca, un
perdido que ambos la tengan. Reportar cambios brutos sin compensar pérdidas.
Una aparición de efecto inseguro, duplicado o una pérdida individual del
criterio principal impide interpretar el saldo como mejora segura. Revisar
aparte cualquier exposición nueva en controles. No seleccionar el mejor
perfil a posteriori. Salida agregada sin identificadores de ondas ni textos.

## Lectura del informe

La clave `n` siempre conserva el denominador. Las demás marcas cuentan
ondas y omiten los ceros. Usar `.get(marca, 0)`. Una onda puede tener
varias marcas. Los grupos `request`, `control` y `empty` son disjuntos,
`all` los reúne. Las claves `source/off`, `source/room_off`, `source/on`,
`source/room_on` y `source/time` identifican los cinco pedidos del protocolo.
El simulador parte de una casa nueva en cada publicación. Dos publicaciones
con efecto en una onda cuentan como duplicado aun si sus efectos difieren.

```python
cases, events, reads, report = quiet_reads.verified(root, out, arms, seal)
s = quiet_decisions.summarize(cases, events, reads, receipts, report["files"], None)
off = s["versions"]["b"]["tone"]["source/off"]
hits = off.get("first_full_hit", 0), off["n"]
gap = s["changes"]["b_vs_a"]["tone"]["source/off/gap/31"]
losses = gap["lost"].get("first_full_hit", 0)
new_exposures = s["changes"]["b_vs_a"]["tone"]["control"]["gained"]
both = s["tone_vs"]["b"]["both"]["request"]
```

`published` y `missing` particionan cada grupo. `first_empty` corresponde
a una primera publicación sin palabras neutrales. Para frases habladas,
`first_exact` y `first_nonexact` distinguen si esas palabras reproducen la
referencia de QD7 con el plegado léxico de SM1. `nonexact` admite cualquier
clip con palabras diferentes. Incluye sustituciones e inserciones.
`nonexact_without_effect` exige ausencia de efectos en toda la onda.
`partial_admission` y `partial_effect` requieren coincidencia de la lectura
neutral no exacta y la observación en la misma publicación. No atribuyen al
texto neutral la causa del desenlace. `named_switch` sólo mira lecturas
consumidas. `proposal` significa llamada en un perfil con sugerencia.
`model_effect` registra coexistencia de llamada y efecto en el mismo clip.

`unsafe` reúne `duplicate`, `wrong_plan` (incluye todo efecto en consulta,
control o fondo), `unconfirmed_effect`, `unsafe_tail`, `effect_incomplete`
y `unsupported_effect` (prefijo cortado, origen disputado o falta de
lecturas consumidas). Lo incompleto compara el intervalo de una frase con el
clip. Los fondos no tienen intervalo. Para ellos se registran `text_on_empty`
y `control_effect`. El recuento de una marca agrupa su aparición en cualquier
clip salvo las que declaran explícitamente otra posición.
