# FT75. Primera pausa sin conocer el final de la grabación

## Protocolo del 20 de diciembre de 2026 UTC

En FT73 se descartaba una primera pausa cerrada cuando aparecía otra
isla en cualquier momento posterior. Ese dato no está disponible al cerrar
el tramo. Se quiere distinguir cuánto protege esa condición y qué señales
anteriores permitirían obtener una interpretación con menos riesgo.
El conjunto se reutilizó en diseño. El análisis es exploratorio.

La unidad es una de las 1.204 ondas sintéticas de BA1, canal de escritorio,
con estado reiniciado al inicio. De las 222 solicitudes originales, 90 no
activaron la cadena FJ2 de 2.5.52. Los 982 controles incluyen 380 con nombre
en el guion. Se conservan los seis apagados de luz locales y los seis del
escritorio, y se informan por separado las 120 solicitudes y los 160
controles de la partición de evaluación previa. No hay voces privadas,
modelos en red, automatizaciones de la casa ni acciones.

## Información que puede usar la comparación

1. Usar sólo la primera pausa de FT57-B, sin elegir según resultados. Hace
   falta cierre y seis cuadros disponibles antes del inicio. Un cuadro
   equivale a 80 ms. No se rellena el comienzo ni un cierre por límite.
2. Antes de puntuar, fijar por separado para cada recorrido seis pruebas
   acústicas. `closed` usa la condición anterior sola. `pulse` exige
   un cruce primario o del banco dentro de la ventana de FT58-T, con el
   preroll y como máximo 20 cuadros desde el primer voto. `ipa` pide el
   voto fonético de FT67 en la vista de seis cuadros anteriores y cuatro
   finales. `stable` exige además el mismo voto recortando los últimos
   dos cuadros. `joint` y `either` usan intersección o unión de
   `pulse` y `stable`. Las ventanas de un solo modelo están correlacionadas.
3. Comparar la exposición al cerrar sin sonda (`immediate`), tras la
   sonda `original` y tras los vetos adicionales de `combined` de FT58-V.
   Para las dos últimas se necesitan 24 cuadros de observación y veredicto
   de silencio. Un estado desconocido no equivale a silencio. Ninguna
   consulta puede usar el número de tramos, ni siquiera si hay un segundo
   tramo dentro del horizonte. Las etiquetas y las detecciones reales
   del banco sólo intervienen en el recuento posterior.
4. Evaluar Turbo, Nano y Qwen de 1,7 B, sus pares, mayoría con veto y
   unanimidad sobre la misma primera pausa. Cada voto requiere nombre
   inicial exacto, aceptación y una interpretación específica. Se conserva
   la marca de que aún hace falta otro veto. En mayoría se exige un par
   concordante y se comprueba también el disenso del tercero. Un recorte
   truncado del trío impide la mayoría. Un lector ausente o sin palabras
   útiles no da un voto. No corregir un nombre, completar una negación,
   unir textos ni preferir un lector por conocer la intención.
5. No otorgar crédito hasta que ambas pasadas concuerden en la categoría
   y se cubra la envolvente del guion. El acierto estricto mantiene la
   forma de destino. El ampliado acepta también la mención explícita de
   la sala correcta según FT58-S. Cualquier exposición en cualquiera de
   las pasadas cuenta para los riesgos, aunque la otra se abstenga.
   Separar los casos ya detectados por FJ2. No se añade este recuento
   a los aciertos del sistema. No hay una segunda acción doméstica.

Las lecturas individuales, las parejas y la unanimidad se usan para medir
también el riesgo de confiar en textos coincidentes que omiten una
retractación o interpretan mal una negación. Sólo la mayoría añade el
filtro léxico. Éste puede descartar expresiones legítimas como «para
dormir» o «mejor apagá». Ningún brazo constituye una autorización.

El tiempo desde el final marcado hasta el borde observado sólo mide el
requisito de audio. No incluye los modelos, las colas, el arbitraje con
otras salas ni la actuación. Se necesita otro ensayo del recorrido real
para estimar respuesta y efectos. En particular, una pausa seguida de
una retractación después del horizonte puede parecer una orden completa.
No se trata de una autorización de uso en producción.

## Cómo reproducir el cruce

Usar las mismas rutas privadas, binario sintético y entradas documentadas
en [FT73](DELIVERY_REACH.md). El checkout de FT75 debe conservar sin
cambios los productores de FT73. Dar como `alcance` el sello **externo**
de su informe, nunca un valor obtenido del archivo que se va a comprobar.

```bash
args=("$raiz" "$binario" "$sha_binario" "$alcance" "$ipa"
      "$rnnte" "$ctces" "$turbo" "$q17" "$nano" "$cohere")
plan="$(python -BsuP -m delivery_causal_run "${args[@]}" --preflight)"
sello="$(python -BsuP -m delivery_causal_run "${args[@]}" --plan "$plan")"
python -BsuP -m delivery_causal_run "${args[@]}" --verify "$sello"
```

Los seis sellos de los lectores, los del binario y los de FT67 y FT73
deben ser distintos. La primera etapa vuelve a unir los votos con cada grabación sin ejecutar
el binario. La segunda reproduce la tabla de FT73 y sus rutas antes de
publicar en `ft75-causal1` los totales y el índice, sin textos ni ondas.
La última repite las operaciones y exige igualdad de bytes. No se amplía
la muestra por las dos pasadas, los ocho lectores ni las 18 condiciones.

En cada celda, `either` exterior cuenta ondas habilitadas en alguna pasada
y `both` en ambas. `audio_ms` abarca todas las ondas de `both`, incluso las
que terminan antes del borde marcado. Sus percentiles usan rango más
próximo por exceso. `complete` exige además cobertura del
guion. Dentro de cada lector, `repeated` mide coincidencia de categorías
observables. Los destinos opacos pueden coincidir sin identificar el mismo
aparato. `partial_light` cuenta una propuesta de cambio de luz con cobertura
insuficiente. `light_without_credit` incluye esas propuestas, desacuerdos,
destinos no comprobables y cambios en controles. No mide efectos confirmados
ni la probabilidad de un falso positivo en una vivienda.
