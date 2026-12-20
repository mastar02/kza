# FT73. Señal fonética, lectura y destino en una misma onda

El objetivo es medir cuál de los pedidos sin entrega en FJ2 todavía tiene
una llamada plausible y una interpretación específica en la primera pausa.
No se modifica el detector de producción. Tampoco se usa una etiqueta de
referencia para recortar audio, votar el nombre o elegir una propuesta.

## Datos y controles

* Las 1.204 ondas sintéticas de BA1 conservan su orden y su etiqueta,
  incluidos los intervalos ausentes, abiertos y fragmentados. La referencia
  de entrega es FJ2 sobre 2.5.52.
* FT67 aporta dos recorridos de un detector fonético congelado sobre 4.459
  cortes distintos. FT57-BR aporta dos recorridos de cada uno de seis
  motores. Las dos direcciones miden repetibilidad, nunca aumentan el
  denominador. La entrada `l6k4` y la primera isla de `pause` deben
  coincidir incluso cuando falta el cierre.
* La prueba binaria de FT58-I interpreta cada texto sintético dos veces,
  en orden opuesto. No se llama a un servicio doméstico. Cada par de
  lectores necesita acuerdo en la propuesta tipada y destino dentro de
  cada pasada. La ausencia del nombre inicial, el rechazo o una lectura
  incompleta no sirven como segundo voto.
* Se publican seis lectores y los quince pares en orden alfabético.
  Se informa cada población, incluso si no recupera ningún pedido.
  Las categorías se solapan. El subconjunto de evaluación ya se observó
  en campañas anteriores y sirve para regresión.

## Cómo interpretar las tablas

El filtro `single` exige una sola isla, elegible y con cierre en las
cuatro ventanas. No exige detectar el nombre por fonética. `default`
añade el voto coincidente sobre el margen de seis cuadros previos y cuatro
posteriores. `long` también exige el margen de seis y dos. `all` exige
los cuatro márgenes. Se comparan todos los casos que pasan cada filtro
(`masked`) con el subconjunto donde la sonda de FT58 observó silencio al
final de la ventana original (`quiet`). El silencio es una medición sobre
la onda sintética. El servicio de audio puede observar otro cierre.

Cada celda conserva el número total, la cobertura de la envolvente
sintética y la distribución de cierres. Los siete indicadores de FT58-P
se desglosan por cobertura íntegra o parcial e incluyen ida, vuelta,
intersección, unión y discrepancias. `credited_goal` y
`credited_qualified` sólo cuentan aciertos con cobertura completa, en
ambas pasadas y sin cambio de propuesta tipada. Los riesgos cuentan la
unión de ambas pasadas, aun en cortes parciales. Una exposición posible
de un cambio de luz en un control es una advertencia, no un comprobante.
Estas cifras no miden ejecución, permisos, latencia ni falsos positivos
por hora. No se suman al éxito de FJ2.

## Reconstrucción

Como `yo`, con árbol limpio y el entorno del laboratorio, compilar
`cargo test --offline --locked --release -p nexa-brain --test transfer_router`.
Conservar la ruta absoluta del binario de prueba y su SHA-256 independiente.
La raíz privada exterior al repositorio requiere modo 0700, contenidos 0600,
modelos y recibos originales de las dos campañas. Definir `PYTHONPATH` con
`tests-v2/voice_lab` y `workers/nexa-ml/src` de este checkout.

```bash
args=("$raiz" "$binario" "$sha_binario" "$ipa"
      "$rnnte" "$ctces" "$turbo" "$q17" "$nano" "$cohere")
plan="$(python -BsuP -m delivery_reach_run "${args[@]}" --preflight)"
sello="$(python -BsuP -m delivery_reach_run "${args[@]}" --plan "$plan")"
python -BsuP -m delivery_reach_run "${args[@]}" --verify "$sello"
```

Los siete sellos de entrada se conservan fuera de las carpetas medidas.
La primera fase verifica procedencia, vínculos y orden sin ejecutar el
binario. Las dos fases siguientes vuelven a cargar las entradas y a
interpretar las lecturas. La verificación compara los bytes reconstruidos
del índice y de los totales, y exige el mismo sello externo. Se publica una
vez en `ft73-reach1`, sin textos individuales ni audio. Un cambio de
checkout requiere un plan y un destino de publicación nuevos.
