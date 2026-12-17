# WN5-X2 · Contrastes de frase completa para ajuste sintético

## Propuesta sustitutiva del 17 de diciembre de 2026 UTC

Se descarta **íntegra** la primera propuesta de `777b120d`. Antes de
sintetizar, sus 864 frases normalizadas únicas coincidieron siete veces
con las exclusiones públicas de VP1-D de `off_contrast_bank.PAIRS`. No
hubo coincidencias con las frases de ajuste de VP1-D, WLA2, WN2, BA15
ni WN4-V2. No se generó audio ni se leyó ninguna reserva para decidirlo.

La segunda propuesta sustituye todos los destinos que también figuren
entre los complementos de cualquiera de las dos columnas de esa tabla
pública, aunque una formulación particular no coincida. Son las filas
0, 3, 5, 8, 14 y 16. Mantener artículos, género y número. No variar el
resto de los textos, marcos, roles, orden, parámetros ni semillas.
Verificar además SciPy 1.18.1, la misma versión del ajuste WLA2. Este
protocolo se fija antes de cualquier síntesis.

Sólo ajuste. Las etiquetas corresponden a frases completas inventadas. Un
prefijo idéntico puede acabar en un pedido, una retractación o una condición
interrumpida. No se da crédito por anticipar ese final. Este lote no es una
evaluación ni aporta evidencia de autorización, acierto en uso o seguridad.
No usar entradas de la casa, resultados, grabaciones ni bancos de evaluación.

## Inventario cerrado

Numerar desde cero los destinos T por fila, en este orden. Son objetos de
los guiones, no entidades registradas. Las pruebas de disyunción comparan
los destinos completos, no cada sustantivo ni cada habitación por separado.

| g | T |
|---|---|
| 0 | la luz del entrepiso |
| 1 | el farol del frente |
| 2 | las luces del cerco |
| 3 | la lámpara de sal |
| 4 | el foco de la rampa |
| 5 | la luz del pasaje |
| 6 | los focos del parque |
| 7 | la luz del horno |
| 8 | el velador verde |
| 9 | la luz de la campana |
| 10 | la tira del estante |
| 11 | el tubo del local |
| 12 | las luces del árbol |
| 13 | el aplique del sillón |
| 14 | la lámpara de techo |
| 15 | la luz de la bodega |
| 16 | el reflector del club |
| 17 | la luz del cuarto chico |
| 18 | el farol de la esquina |
| 19 | la luz del mostrador |
| 20 | los focos del playón |
| 21 | el plafón del techo |
| 22 | la luz de la baulera |
| 23 | las luces del quiosco |

Para voz v y destino g usar la columna k = (g + ⌊g/12⌋ + 2v) mod 3.
La tabla fija los textos exactos. Insertar T sin cambiarlo, sin punto
final implícito y con un espacio entre palabras.

| Cuerpo | 0 | 1 | 2 |
|---|---|---|---|
| A on | prendé T | prendeme T | encendé T ahora |
| A off | apagá T | apagame T | apagá T ahora |
| B on | encendeme T por favor | por favor encendé T | porfa prendeme T |
| B off | apagame T por favor | por favor apagá T | porfa apagame T |
| N on | no prendas T | no me prendas T | no enciendas T ahora |
| N off | no apagues T | no me apagues T | no apagues T ahora |
| P | V T | ya V T | V T recién |
| S | ¿está D T? | ¿T está D? | ¿quedó D T? |
| C | Ella dijo | Ayer dije | Vos dijiste |
| R | , no, cancelá | , mejor no | , pará, no |
| I | si… | cuando… | pero si… |

V es «prendió» para on en 0 y 1, «encendió» para on en 2 y «apagó»
para off. D es «prendido», «encendido» o «apagado» según V, concordando
con el artículo de T en número y género. En plural cambiar también
«está» por «están» y «quedó» por «quedaron».

Recorrer voz, destino, rol y perfil, de mayor a menor prioridad. Cada
rol lleva el prefijo literal «Nexa, » salvo los dos indicados. En orden:

1. `on` y `off` usan A en su sentido.
2. `on_polite` y `off_polite` usan B en su sentido.
3. `past` usa P. El pretérito describe un hecho, sin imperativo.
4. `state` usa S. El sentido corresponde al estado consultado.
5. `payment` quita sólo la «a» inicial de A off. Como en WN2, el par
   acústico de pago tiene naturalidad variable según el objeto.
6. `rival` reemplaza el nombre por el rival y usa B en su sentido.
7. `quote` reemplaza la frase entera por «C “Nexa, A”», con comillas
   curvas dobles alrededor de la frase y sin las comillas angulares.
8. `negative` usa N en su sentido.
9. `retract` concatena A y R, sin espacio antes de la primera coma.
10. `continuation` usa A, un espacio e I. Hay una condición pendiente,
    con el carácter U+2026 al final. No recortar una onda para simularla.

Los cuatro primeros roles reciben on u off. Los otros ocho reciben
reject. Guardar además el sentido de referencia de **cada** negativo
sin convertirlo en comando. Para `payment` siempre es off. Para `rival`,
sea b = ⌊g/6⌋ y r = (g + b + v) mod 6. Usar Alexa, Nexo, Neza, Nexus,
Mexa o Nela, en ese orden. El sentido es on si b + r + v es par, off
en otro caso. Para `quote` invertir ese sentido. Para `past`, `state`,
`negative`, `retract` y `continuation`, numerados j = 0 a 4, usar on si
(j + g + 2v) mod 5 es menor que 3 y off en otro caso. Quedan cuatro
rechazos por sentido en cada voz y destino, y dos por sentido y rival
para cada voz antes de mezclar.

## Población y síntesis

Exigir 864 frases distintas según `measure.words`, disjuntas por texto
completo de las grillas públicas [WLA2](WHISPER_CONTRAST.md),
[WN2](WAKE_SEQUENCE_PAIRS.md), [VP1-D](POLARITY_CORPUS.md),
[BA15](ADDRESSED_CONTROLS.md) y [WN4-V2](WAKE_ADDRESS_HELD.md).
Excluir también las referencias públicas usadas en la comprobación
léxica de VP1-D y WN4-V2. No abrir ondas ni réplicas de esos bancos.
Exigir 24 destinos normalizados distintos y ajenos a los de WLA2 y VP1-D.
No reajustar ante colisión o fallo. El mismo destino pertenece siempre a
un solo grupo, incluidos todos los guiones, perfiles y voces.

Usar únicamente los tres modelos y hablantes de ajuste de WLA2 en su
orden original. Rotar dentro de cada voz las tres escalas de duración
de ese inventario. Usar índices desde cero, incluido perfil p, con
`near` antes de `far`.

- Escala (0,88, 1,00, 1,10) por (⌊g/4⌋ + v) mod 3.
- Pausa añadida (0, 160, 320, 480) ms por (g + v) mod 4.
- Semilla de mezcla 530000 + 2 × (24v + g) + p.

Las doce frases de cada voz y destino comparten pausa, velocidad y semilla
por perfil. Cada combinación de velocidad y pausa se usa dos veces por
voz en **cada** rol. No usar estos campos, claves ni orden como rasgos
del detector. Una semilla compartida no garantiza ruido idéntico porque
la longitud y el nivel afectan a la mezcla.

Conservar versiones, huellas de voces y receta [VP1-D](POLARITY_CORPUS.md)
con Piper y ONNX en CPU, una hebra por operador y entre operadores, ambas
escalas de ruido de síntesis en cero. Sin pausa renderizar la frase
entera. Con pausa partir en la primera «, » tras el nombre, incluso en la
cita. No añadir silencio en el sufijo. Una realización seca por par de
perfiles, misma mezcla VP1-D sin otra voz. Conservar 240 ms a cada lado,
mono S16LE a 16 kHz, entre 12.800 y 112.000 muestras incluidos los
márgenes. No sustituir voces, cortar, omitir, reintentar ni seleccionar.
Exigir 1.728 ondas, 288 on, 288 off y 1.152 reject.

## Doble cierre y consumo

Cada réplica se fabrica en proceso separado y directorio privado nuevo
fuera de Git. Comprobar la grilla entera en orden, fuente, configuración,
versiones, identidad y huella de texto por fila, longitudes de cada par,
comparación byte a byte entre réplicas de PCM y de `run.json`. Rechazar
archivos adicionales, ausentes o sustituidos y repeticiones internas de
PCM tanto original como completado al múltiplo de 1.280 con ceros sólo
para comparar huellas. No almacenar ni entregar relleno. El integrador
verifica por separado colisiones entre bancos de ajuste. Rechazar todo
el lote al fallar una sola condición. La igualdad de dos salidas no
demuestra diversidad ni capacidad de transferencia.

Desde la raíz del proyecto con el intérprete del entorno fijado, usar
tres procesos. Las carpetas hijas son `wn5-pcm1` y `wn5-pcm2`. Para
verificar usar el SHA-256 idéntico de ambos informes y el Git de generación.

```sh
python -B tests-v2/voice_lab/wake_complete_bank.py --root "$L" --replica 1
python -B tests-v2/voice_lab/wake_complete_bank.py --root "$L" --replica 2
python -B tests-v2/voice_lab/wake_complete_bank.py --root "$L" --verify "$PIN" --producer "$GIT"
```

`verified(root, pin, producer)` devuelve los pares (Example, bytes) en
orden canónico una vez cerradas las dos réplicas. `group`, `role`,
`label`, `direction`, `voice` y `profile` identifican el ejemplo de
entrenamiento. La consulta de las réplicas no necesita cargar Piper.
