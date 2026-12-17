# WN2 · Controles de pago y retractación emparejados

## Propuesta del 17 de diciembre de 2026 UTC

Fijar antes de generar una ampliación **sólo de ajuste sintético**. La
pregunta posterior es si se puede conservar la petición de apagado sin
confundirla con el pago ni ignorar una retractación. Aquí no se entrena,
no se mide la aceptación de órdenes y no se autoriza ninguna acción.
No abrir audio de evaluación ni escoger frases por su detección.

## Unidad y contrastes

Partir de las dos réplicas íntegras de [WLA2](WHISPER_CONTRAST.md),
`wla2-pcm1` y `wla2-pcm2`. Ambas fueron producidas en
`97f3b890f36f2914d522b498a523a971f56edaff` y el SHA-256 de cada
`run.json` es
`68e55aed209e1ac7670a489db11b77db46edc2ca173d741fb37505a741cdd56b`.
Exigir coincidencia completa de las 2.160 filas, identidades y PCM.

Para cada uno de los 60 grupos, conservar el vocativo inicial y el objeto
literal incluidos los artículos y complementos. Generar sólo tres líneas
adicionales, todas con etiqueta `reject`, en este orden.

1. `payment` elimina la primera «a» de «apagá» o «apagame» en la orden
   de apagado. Resultan «pagá» o «pagame» con el resto idéntico. El pago
   puede referirse a una factura o a la compra de un artefacto. No se
   presupone igual naturalidad para todos los objetos.
2. `retract_on` conserva íntegra la petición de encendido de WLA2 y
   añade el sufijo literal «, no, cancelá».
3. `retract_off` conserva íntegra la petición de apagado y añade ese
   mismo sufijo. No introducir una segunda orden ni cambiar el sentido.

La unidad de etiqueta es la frase **completa**. El prefijo de una
retractación puede ser idéntico al de un pedido válido. No etiquetar el
prefijo aislado como retractación, ni atribuir al detector una distinción
imposible antes del sufijo. El sufijo también aparece en BA15. No inferir
independencia léxica, prosódica ni de hablante por excluir frases completas.

## Exclusiones y reproducibilidad

Exigir 180 textos diferentes por `measure.words`, sin igualdad completa con
WLA2, VP1-D, las exclusiones de `polarity_corpus_text.excluded` ni los textos
declarados en KS1, LQ1, MA1 y BA15. Verificar sólo las grillas del código
para estas exclusiones. Exigir que el conjunto generado no repita PCM
internamente ni contra WLA2, tanto original como completado a múltiplo de
1.280 con ceros **sólo para la comprobación**. Quien evalúe comprobará por
separado la separación de PCM con los bancos de evaluación. Los tres
controles y sus referencias comparten grupo. No separar esos miembros
entre ajuste y validación ni presentar estos controles como reserva.

Orden de generación y lectura por voz de WLA2 (0 a 2), grupo (0 a 59),
rol según la lista anterior y perfil (`near`, `far`). Son 1.080 ondas,
360 por rol. Mantener pesos, hablantes, velocidades, parámetros y versiones
de WLA2. Usar la misma síntesis y mezcla de VP1-D. Por voz y grupo tomar
la pausa de la posición `(grupo + 2 × voz) % 6` entre 0, 0, 0, 160, 320 y
480 ms después del nombre. No insertar una pausa artificial antes del
sufijo. Una síntesis seca por par de perfiles, ruido con semilla
`520000 + 2 × (60 × voz + grupo) + perfil` y la misma geometría de mezcla
que los seis originales. La normalización de ruido y de habla de
`corpus.mix` depende de la longitud. Emparejar la semilla no garantiza
muestras idénticas al cambiar la duración o la prosodia.

Conservar mono S16 LE a 16 kHz con 240 ms a cada extremo, de 12.800 a
112.000 muestras. No truncar, reintentar voces ni omitir fallos. Dos
procesos independientes producen directorios privados nuevos, sin sobrescribir
archivos. Exigir las mismas longitudes de ambos perfiles de cada frase,
grilla completa y ordenada, etiquetas, textos normalizados, huellas de
fuentes, configuración, inventario y coincidencia byte a byte de todos
los PCM y metadatos entre réplicas. Cualquier desvío invalida el banco.

## Uso en la raíz privada de laboratorio

Desde `tests-v2/voice_lab`, con las tres voces locales bajo `$L/assets/voices`,
ejecutar en la misma revisión limpia y exigir dos SHA-256 idénticos.

```sh
python -B wake_sequence_pairs.py --root "$L" --replica 1
python -B wake_sequence_pairs.py --root "$L" --replica 2
python -B wake_sequence_pairs.py --root "$L" --verify "$SHA"
```

Los directorios son `wn2-pcm1` y `wn2-pcm2`. La verificación relee sin
sintetizar. `verified(root, pin=None, producer=None)` comprueba siempre las
dos réplicas y devuelve pares de ejemplo WLA2 y bytes S16 LE. Sin sello
externo acredita concordancia local solamente. Fijar SHA-256 y revisión
productora al enlazar con el entrenamiento. No usar identificadores,
roles, semillas, posición ni textos como entradas de inferencia.
