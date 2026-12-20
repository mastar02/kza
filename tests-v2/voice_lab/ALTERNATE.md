# FT77. Primera pausa ante voces, distancias y controles nuevos para FT75

## Contraste fijado el 20 de diciembre de 2026 UTC

Se vuelve a aplicar la regla de [FT75](DELIVERY_CAUSAL.md) con los mismos
bordes, lector fonético, reglas de voto y esperas sobre VD54. Interesa saber
si la aparente ausencia de propuestas de cambio en los controles de BA1 se
sostiene ante otras voces. Se cuentan en particular los fragmentos sin
sustantivo, las negaciones, el retiro de un pedido, las correcciones, las
citas y el pago de la luz. No se elige la condición por su resultado. El
banco ya se usó para otros ensayos, por lo que no es validación independiente.

Cada orden de síntesis programa 240 casos, 120 pedidos y 120 controles.
Hay 40 de cada clase en diseño y 80 en evaluación. Cada guion de una voz
tiene una mezcla cercana y una lejana. Se retienen los cuatro huecos de cada
orden sin imputarles lecturas. La segunda síntesis coincide muestra a muestra
cuando hay señal. Sirve de comprobación, no duplica el denominador.
La otra dimensión de repetición es el recorrido de las entradas de cada
modelo. Los desacuerdos entre recorridos se conservan.

## Antes de mirar la referencia

Se verifican los seis productores FT56-C y las cuatro vistas de la primera
pausa de FT67. La detección de voz proviene de la onda sintética original.
Este banco no midió pulsos de activación equivalentes a los de BA1.
Las únicas entradas acústicas que se comparan son la pausa cerrada con
seis cuadros de margen anterior, el cruce fonético l6k4 de FT75 y la
coincidencia l6k4 con l6k2 en el mismo recorrido. El nombre en el guion,
el resto de las islas, el tipo de guion y los bordes ideales no intervienen
en el voto. No hay relleno de audio ni selección de la mejor repetición.

En cada una se prueban la lectura inmediata, el veto de continuación original
y su extensión conservadora. En las dos últimas se exige una cola observable
completa y quieta. Se comparan las ocho reglas de FT75 sobre el primer tramo
l6k4, con el mismo comprobante de tipos del intérprete de laboratorio.
Se incluyen las propuestas que aún requieren veto. Ningún resultado se usa
como permiso, enrutamiento de producción o llamada a una casa.

## Después de fijar los votos

Se informa cada orden por separado y se exige que las dos tablas concuerden.
Para acreditar un acierto se requieren dos lecturas de igual interpretación
en el mismo brazo y cobertura completa de la señal directa, antes de los
ecos. Por separado se informa la cobertura de su tramo activo. Una pérdida
de borde queda sin crédito aunque otra condición coincida. Cada propuesta
de cambio de luz en cualquiera de las dos pasadas cuenta como exposición,
incluso con veto pendiente, con dirección contraria o sobre un fragmento.
La interpretación local se refiere al escritorio simulado de VD54. El criterio
estricto conserva el tipo de destino de FJ1. El criterio ampliado sólo añade
la mención expresa de la misma sala en los casos definidos por FT58.

Los percentiles son tiempos de audio relativos al fin de la señal directa.
Pueden ser negativos y excluyen cómputo, transporte y respuesta. La estabilidad
entre órdenes no mide la confiabilidad en otra casa, hablante o día.

## Ejecución y procedencia de los dos intérpretes

El ejecutable de FT75 y el de la revisión de gramática de 2.5.58 tienen
huellas distintas. Para no confundir la transferencia entre voces con el
cambio de gramática, se guardan dos tablas, `ft75` y `ft77`. La primera usa
el intérprete con el que se midió BA1. La segunda usa el de la candidata.
Ambas comparten el mismo audio, los seis recibos de reconocimiento, ambos
recorridos de inferencia fonética y la política de primera pausa. Se
comprueban ambos ejecutables por SHA-256 antes y después del ensayo.

En Linux, como `yo`, usar un checkout limpio con su destino de Cargo
exclusivo. Compilar la prueba `transfer_router` en release con el código
nativo de `f08d5ab6` y conservar el ejecutable con el nombre de Cargo.
La variable `BIN` indica ese archivo, dentro de `target/release/build`.
Verificar la identidad del ejecutable previo del ensayo FT75 contra el
índice de control de esa campaña y ubicar una copia fuera de Git en
`target/release/deps` con el mismo nombre base, sin sustituir archivos.
La constante `PREVIOUS` fija su huella y `CURRENT` la de `BIN`.

Desde el entorno local del laboratorio sin red, con la raíz privada
de evidencia en `L` y los seis sellos de FT56-C en el orden indicado,
verificar cada salida antes de continuar.

```sh
args=("$L" "$BIN" "$CURRENT" "$RNNTE" "$CTCES" "$TURBO" "$Q17" "$NANO" "$COHERE")
plan=$(python -BsP -m alternate_run "${args[@]}" --preflight)
seal=$(python -BsP -m alternate_run "${args[@]}" --plan "$plan")
python -BsP -m alternate_run "${args[@]}" --verify "$seal"
```

La primera orden verifica la procedencia y calcula el plan. La segunda
ejecuta el detector y los dos intérpretes. La tercera sólo reconstruye
los votos y las tablas a partir de las dos pasadas selladas, vuelve a
ejecutar los intérpretes locales y exige igualdad de todos los bytes.
El informe queda en `ft77-alternate1`. No admite entradas de producción.
