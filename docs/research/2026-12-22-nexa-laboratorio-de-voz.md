# Nexa en KZA · márgenes de voz y selección de micrófono

22 de diciembre de 2026 UTC. Continúa la [serie hasta 2.5.71](2026-12-19-nexa-laboratorio-de-voz.md#candidatas-2569-a-2571).
Estas pruebas usaron exclusivamente señales sintéticas y dobles locales.
Los sellos identifican resultados verificados fuera de Git. No habilitan
el control de dispositivos. La versión instalada durante estos ensayos
era 2.5.52.

## Cuánto audio conviene conservar antes del comienzo detectado

La pregunta de [LP206](../../tests-v2/voice_lab/EDGE_MARGIN.md) es si
hace falta adelantar el comienzo los 240 ms completos de LP199. A veces
el material anterior altera el texto aunque la referencia ya quepa.
La población incluye sólo las 33 posiciones cuyo comienzo cambió en
[LP200](../../tests-v2/voice_lab/EDGE_READS.md). Incluye controles y casos ya
examinados. Cada posición conserva el mismo final y la misma onda.
S0 corresponde al comienzo de 2.5.70. S1, S2 y S3 suman uno, dos y tres
cuadros, respectivamente. Se mantuvo la señal cuantificada de 16 kHz.
Los cortes intermedios se derivaron en el laboratorio. Falta verificar
que el flujo de captura real produzca los mismos límites.

### Resultado en CPU

Se probaron Turbo base y las adaptaciones WLA1 y
[WLA2](../../tests-v2/voice_lab/WHISPER_CONTRAST.md) en un hilo de CPU.
Cada precisión se midió en ambos sentidos. Se invirtió el orden de los
lectores y el de las ondas. No hubo cambios de resultado entre sentidos.
Cada número de la tabla de WLA2 es el mismo en `int8_float32` y
`float32`. Las columnas de cada bloque siguen el orden S0, S1, S2, S3.

| Banco | Posiciones | Referencia completa | Textos exactos | Errores de palabra | Propuestas del intérprete |
| --- | ---: | --- | --- | --- | --- |
| BA1 | 2 | 0 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 4 / 4 / 4 / 4 | 0 / 0 / 0 / 0 |
| VD54 | 10 | 0 / 8 / 10 / 10 | 10 / 10 / 10 / 9 | 0 / 0 / 0 / 3 | 6 / 6 / 6 / 5 |
| VD86 | 21 | 0 / 12 / 17 / 17 | 13 / 13 / 14 / 13 | 15 / 15 / 14 / 15 | 7 / 7 / 7 / 7 |

Un texto exacto puede provenir de una frase recortada. En VD54, WLA2
logró diez textos exactos sin cubrir ningún intervalo completo con S0.
Con S2 mantuvo los diez textos y cubrió diez intervalos. S3 pasó de cero
a tres errores de palabra y perdió una propuesta. En VD86 tanto S2
como S3 dejaron cuatro posiciones incompletas.

Con WLA2, S2 conservó los 28 intervalos que cubría S3 y evitó introducir
una regresión en ambos formatos. Turbo base con S2 tuvo seis errores de
palabra en VD54 en el primer formato y cinco en el segundo, frente a
cuatro de S0 en ambos. WLA1 con S2 tuvo tres y cero, respectivamente.
Sólo WLA2 con S2 superó los criterios relativos del protocolo en ambos
formatos. La siguiente prueba es medir esta hipótesis en GPU.

Persiste una propuesta en un control de VD86 y hay una pérdida de marca
de seguridad con WLA2 en todos los márgenes. En S2 todavía hay una
propuesta con cobertura parcial. Son recuentos que pueden solaparse.
El intérprete inerte de FT58 permite medir estas exposiciones sin
ejecutarlas. No corresponde habilitar WLA2 como autoridad de acción.

### Reproducción de LP206

1. Usar los inventarios, manifiestos y modelos de LP200 según su
   [protocolo](../../tests-v2/voice_lab/EDGE_READS.md). Conservar ambos
   órdenes. La vía de comparación se ejecuta sin CUDA.
2. Con `edge_margin` reconstruir las posiciones comunes mediante los
   inicios de los extremos y obtener los seis informes por precisión.
   Conservar las huellas de las 66 ondas interiores. Usar la misma
   precisión y el mismo binario de interpretación en los dos extremos.
3. Ejecutar `edge_compare` con los sellos exterior e interior, verificar
   el resultado con `--verify` y revisar por separado los grupos,
   cambios de orden, vetos de cobertura y de lector.

| Elemento | Identificador |
| --- | --- |
| Lector de los contrastes | `9410f8eadcf01800f558e68317acb0b9e24969b9` |
| Inventario interior | `e2c6ee76c187260fedac9cfb78e6f98d54724014802d5df759fbae9f2dd19498` |
| Intérprete inerte | `3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed` |
| Contraste int8_float32 | `dfbdfff11c1e1d632f012ea3cc0d585a091a830e2d6c6c423e671f65e29d373a` |
| Contraste float32 | `b2bda79378438f7be6a603e720ab1d3cf3ab35c0ec0ed9bf8f5cf5b7465dd333` |

## Cuánta independencia hay entre dos lectores de español

WK232 comparó las salidas intermedias de CTC español y RNN-T en los
102 prefijos de pedido del banco de ajuste. Se usaron las mismas
ventanas de 1,6 s. Las salidas de las capas 7, 12 y 16 coincidieron
elemento por elemento en los 102 casos. La diferencia absoluta máxima
fue cero en las tres capas. Dos comprobadores de nombre basados en esas
mismas representaciones no aportarían dos observaciones independientes
en esta población.

La comparación no incluye los decodificadores finales. Tampoco permite
concluir qué motor es más rápido. Los grafos instrumentados devuelven
distinta cantidad de salidas y se recorrieron en un orden fijo. Este
ensayo sirve para elegir un único prefijo al entrenar un candidato.
La reserva y la prueba de extremo a extremo siguen siendo necesarias.

El ensayo se reproduce con `python -m spanish_window_equivalence RAÍZ`
y su opción `--verify SELLO` sobre el entorno y banco fijados por el
[lector](../../tests-v2/voice_lab/spanish_window_equivalence.py).

| Elemento | Identificador |
| --- | --- |
| Lector | `ff460d470d8564d90527fd0681d768e0b8ef90f3` |
| Huella de activaciones de cada grafo | `2667d3931464c2e3dd413a4f21d3ef32af4f6c51617fdff7493dcab965721fe6` |
| Informe verificado | `66de4d0623b0201f4b136b4a9d26fc36e511e866f46ecdce370fd74f39bfd46c` |
