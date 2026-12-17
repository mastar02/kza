# HF22 · Estructura temporal del canal alternativo

**Propuesto el 17 de diciembre de 2026 UTC** sobre `7f4d90b8`, antes de
medir. Sólo laboratorio sintético. Si la señal tiene estructura de habla,
se espera que la distribución de energía cambie menos en 20 que en 200 ms
incluso al variar el volumen. Una portadora estacionaria con la misma
envolvente podría refutar esta hipótesis. No ajustar después de mirar los
resultados. No modificar el detector, los permisos ni la selección de canal.

## Señales y testigos fijos

Regenerar con `peer_voice.windows` las 184 ventanas verificadas de
[HF5-C](PEER_VOICE.md) desde `tune`, sin inferencia. La serie de huellas
S16LE ordenadas debe dar
`628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100`.
Son 48 principales, 48 comienzos parciales, 48 finales parciales y 40
controles sin habla. Cada ventana tiene 32.000 muestras a 16 kHz.
Conversación, mención y habla sin invocación son fuentes habladas.

Cotejar los dos órdenes completos de `hf19-rc52hf19b1.jsonl`
(`e6ae3c5d06ff9c58043932215fa73145db8d10dfd90f4735338bdbf8ee1b1a30`)
con `peer_context_ledger.load`. Tomar sólo el brazo frío, cuya racha de tres
picos contiguos ≥ 0,50 coincide por ventana con el trabajador de HF5.
Contrastar la cantidad de positivos con `rc52hf20n4-report.jsonl`
(`6a68e1c6f87efe24c72a5aa7be956f23270f31f8fd548fabeb9924787643f350`).
[HF20](PEER_RESET.md) usa el mismo inventario y ambas entradas idénticas,
pero informa agregados. Exigir las cuatro filas aprobadas en orden de una
y cuatro salas, sin y con reinicio del activo en cada una, todas las
lecturas, tiempos admisibles, ningún desacuerdo y los mismos positivos
del alternativo por sala. Nunca reconstruir identidades desde esos totales.
Las tres familias nuevas no tienen una lectura de Silero.

## Tres negativos por principal

Usar el índice `j` de la principal en su serie de 48, desde cero, e
`i = j // 2` para compartir portadora a los dos niveles. Semillas decimales
de PCG64 de NumPy. Aplicar cada transformación al intervalo completo.
Conservar primero las 184 originales y luego las siguientes familias en
orden, cada una con las 48 principales en su orden original.

1. `permuted`. Generador con semilla `220000 + i`. En orden temporal,
   aplicar `permutation(320)` independiente a cada uno de los 100 bloques
   sin mover muestras entre bloques. Exigir igualdad exacta de histogramas
   por bloque. Quedan intactos energía, continua, extremos, recorte, piso y
   umbrales de HF12, sin garantizar que cambie el VAD.
2. `filtered`. Con semilla `221000 + i`, tomar los 16 bits bajos de cada
   una de 32.004 palabras `random_raw` y restar 32.768. Sumar cada tramo
   móvil de cinco, paso uno. Ajustar el RMS de cada bloque de 320 al
   de la principal correspondiente, incluyendo los ceros.
3. `modulated`. Seno de fase inicial cero y frecuencia 250, 500 o 1.000 Hz
   según `i % 3`. Redondear la amplitud de la portadora a enteros tras
   multiplicar por 8.192. Modular con el factor triangular
   `1 - abs((n % 4000) - 2000) / 2500` para la muestra `n` desde cero.
   Sumar tres golpes de ruido de 640 muestras desde los cuadros de 80 ms
   3, 12 y 20, con envolvente lineal de 640/640 a 1/640. Tomar 1.920
   enteros como en el control anterior, sin filtro, semilla `222000 + i`.
   Ajustar el RMS global a 0,004 o 0,012 de escala completa como en HF5.

Los ajustes RMS usan doble precisión, empates al par y límites S16.
Rechazar una réplica incompleta, señales repetidas o deriva de entradas.
Repetir en orden completamente inverso, también la generación, y exigir
igualdad de decisiones y huellas por caso. No guardar los PCM.

## Regla y contraste

Usar sólo los primeros 99 bloques de 320. Silero procesa 62 × 512
muestras, por lo que el último bloque de 320 contiene 64 muestras
analizadas y 256 pendientes. Se excluye entero antes de cualquier cálculo,
incluso el de recorte. Abstenerse con magnitud ≥ 32.441 en el soporte.
En cada bloque calcular con enteros `A = 320 Σ x² − (Σ x)²`. Omitir el
bloque si `A < 4 × 320²` (RMS sin continua menor que dos unidades S16).
Para cada retardo `r` de 1 y 4 muestras usar el cociente entero

```text
d(r) = floor(10000 × 320 × Σ (x[n] − x[n−r])² / (2 × A)), r ≤ n < 320.
```

La distancia entre dos bloques es el máximo de las diferencias absolutas
en las dos coordenadas. Para cada origen `t` de 0 a 88 exigir utilizables
los tres bloques `t, t+1, t+10`. Sin comprimir huecos, calcular sobre los
mismos orígenes las medianas de distancia a 20 y a 200 ms. Para cantidades
pares promediar exactamente los dos centrales. Con menos de 12 orígenes
abstenerse. Positivo si mediana a 200 ms menos mediana a 20 ms ≥ 1.000,
equivalente a 0,10 en los cocientes escalados. No combinarlo con el VAD.

## Condiciones de descarte y límites

Exigir ≥ 36/48 principales positivas y ≥ 16/24 por nivel. Exigir cero
positivos en cada familia sin habla, tanto las 40 originales en conjunto
como las tres de 48. Para acreditar aporte adicional debe haber al menos
una principal positiva que el VAD frío no detectó. Mostrar también todas
las pérdidas respecto del VAD. Las abstenciones quedan en los denominadores
y se informan aparte. Los bordes se cuentan aparte y no acreditan ganancia.
Exigir las 328 mediciones y cotejos de integridad aun cuando falle la
hipótesis. Desglosar principales por nivel, contenido, voz sintética y perfil
sin sumar esos estratos entre sí. No son muestras independientes.

Sobre un directorio privado fuera de Git con `tune` y ambos JSONL, ejecutar
`python -B tests-v2/voice_lab/peer_structure.py ROOT`. Para repetir agregar
`--verify SHA256` del informe exacto con LF. Sólo se emite el JSON de
recuentos, comprobaciones y huellas agregadas. No se revelan decisiones
individuales, identificadores, rutas, PCM o series. Ninguna señal procede
de usuarios. No se mide el coste en captura, el ruido real del DSP, la
inteligibilidad, la procedencia de la voz ni la intención de una persona.
Incluso una medición favorable no autoriza una intervención.
